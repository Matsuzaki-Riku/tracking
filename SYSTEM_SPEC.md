# NFL トラッキングデータ特徴量抽出システム 仕様書（SA-TDGFormer SSL）

本資料は、アメリカンフットボールのトラッキングデータ（[tracking_filtered.csv](file:///home/riku/data/nfl/tracking_filtered.csv)）を入力とし、**SA-TDGFormer 自己教師あり学習（SSL）** によって全9,985プレーの512次元特徴量ベクトルを生成・評価・可視化するシステムの**入力データ形式・システム構造・出力データ形式**をまとめた技術仕様書です。

---

## 1. システム全体概要・パイプライン構成

本システムは、ラベル情報を一切使用しない自己教師あり学習（対照学習・非対称 EMA 自己蒸留・マスク動作予測）によって、各プレーの時空間グラフ表現を学習します。

```mermaid
flowchart TD
    A["生データ: tracking_filtered.csv (9,073,138行, 13列)"] --> B["前処理: preprocess.py"]
    B --> C["前処理済みテンソル: data/nfl_plays_T64.npz (9985, 3, 64, 14)"]
    C --> D["SSL学習・特徴量抽出: train_and_extract.py"]
    D --> E["チェックポイント: checkpoints/best_model.pt, last_model.pt"]
    D --> F["512次元プレー特徴量: play_features.csv / .npz / .pt"]
    D --> G["学習ログ・品質評価: train_log.csv, eval_report.json"]
    H["メタデータ (評価・可視化のみ): plays.csv"] -.-> D
    F --> I["次元削減・可視化: visualize_embeddings.py"]
    H -.-> I
    I --> J["2次元座標CSV: outputs/embeddings_2d.csv"]
    I --> K["可視化画像: outputs/plots/*.png (4種)"]
```

### 実行環境・ディレクトリ構成

| パス | 種別 | 役割 |
| :--- | :--- | :--- |
| `/home/riku/SA_TDGFormer/.venv` | Python 仮想環境 | Python 3.12 + PyTorch `2.14.1+cu130` (NVIDIA GB10 CUDA 13.0), NumPy, Pandas, scikit-learn, umap-learn, Matplotlib, Seaborn |
| [sample.py](file:///home/riku/SA_TDGFormer/sample.py) | 参照コア定義 | `SATDGFormerSSL`・損失関数群（変更せず継承利用） |
| [loop.py](file:///home/riku/SA_TDGFormer/loop.py) | 参照学習ループ | 学習ループ・ウォームアップ・EMA更新仕様の参照元 |
| [preprocess.py](file:///home/riku/SA_TDGFormer/preprocess.py) | 前処理スクリプト | CSV → 4次元時空間テンソル `(N, 3, 64, 14)` への変換 |
| [augmentations.py](file:///home/riku/SA_TDGFormer/augmentations.py) | データ拡張モジュール | GPUベクトル化 Weak/Strong 拡張・Tube/Block マスク生成 |
| [models.py](file:///home/riku/SA_TDGFormer/models.py) | モデル定義 | 物理隣接行列・`GnetBackbone`・`TnetBackbone`・`FootballSATDGFormerSSL` |
| [train_and_extract.py](file:///home/riku/SA_TDGFormer/train_and_extract.py) | 学習・抽出・評価 | SSL学習、特徴量出力（CSV/NPZ/PT）、5-Fold線形プローブ評価 |
| [visualize_embeddings.py](file:///home/riku/SA_TDGFormer/visualize_embeddings.py) | 可視化スクリプト | UMAP / t-SNE 2次元投影、座標CSVおよびプロット画像生成 |

---

## 2. 入力データ形式

### 2.1 生入力 CSV：`tracking_filtered.csv`
- **パス**: [tracking_filtered.csv](file:///home/riku/data/nfl/tracking_filtered.csv)
- **規模**: 9,073,138行（ヘッダー含む）、678 MB、**9,985プレー**（1プレーあたり全件14エンティティ＝攻撃6名＋守備7名＋ボール1個）
- **文字コード / 改行**: ASCII CSV / LF

| 列順 | 列名 | 型 | 内容・用途 |
| :---: | :--- | :--- | :--- |
| 1 | `x` | float | フィールド長辺方向座標（0〜120ヤード） → **モデル入力 ch 0** |
| 2 | `y` | float | フィールド短辺方向座標（0〜53.3ヤード） → **モデル入力 ch 1** |
| 3 | `s` | float | 移動速度（yards/sec） → **モデル入力 ch 2** |
| 4 | `event` | string | イベント名（`ball_snap` 等）。全9,985プレーで `ball_snap` を基準に時間切り出し |
| 5 | `nflId` | int / 空 | 選手一意ID（ボール行は空） → プレー内エンティティ識別 |
| 6 | `displayName` | string | 選手名（ボール行は `Football`） |
| 7 | `jerseyNumber` | int / 空 | 背番号（ボール行は空） |
| 8 | `position` | string / 空 | ポジション（`QB`, `WR`, `CB` 等） → QBノード（Node 1）特定に使用 |
| 9 | `team` | string | `home` / `away` / `football` → 6名チームを攻撃、7名チームを守備として分離 |
| 10 | `frameId` | int | プレー内フレーム番号（10 Hz, 1始まり連番） |
| 11 | `gameId` | int64 | 試合ID（プレー主キー1） |
| 12 | `playId` | int64 | プレーID（プレー主キー2） |
| 13 | `playDirection` | string | `right` / `left` → 攻撃方向を右向きに統一するために使用 |

> [!NOTE]
> 補助入力として [plays.csv](file:///home/riku/data/nfl/plays.csv)（`offenseFormation`, `passResult`, `typeDropback`, `epa`, `playResult`, `down`, `yardsToGo`）を使用しますが、**SSL学習時の入力・損失計算には一切使用せず**、学習後の品質検証（線形プローブ）と可視化の色分けのみに利用します。

---

### 2.2 前処理済みモデル入力：`data/nfl_plays_T64.npz`
[preprocess.py](file:///home/riku/SA_TDGFormer/preprocess.py) が生CSVから生成する中間テンソル形式です。

#### NPZ 格納キー一覧

| キー名 | Shape | Dtype | 内容 |
| :--- | :--- | :--- | :--- |
| `data` | `(9985, 3, 64, 14)` | `float32` | 正規化済み時空間テンソル `(N, C, T, V)` |
| `game_ids` | `(9985,)` | `int64` | `(gameId, playId)` 昇順ソート済みの試合ID |
| `play_ids` | `(9985,)` | `int64` | `(gameId, playId)` 昇順ソート済みのプレーID |
| `orig_lengths` | `(9985,)` | `int32` | リサンプリング前のスナップ以降フレーム数（最小3 / 中央値52 / 最大214） |
| `snap_frames` | `(9985,)` | `int32` | 各プレーの `ball_snap` 発生フレーム番号 |
| `xy_rms` | `()` | `float32` | 座標 `(x, y)` の等方スケール係数（実測値：`11.2502` ヤード） |
| `s_mean` | `()` | `float32` | 速度 `s` の全体平均（実測値：`3.6751` yd/s） |
| `s_std` | `()` | `float32` | 速度 `s` の全体標準偏差（実測値：`2.8151` yd/s） |

#### 前処理変換仕様
1. **時間切り出し & 補間**: `frameId >= snap_frame` の区間を抽出し、稀な欠損フレームを時系列線形補間で補完した上で、全プレーを線形リサンプリングにより固定長 **`T = 64`** に統一。
2. **攻撃方向の統一**: `playDirection == "left"` のプレーはフィールド中心 `(60.0, 26.65)` 周りに180度回転（$x' = 120.0 - x,\; y' = 53.3 - y$）し、全プレーを左→右攻撃へ統一。
3. **原点基準化 & 正規化（チャネル `C = 3`）**:
   - スナップ時点のボール位置 $(x_{\text{ball},0}, y_{\text{ball},0})$ を原点に平行移動：
     $$x_{\text{norm}} = \frac{x - x_{\text{ball},0}}{\text{xy\_rms}}, \quad y_{\text{norm}} = \frac{y - y_{\text{ball},0}}{\text{xy\_rms}}, \quad s_{\text{norm}} = \frac{s - \text{s\_mean}}{\text{s\_std}}$$
   - $(x, y)$ を共通の等方スケール `xy_rms` で割ることで、学習時の2次元回転・スケール・せん断データ拡張の幾何学的整合性を保持。
4. **14ノードの標準順序（軸 `V = 14`）**:

| ノード番号 `v` | 割り当て対象 | 決定ルール（`ball_snap` 時点） |
| :---: | :--- | :--- |
| `0` | ボール（Football） | `team == "football"` |
| `1` | 攻撃 QB | 攻撃側（6名）のうち `position == "QB"`（複数・不在時はボール最近傍の攻撃選手） |
| `2 〜 6` | その他 攻撃選手（5名） | `ball_snap` 時点の `(y, x)` 昇順（フィールド下側→上側） |
| `7 〜 13` | 守備選手（7名） | `ball_snap` 時点の `(y, x)` 昇順（フィールド下側→上側） |

---

## 3. システム・モデル構造（SA-TDGFormer SSL）

### 3.1 デュアルストリーム自己教師あり学習アーキテクチャ

[models.py](file:///home/riku/SA_TDGFormer/models.py) の `FootballSATDGFormerSSL`（[sample.py](file:///home/riku/SA_TDGFormer/sample.py) の `SATDGFormerSSL` を継承）は、**局所トポロジーに特化した GCN ストリーム（Gnet）** と **大域的時空間関係に特化した Transformer ストリーム（Tnet）** を並列配置します。

```mermaid
flowchart LR
    X["入力プレー x: (B, 3, 64, 14)"] --> W["Weak拡張: x_v1"]
    X --> S["Strong拡張: x_v2"]

    W --> G["Gnet Online: AGCN+TDCN (B, 256, 16, 14)"]
    W --> GE["Gnet EMA Teacher (stop-grad)"]

    S --> M["80% Tube/Blockマスク + mask_token"]
    M --> T["Tnet: ST-Transformer (B, 256, 64, 14)"]

    G --> HG["GAP -> h_g (B, 256)"] --> PG["proj_g -> z_g (B, 128)"]
    GE --> HGE["GAP -> h_g_ema (B, 256)"] --> PGE["proj_g_ema -> z_g_ema (B, 128)"]
    T --> HT["GAP -> h_t (B, 256)"] --> PT["proj_t -> z_t (B, 128)"] --> PR["pred_t -> p_t (B, 128)"]
    T --> MD["motion_decoder -> pred_motion (B, 3, 64, 14)"]

    PG --> L1["L_con: Symmetric InfoNCE"]
    PT --> L1
    PGE --> L2["L_distill: Asymmetric Cosine"]
    PR --> L2
    MD --> L3["L_mmp: Masked Motion MSE"]
    S -.->|時間差分ターゲット| L3
```

#### 推論（特徴量抽出）時の構成
学習完了後（`eval()` モード・拡張なし・マスクなし）のクリーンな入力 `x: (B, 3, 64, 14)` に対し：
- **Gnet EMA 教師ストリーム**から `h_g = GAP(gnet_ema(x))` → `(B, 256)`
- **Tnet ストリーム**から `h_t = GAP(tnet(x))` → `(B, 256)`
- 両者を結合した **`h_fused = concat([h_g, h_t])`** → **`(B, 512)`** を各プレーの特徴量ベクトルとして出力。

---

### 3.2 Gnet ストリーム（`GnetBackbone`: AGCN + TDCN）

#### 3分割物理隣接行列 `A_phys: (3, 14, 14)`
アメフトの陣営・ボール構造を反映した3パーティションを初期グラフとして定義：
- **`A_phys[0]`（自己ループ）**: 単位行列 $I_{14}$
- **`A_phys[1]`（陣営内＋ボール↔攻撃）**: ボール↔攻撃全員、攻撃内全結合、守備内全結合（行正規化）
- **`A_phys[2]`（陣営間＋ボール↔守備）**: 攻撃↔守備全結合、ボール↔守備全員（行正規化）

各 `AGCNLayer` では固定トポロジーに学習可能行列と入力依存アテンショングラフを加算します：
$$A_k(x) = A_{\text{phys}}[k] + A_{\text{learn}}[k] + \alpha_k \cdot \text{softmax}\!\left(\frac{\theta_k(x)^\top \phi_k(x)}{\sqrt{d_{\text{inter}}}}\right)$$

#### Gnet 層構成とテンソルサイズ遷移

| ブロック | 処理内容 | 出力 Shape `(B, C, T, V)` |
| :--- | :--- | :--- |
| Input BN | `BatchNorm1d(3 * 14)` | `(B, 3, 64, 14)` |
| Block 1 | `AGCN(3→64)` + `TDCN(64, d=1,2,3 + MaxPool, stride=1)` | `(B, 64, 64, 14)` |
| Block 2 | `AGCN(64→64)` + `TDCN(64, stride=1)` | `(B, 64, 64, 14)` |
| Block 3 | `AGCN(64→128)` + `TDCN(128, stride=2)` | `(B, 128, 32, 14)` |
| Block 4 | `AGCN(128→128)` + `TDCN(128, stride=1)` | `(B, 128, 32, 14)` |
| Block 5 | `AGCN(128→256)` + `TDCN(256, stride=2)` | `(B, 256, 16, 14)` |
| Block 6 | `AGCN(256→256)` + `TDCN(256, stride=1)` | `(B, 256, 16, 14)` |

---

### 3.3 Tnet ストリーム（`TnetBackbone`: Spatio-Temporal Transformer）

マスク動作予測（`motion_decoder`）に向けて最終解像度 `(B, 256, 64, 14)` を保持しつつ、時間チューブレットパッチ（`patch_t = 4`）で計算効率と長距離依存モデリングを両立します。

| ブロック | 処理内容 | 出力 Shape |
| :--- | :--- | :--- |
| Stem | `Conv2d(3→256, kernel=(4,1), stride=(4,1))` + `BN` + `GELU` | `(B, 256, 16, 14)` |
| Pos Embed | 学習可能空間位置埋め込み `(1,1,14,256)` ＋ 時間位置埋め込み `(1,16,1,256)` | `(B, 16, 14, 256)` |
| ST-Blocks × 4 | 各層で **空間MHSA（V=14方向, 8 heads）→ FFN → 時間MHSA（T_p=16方向, 8 heads）→ FFN**（Pre-LN・SDPA） | `(B, 16, 14, 256)` |
| Final Norm | `LayerNorm(256)` | `(B, 256, 16, 14)` |
| Upsample | `ConvTranspose2d(kernel=(4,1), stride=(4,1))` + `BN` + `GELU` + Depthwise `Conv2d(3,1)` + `1×1 Conv` | `(B, 256, 64, 14)` |

---

### 3.4 パラメータ数内訳

| モジュール | 学習対象 | パラメータ数 |
| :--- | :---: | ---: |
| `gnet` (`GnetBackbone`) | あり | 1,217,166 |
| `tnet` (`TnetBackbone`) | あり | 4,557,824 |
| `proj_g` (`MLPHead: 256→256→128`) | あり | 98,944 |
| `proj_t` (`MLPHead: 256→256→128`) | あり | 98,944 |
| `pred_t` (`MLPHead: 128→64→128`) | あり | 16,640 |
| `motion_decoder` (`Conv2d: 256→128→3`) | あり | 33,539 |
| `mask_token` `(1, 3, 1, 1)` | あり | 3 |
| **学習対象パラメータ合計** | — | **6,023,060** |
| `gnet_ema`（EMA更新・勾配停止） | なし | 1,217,166 |
| `proj_g_ema`（EMA更新・勾配停止） | なし | 98,944 |
| **総パラメータ数** | — | **7,339,170** |

---

### 3.5 データ拡張・マスク・SSL損失関数・学習設定

- **データ拡張（[augmentations.py](file:///home/riku/SA_TDGFormer/augmentations.py)）**:
  - `augment_skeleton_weak`（Gnet入力）: 2D回転 ±5°、等方スケール 0.95〜1.05、微小平行移動 ±0.02、ガウスノイズ $\sigma=0.015$
  - `augment_skeleton_strong`（Tnet入力）: 時間クロップ 80%〜100%＋線形リサンプリング、2D回転 ±10°、等方スケール 0.90〜1.10、せん断 ±0.08、平行移動 ±0.04、ガウスノイズ $\sigma=0.025$
  - `sample_tube_or_block_mask`（`ratio = 0.80`）: 時間4フレーム単位のチューブマスク（50%）と2D平滑化ブロックマスク（50%）をサンプル単位で混合
- **3つのSSL損失**:
  $$\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_{\text{con}}(z_g, z_t; \tau=0.1) + \lambda_{\text{distill}} \cdot \mathcal{L}_{\text{distill}}(p_t, z_{g,\text{ema}}) + 1.0 \cdot \mathcal{L}_{\text{mmp}}(\hat{m}, m_{\text{target}}, \text{mask})$$
  - $\lambda_{\text{distill}} = 0.5 \cdot \min(1.0,\; \text{epoch} / 20.0)$（初期20エポック線形ウォームアップ）
- **最適化設定**: `AdamW(lr=1e-3, weight_decay=1e-4)`、5エポック線形ウォームアップ＋Cosine Decay（最終 `1e-5`）、`batch_size=128`、50エポック、勾配クリッピング `max_norm=1.0`、EMAモメンタム `0.996`、混合精度 `bfloat16`。

---

## 4. 出力データ形式

### 4.1 プレーごとの512次元特徴量ベクトル

全9,985プレーが `(gameId, playId)` 昇順で3形式同一内容で出力されます。
ベクトル内訳：**インデックス `0..255` = `h_g`（Gnet EMA 256次元）**、**インデックス `256..511` = `h_t`（Tnet 256次元）**。

#### (1) CSV形式：[outputs/play_features.csv](file:///home/riku/SA_TDGFormer/outputs/play_features.csv)（46 MB・9,986行）
| 列名 | 型 | 内容 |
| :--- | :--- | :--- |
| `gameId` | int64 | 試合ID |
| `playId` | int64 | プレーID |
| `feat_0` 〜 `feat_255` | float (`%.6f`) | Gnet EMA 特徴量（256次元） |
| `feat_256` 〜 `feat_511` | float (`%.6f`) | Tnet 特徴量（256次元） |

#### (2) NumPy NPZ形式：[outputs/play_features.npz](file:///home/riku/SA_TDGFormer/outputs/play_features.npz)（26 MB）
| キー名 | Shape | Dtype | 内容 |
| :--- | :--- | :--- | :--- |
| `game_ids` | `(9985,)` | `int64` | 試合ID |
| `play_ids` | `(9985,)` | `int64` | プレーID |
| `features` | `(9985, 512)` | `float32` | 結合特徴量 `concat([h_g, h_t])` |
| `h_g` | `(9985, 256)` | `float32` | Gnet EMA バックボーン特徴量（GAP後） |
| `h_t` | `(9985, 256)` | `float32` | Tnet バックボーン特徴量（GAP後） |
| `z_g` | `(9985, 128)` | `float32` | Gnet EMA Projection 出力（L2正規化済み） |
| `z_t` | `(9985, 128)` | `float32` | Tnet Projection 出力（L2正規化済み） |

#### (3) PyTorch PT形式：[outputs/play_features.pt](file:///home/riku/SA_TDGFormer/outputs/play_features.pt)（49 MB）
上記 NPZ と同一キーの `torch.Tensor` 群に加え、`meta` 辞書（`model`, `input_shape`, `feature_layout`, `normalization`, `train_epochs`, `train_seconds`）を格納。

---

### 4.2 学習成果物・評価レポート

| ファイル | 形式 | 内容 |
| :--- | :--- | :--- |
| [checkpoints/best_model.pt](file:///home/riku/SA_TDGFormer/checkpoints/best_model.pt) | PyTorch Checkpoint (29 MB) | ウォームアップ後最小損失モデル（Epoch 48, `loss=0.7577`）。キー：`epoch`, `model_state_dict`, `args`, `metrics` |
| [checkpoints/last_model.pt](file:///home/riku/SA_TDGFormer/checkpoints/last_model.pt) | PyTorch Checkpoint (29 MB) | 最終エポック（Epoch 50）モデル |
| [outputs/train_log.csv](file:///home/riku/SA_TDGFormer/outputs/train_log.csv) | CSV (8列・50行) | `epoch, lr, lam_distill, loss_total, loss_con, loss_distill, loss_mmp, epoch_sec` |
| [outputs/eval_report.json](file:///home/riku/SA_TDGFormer/outputs/eval_report.json) | JSON | 表現健全性（NaN有無・標準偏差・有効ランク・ストリーム間類似度 `0.7626`）および `plays.csv` に対する5-Fold線形プローブ精度（`offenseFormation`: 86.56%, `passResult`: 84.24%, `typeDropback`: 91.44%） |

---

### 4.3 可視化・次元削減出力

#### 2次元座標CSV：[outputs/embeddings_2d.csv](file:///home/riku/SA_TDGFormer/outputs/embeddings_2d.csv)（1.30 MB・17列・9,985プレー）
- **識別・メタデータ列（9列）**: `gameId`, `playId`, `down`, `yardsToGo`, `offenseFormation`, `typeDropback`, `passResult`, `playResult`, `epa`
- **2次元座標列（8列）**:
  - `umap_x`, `umap_y`: 標準化512次元特徴量の UMAP 座標（`n_neighbors=30, min_dist=0.15, metric=cosine`）
  - `tsne_x`, `tsne_y`: 標準化512次元→PCA(50次元) の t-SNE 座標（`perplexity=40, init=pca`）
  - `umap_g_x`, `umap_g_y`: Gnet単体（256次元）の UMAP 座標
  - `umap_t_x`, `umap_t_y`: Tnet単体（256次元）の UMAP 座標

#### 生成プロット画像（200 DPI PNG）
| ファイル | 内容 |
| :--- | :--- |
| [outputs/plots/umap_overview.png](file:///home/riku/SA_TDGFormer/outputs/plots/umap_overview.png) | 512次元特徴量の UMAP 4パネル（`offenseFormation`, `passResult`, `typeDropback`, `EPA`） |
| [outputs/plots/tsne_overview.png](file:///home/riku/SA_TDGFormer/outputs/plots/tsne_overview.png) | 512次元特徴量の t-SNE 4パネル（同4観点） |
| [outputs/plots/umap_vs_tsne.png](file:///home/riku/SA_TDGFormer/outputs/plots/umap_vs_tsne.png) | UMAP と t-SNE の左右比較（`offenseFormation`・`passResult`） |
| [outputs/plots/stream_comparison_umap.png](file:///home/riku/SA_TDGFormer/outputs/plots/stream_comparison_umap.png) | Gnet (256d) vs Tnet (256d) vs Fused (512d) の UMAP 比較 |

---

## 5. 実行コマンド・データ利用例

### パイプライン一括再実行
```bash
# 1. 前処理 (CSV -> data/nfl_plays_T64.npz)
/home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/preprocess.py

# 2. SSL学習・512次元特徴量抽出・品質評価
cd /home/riku/SA_TDGFormer && \
  /home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/train_and_extract.py \
  --epochs 50 --batch-size 128

# 3. UMAP / t-SNE 可視化
/home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/visualize_embeddings.py
```

### Python での特徴量読み込み例
```python
import numpy as np
import pandas as pd

# NPZ から高速読み込み（類似プレー検索・クラスタリング向け）
d = np.load("/home/riku/SA_TDGFormer/outputs/play_features.npz")
game_ids = d["game_ids"]      # (9985,)
play_ids = d["play_ids"]      # (9985,)
X = d["features"]             # (9985, 512) -> [h_g (256), h_t (256)]

# plays.csv と結合して利用する例（CSV 経由）
feat_df = pd.read_csv("/home/riku/SA_TDGFormer/outputs/play_features.csv")
plays_df = pd.read_csv("/home/riku/data/nfl/plays.csv")
merged = feat_df.merge(plays_df, on=["gameId", "playId"], how="left")
```

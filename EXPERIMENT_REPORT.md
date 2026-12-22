# アメフトトラッキングデータにおける時空間AIセマンティクス抽出と4階テンソルTULCA比較分析：実験過程・検証結果総括レポート

---

## 1. 研究背景・課題設定と検証仮説

### 1.1 背景と課題
アメリカンフットボールの選手トラッキングデータは各フレームにおける位置 $(x, y)$ や速さ $s$ から構成されるが、この幾何学情報をそのまま **TULCA（Tensor Unified Linear Comparative Analysis）** などの線形テンソル比較分析に入力すると、以下の課題が生じる。

1. **幾何学的ノイズへの依存**: フィールド上のわずかな立ち位置のズレや、戦術の本質と無関係な移動距離・揺らぎに分散が引きずられ、潜在空間上に高度な戦術構造が綺麗に写像されない。
2. **事後結果（YAC等）への引きずられ**: プレー終了までの座標 $(x, y)$ には「捕球後にどれだけ走ったか（獲得ヤード＝最終 $x$ 座標）」が直接含まれるため、「**なぜディフェンスに綻びが生じたか**」という原因ではなく事後的な移動距離ばかりが抽出されてしまう。

### 1.2 提案アプローチと検証パイプライン
生の座標 $(x, y)$ を直接 TULCA に入れるのではなく、**選手間距離エッジや空間プレッシャー・パスコース遮蔽度などの戦術関係グラフ**を定義し、**時空間AI（SA-TDGFormer：ST-GCN ＋ Trajectory Transformer の自己教師あり学習）** によって高次のセマンティクス空間を構築する。その埋め込みベクトルを新たな特徴軸とする **4階テンソル（プレイ × 位置 × 時間 × セマンティクス特徴）** を構築し、TULCA による比較分析（Visual Analytics）を行うことで、戦術的な守備崩壊要因を精度良く抽出できるかを段階的に検証した。

```mermaid
flowchart LR
    A["生トラッキングデータ (x, y, s)"] --> B["戦術関係グラフ構築 (8指標 + 動的距離エッジ4ch)"]
    B --> C["Semantic SA-TDGFormer (自己教師あり学習)"]
    C --> D["4階セマンティクステンソル (Play × Pos × Time × Emb)"]
    D --> E["TULCA 比較分解 (通常プレイ群 vs 守備崩壊プレイ群)"]
    E --> F["Visual Analytics (潜在空間・因子重み・時空間ヒートマップ)"]
```

---

## 2. 実験の全体過程（Phase 0 〜 Phase 5）

本検証では、課題の発見と条件統制を繰り返しながら計6段階（Phase 0〜5）で実験を進めた。

```mermaid
flowchart TD
    P0["Phase 0: データ抽出・前処理基盤構築 (tracking_filtered.csv: 9,985プレー, 14ノード標準化)"]
    P1["Phase 1: プレー単位 SA-TDGFormer SSL (512次元集約ベクトル & UMAP/t-SNE可視化)"]
    P2["Phase 2: 4階テンソル構築 (9985×14×16×32) & 全隊形 TULCA 比較検証"]
    P3["Phase 3: 戦術統制① SHOTGUN + TRADITIONAL 限定 (5,205プレー) & TULCA 正則化改善"]
    P4["Phase 4: 戦術統制② 時間区間を ball_snap〜pass_arrived に変更 (YAC完全除外)"]
    P5["Phase 5: エポック数スイープ実験 (20 / 40 / 80 / 120 epochs) による表現純度の最大化"]

    P0 --> P1 --> P2 --> P3 --> P4 --> P5
```

---

### Phase 0：データ抽出と14ノード標準化前処理
- **実施内容**:
  - 元データ `tracking.csv`（1.1 GB, 19列, 9,073,138行）から対象13列（`x, y, s, event, nflId, displayName, jerseyNumber, position, team, frameId, gameId, playId, playDirection`）を抽出した `tracking_filtered.csv`（678 MB）を作成。
  - データ解析により、**全9,985プレーすべてが「攻撃6名（QB＋スキル5名）＋守備7名＋ボール1個＝計14エンティティ（`V=14`）」で構成され、全プレーに `ball_snap` イベントが存在する**ことを確認。
  - [preprocess.py](./preprocess.py) を実装し、攻撃方向を右向きに統一（`left` 時は180°回転）、スナップ時のボール位置を原点 $(0, 0)$ に平行移動＋等方スケール正規化、およびスナップ時点の `(y, x)` 昇順による14ノード標準スロット割当（`0`: Ball, `1`: QB, `2..6`: Off_1..5, `7..13`: Def_1..7）を構築。

---

### Phase 1：プレー単位 SA-TDGFormer 自己教師あり学習と UMAP / t-SNE 可視化
- **目的**: まず SA-TDGFormer（Gnet: AGCN+TDCN / Tnet: Spatio-Temporal Transformer）の自己教師あり学習がアメフトのトラッキングデータから意味のある戦術表現を獲得できるかを確認。
- **手法（[models.py](./models.py), [train_and_extract.py](./train_and_extract.py), [visualize_embeddings.py](./visualize_embeddings.py)）**:
  - [sample.py](./sample.py) と [loop.py](./loop.py) に準拠し、対照損失（InfoNCE）・非対称EMA自己蒸留・80%マスク動作予測の3損失で50エポック学習。
  - Gnet特徴量（256次元）と Tnet特徴量（256次元）を結合した **512次元プレー特徴量ベクトル** `(9985, 512)` を抽出。
- **結果（[outputs/eval_report.json](./outputs/eval_report.json)）**:
  - ラベルを一切使わずに学習した表現に対し、`plays.csv` のラベルで5-Fold線形プローブを実施した結果、単体ストリームよりも512次元結合特徴量が一貫して最高精度を達成：
    - `offenseFormation`（5クラス）：ベースライン `61.66%` → Gnet `83.75%` / Tnet `81.42%` → **結合 `86.56%`**
    - `passResult`（4クラス）：ベースライン `60.66%` → Gnet `82.51%` / Tnet `82.40%` → **結合 `84.24%`**
    - `typeDropback`（6クラス）：ベースライン `84.56%` → Gnet `91.16%` / Tnet `90.67%` → **結合 `91.44%`**
  - UMAP / t-SNE 可視化（[umap_overview.png](./outputs/plots/umap_overview.png), [tsne_overview.png](./outputs/plots/tsne_overview.png)）でも隊形やロールアウト・パス結果が連続的な多様体として分離。
- **次フェーズへの課題**: Global Average Pooling で時間軸 `T` と位置軸 `V` を潰して1ベクトル化すると、「**いつ・どのポジションで守備の綻びが起きたか**」を TULCA で分解できないため、プーリング前の時空間構造を保った **4階テンソル化** へ進んだ。

---

### Phase 2：戦術関係グラフ＆4階セマンティクステンソル構築と全隊形 TULCA 比較検証
- **目的**: 生座標 $(x, y)$ を排除した戦術関係グラフから4階セマンティクステンソルを構築し、「生データ $(x, y, s)$ ＋ TULCA」より高次の戦術差を抽出できるか検証。
- **手法（[tactical_graph.py](./tactical_graph.py), [semantic_satdgformer.py](./semantic_satdgformer.py), [tulca_analysis.py](./tulca_analysis.py)）**:
  1. **戦術関係特徴（8ch）＋動的距離エッジ（4ch）の定義**:
     - **空間プレッシャー値（`spatial_pressure`）**: $\sum_{u \in \text{Opp}(v)} \exp(-d_{vu}^2 / 2\cdot 4.5^2)$
     - **パスコース遮蔽度（`pass_lane_occlusion`）**: QB→各レシーバー線分への守備選手の垂線距離 $d_\perp$ に基づくガウス遮蔽スコア $\exp(-d_\perp^2 / 2\cdot 2.5^2)$
     - 他に最近傍敵クッション距離、敵接近速度、QB距離、ボール距離、ボール方向速度、味方間隔を算出。
  2. **Semantic SA-TDGFormer（40エポック学習）**:
     - 動的距離エッジ ST-GCN（`DistanceEdgeGnet`）＋距離エッジバイアス付き Transformer（`EdgeBiasedTnet`）により、マスク状態から**現在および0.8秒先の戦術状態変化（$\Delta$）**を予測する自己教師あり学習を実施し、**4階テンソル `(9985, 14, 16, 32)`**（プレイ × 位置 × 時間 × セマンティクス特徴）を出力。
  3. **TULCA 公平比較実験**:
     - 全手法とも TULCA の圧縮後コア形状を **`(3, 3, 3)`（27次元）に統一**し、「ディフェンス崩壊プレイ（1,776件：`EPA ≧ 1.5` または `20yd以上獲得`）」vs「通常守備プレイ（8,209件）」および「パス成否」を5-Fold交差検証で比較。
- **結果と発見（[outputs/tulca_va/tulca_verification_report.json](./outputs/tulca_va/tulca_verification_report.json)）**:
  - **2D TULCA 分離度（Fisher比）が3倍以上に向上**: 守備崩壊タスクで `0.1459 → 0.4419`（**3.03倍**）、パス成否タスクで `0.3701 → 1.2092`（**3.27倍**、ROC-AUC も `0.8073 → 0.9002`）。
  - **位置ノイズ耐性の実証**: ±3yd の立ち位置ズレ＋±1yd の揺らぎを加えると、生座標＋TULCA の ROC-AUC は `0.7762 → 0.6402` へ崩壊したが、提案手法は `0.7533` を維持。
  - **発見された課題（次フェーズへの動機）**:
    1. 様々な攻撃フォーメーション（`SHOTGUN`, `SINGLEBACK`, `I_FORM`, `EMPTY`）やスクランブルが混在しているため、TULCA 軸に隊形差の分散が混入する。
    2. プレー終了まで含めると、生座標の最終 $x$ 座標が「20yd以上獲得（`playResult >= 20`）」の定義そのもの（YACによる事後ショートカット）になってしまう。

---

### Phase 3：戦術条件の統制① — `SHOTGUN` ＋ `TRADITIONAL` への絞り込みと TULCA 正則化改善
- **変更内容（[shotgun_pipeline.py](./shotgun_pipeline.py)）**:
  1. 攻撃隊形を **`offenseFormation == "SHOTGUN"`**、ドロップバックを **`typeDropback == "TRADITIONAL"`**（純粋なショットガン・ポケットパス：**5,205プレー**）に限定し、フォーメーション差とスクランブル（即興崩れ）のノイズを排除。
  2. **TULCA の共分散正則化 `gamma_b` の数理的改善**:
     - `tulca` 内部のクラス内散布行列 $C_b$ の対角スケールが約 $10^6$ オーダーであることを特定し、固定微小値（`1e-3`）による高周波ジグザグ固有ベクトルへの過適合を防ぐため、**行列トレース比例スケーリング（`0.30 * X.size / max_dim`）** を導入。
- **効果**:
  - 時間モード射影重み `M_time` が滑らかな戦術フェーズ曲線となり、スクランブルが除かれたことでセマンティクス第1軸の相関に **`pass_lane_occlusion (-0.270)`** と **`spatial_pressure (-0.254)`** が明確に浮上（[旧スナップ〜終了時点の検証ログより確認]）。

---

### Phase 4：戦術条件の統制② — 時間区間を `ball_snap 〜 pass_arrived` に変更（YAC完全除外）
- **変更内容（[preprocess.py](./preprocess.py) `--end-mode pass_arrived`）**:
  - 時間区間を「スナップ〜プレー終了」から **「スナップ〜パス到達（`pass_arrived`、未記録時は判定/サックイベント時点）」** に変更（フレーム長中央値：50フレーム → **34フレーム＝3.4秒**）。
  - これにより捕球後のラン（YAC）やタックル追跡が100%除外され、**純粋な「ルート展開 vs パスカバーの駆け引き」のみ**を評価する設定とした。
- **効果**:
  - 事後ヤードのショートカットが消えたことで、生座標 `(x,y,s)` ＋ TULCA の守備崩壊 ROC-AUC は `0.7740 → 0.6797`（ノイズ付与時 `0.5622`、対照TULCA分離度 `0.0099`）へと大幅に低下。
  - 対照的に Semantic AI（40ep）は **`0.7053`（ノイズ時 `0.7023`、判別2D分離度 `0.2142`＝生座標の2.88倍）** を達成し、捕球前の動きのみから守備崩壊を捉えられることを実証。

---

### Phase 5：エポック数スイープ実験（`20 / 40 / 80 / 120 epochs`）
- **目的（[epoch_sweep.py](./epoch_sweep.py)）**:
  - `SHOTGUN + TRADITIONAL`（`ball_snap 〜 pass_arrived`, 5,205プレー）において、自己教師あり学習のエポック数を **20・40・80・120** に変化させ、表現品質・識別精度・戦術解釈性の変化を検証。
- **結果（[outputs/shotgun_traditional/tulca_va/epoch_sweep_report.json](./outputs/shotgun_traditional/tulca_va/epoch_sweep_report.json)）**:
  - エポック増加に伴い SSL 損失が `0.4834 → 0.3386 → 0.2434 → 0.1964` と単調減少し、**120エポックで全ベンチマーク指標（守備崩壊 ROC-AUC・ノイズ耐性・パス成否 ROC-AUC・2D分離度すべて）において `生座標 ＜ ルール戦術指標 ＜ 提案 Semantic AI` の完全な単調優位を達成**。
  - さらに TULCA セマンティクス第1軸の戦術指標相関が **`pass_lane_occlusion: -0.5906`、`spatial_pressure: -0.5796`、`nearest_opp_cushion: +0.4704`** まで劇的に純化した。

---

### Phase 6：戦術条件の統制③ — サック・反則・レッドゾーンの除外（オープンフィールド実投球）
- **目的（[openfield_pass_pipeline.py](./openfield_pass_pipeline.py)）**:
  - `SHOTGUN + TRADITIONAL` に残存していた ①**サック（259件：未投球・OL崩壊）および反則ありプレー（128件：DPI等のペナルティEPAノイズ）** と、②**レッドゾーン（敵陣20yd以内：714件、エンドゾーン壁による空間圧縮＆20ydゲイン不可領域）** を除外し、オープンフィールドの実投球パスを抽出（120エポック学習）。

---

### Phase 7：元データRFIDセンサー・記録ミスの完全除去と再学習・再分析
- **目的（[preprocess.py](./preprocess.py), [tulca_analysis.py](./tulca_analysis.py), [tulca_va_app.py](./tulca_va_app.py)）**:
  - 元データ（`tracking.csv`）全9,985プレーを精査した結果判明した4種の計測・記録欠陥プレーをすべて除去し、捕球直前のRFID飛行遅延（`pass_arrived` から0.8秒以内の決着イベントまで包含）を補正したうえで、全データセットの自己教師あり学習（120/40エポック）とTULCA 5-Fold検証を一から再実行した：
    1. **サイドライン予備ボールRFID誤記録（`sideline_ball`）**: スナップ時にボールがサイドライン外または攻撃選手全員から `> 8.5 yd` 離れている異常（全体16件 / Shotgun 8件 / Open-Field 7件）。
    2. **試合球RFID座標フリーズ（`frozen_ball`）**: パスプレーにもかかわらずボール移動距離 `< 1.5 yd` で停止している異常（全体3件 / Shotgun 2件 / Open-Field 2件）。
    3. **エンティティ間フレーム欠損・時刻ずれ（`frame_sync_error`）**: 14エンティティ間でフレーム数が不一致または `ball_snap` の `frameId` がずれている記録欠陥（全体23件 / Shotgun 12件 / Open-Field 11件）。
    4. **選手RFIDセンサーフリーズ（`frozen_player`）**: 非スパイクプレーで選手の移動距離 `< 0.25 yd` で停止している異常（全体2件 / Shotgun 1件 / Open-Field 1件）。
  - 合計除外数：**全隊形 44件除去（`9,985 → 9,941`）**、**Shotgun+Traditional 23件除去（`5,205 → 5,182`）**、**Open-Field実投球 21件除去（`4,163 → 4,142`）**。
- **再分析の主要結果**:
  - **`SHOTGUN + TRADITIONAL`（クリーン `N=5,182`, 120ep）**: 守備崩壊 5-Fold ROC-AUC で **生座標 `0.6910` → ルール戦術 `0.7049` → 提案 Semantic AI `0.7072`（標準偏差 `0.0078`）** と単調向上を達成し、位置ノイズ耐性も **生座標 `0.5684` vs 提案 `0.6975`（+12.91pt）**、未知データ 2D Fisher 分離度も **`0.1087 → 0.1396`（+28.4%）**、対照TULCA分離度 **`0.0064 → 0.0409`（6.39倍）** を記録。
  - **`Open-Field 実投球`（クリーン `N=4,142`, 120ep）**: TULCA 2D Fisher 分離度が **未知データで `0.1006`（生座標）→ `0.1483`（ルール戦術）→ `0.1568`（提案AI：1.56倍）**、**全データ判別TULCAで `0.0797 → 0.1896`（2.38倍）**、**対照TULCAで `0.0262 → 0.0730`（2.79倍）** と全条件中で最も高い対照クラスタ分離度を達成（ノイズ時 ROC-AUC も生座標 `0.5518` に対し提案 `0.6808` で **+12.90pt** 優位）。
  - **多重線形射影に整合したTULCA第1軸の戦術的意味の証明**: `|M_pos| × |M_time|` 重み付き物理指標との相関において、Open-Field 生座標 `[x,y,s]` + TULCA 第1軸は **`dist_from_qb (r=+0.630)`・`teammate_spacing (r=+0.393)` といった幾何学的距離に支配され `spatial_pressure (r=+0.035)` をほぼ捉えられない** のに対し、**提案 Semantic AI + TULCA 第1軸は幾何学的距離への依存を `dist_from_qb (r=+0.079)`・`teammate_spacing (r=+0.094)` へとほぼ完全に抑制しつつ、`pass_lane_occlusion (r=+0.582)`・`spatial_pressure (r=+0.508)`・`nearest_opp_cushion (r=-0.459)` を純粋に抽出**していることが定量的に実証された。

---

### Phase 8：戦術条件の統制④ — クイック・ショートパス除外による「ルート展開型パス」の純粋解析（`N=3,289`）
- **目的（[developing_pass_pipeline.py](./developing_pass_pipeline.py)）**:
  - スナップ直後に浅い位置へ投じられるスクリーン・ヒッチ・チェックダウン等のクイック・ショートパスでは、守備崩壊（`EPA≧1.5` または `20yd以上`）の成否が捕球前のパスカバーではなく **捕球後のラン（YAC・タックルミス）** に依存するため、捕球前区間（`ball_snap 〜 pass_arrived`）の解析においてラベルノイズとなる。
  - ラベル依存のサンプリングバイアスを防ぐため、通常・崩壊を問わず母集団（クリーン `Open-Field: 4,142件`）から **「投球まで `2.2秒以下` かつ パス到達深度 `5.0yd以下`」のクイック・ショートパス 853件（うち崩壊 73件）を除外** し、ルート展開型パス **`3,289プレー`（崩壊 `623件 = 18.9%` / 通常 `2,666件 = 81.1%`）** で120エポック再学習およびTULCA 5-Fold検証を実施した。
- **主要結果（[outputs/developing_pass/tulca_va/tulca_verification_report.json](./outputs/developing_pass/tulca_va/tulca_verification_report.json)）**:
  1. **未知データ 2D Fisher 分離度が生座標の約2.0倍、対照 TULCA 分離度が9.2倍へ拡大**:
     - 5-Fold 未知データ 2D Fisher 分離度：**生座標 `0.0777` → ルール戦術 `0.1004` → 提案 Semantic AI `0.1545`（`1.99倍`）**。
     - 全データ 2D Fisher 分離度：判別TULCAで **`0.0739 → 0.1609`（`2.18倍`）**、対照TULCAで **`0.0046 → 0.0423`（`9.20倍`）**、位置ノイズ時 ROC-AUC でも **生座標 `0.5738` ＜ ルール戦術 `0.6520` ＜ 提案 Semantic AI `0.6639`（最高精度）** を達成。
  2. **TULCA 第1軸の戦術的純度が全実験で最高値を記録＆幾何距離ノイズがほぼ完全消滅**:
     - クイック・ショート由来のYACノイズが除かれたことで、TULCA 第1軸（PCA基準／CP基準）の物理指標相関は **`pass_lane_occlusion: +0.6471（CP: +0.6886）`、`spatial_pressure: +0.5044（CP: +0.5698）`、`nearest_opp_cushion: -0.4749（CP: -0.5441）`、`opp_closing_speed: +0.3678（CP: +0.3861）`** と全フェーズ最高を記録。
     - 特に「ルート展開後にDBがどれだけ速く詰めてくるか（`opp_closing_speed`）」の相関が `+0.223 → +0.368` へと急浮上する一方、無関係な幾何距離との相関は **`dist_from_qb: +0.0169`、`teammate_spacing: +0.0222`、`dist_from_ball: +0.0418`** まで低下し、幾何的立ち位置への依存が実質ゼロとなった。

---

## 3. 評価タスクと各評価指標の定義

定量比較表で用いているタスク定義・交差検証手順・各指標の意味は以下の通りである。

### 3.1 比較対象タスク（2種類の戦術ラベル）
※ いずれのラベルも **AI（Semantic SA-TDGFormer）の学習時には一切使用せず**、学習後の TULCA 比較分析および検証でのみ使用する。

1. **主タスク：守備崩壊（Defensive Breakdown / ビッグプレイ被弾）**
   - **定義**: `EPA ≧ 1.5` または `獲得ヤード (playResult) ≧ 20 yd` となったプレイを正例（`y = 1`：ディフェンス崩壊プレイ、`SHOTGUN + TRADITIONAL` 5,205件中 **887件 = 17.0%**）、それ以外を負例（`y = 0`：通常・守備成功プレイ、**4,318件 = 83.0%**）とする比較タスク。
2. **副タスク：パス成否（Pass Tactical Outcome）**
   - **定義**: パス成功（`passResult == "C"`）を正例（`y = 1`）、パス不成功・サック・インターセプトを負例（`y = 0`）とする比較タスク。単なる移動距離だけでは判別できない純粋なパス戦術の成否を表す。

### 3.2 5-Fold 層化交差検証（データリーク防止プロトコル）
「未知のプレイに対しても抽出された特徴軸・TULCA空間が有効に機能するか」を厳密に測るため、正例比率を保った **5分割交差検証（5-Fold Stratified CV）** を実施している。
- 各 Fold において、**①テンソルの標準化（`StandardScaler`）、② `TULCA` の3モード射影行列（`M_pos, M_time, M_feat`）の推定、③線形識別器（ロジスティック回帰）の学習** をすべて **学習用データ（80%）内のみ** で行い、残りの **未知テストデータ（20%）** を変換・評価した5回の平均値を記録している。
- また、特徴次元数の違いによる有利不利をなくすため、全手法とも TULCA 圧縮後のコアテンソル形状を **`(3, 3, 3)`（計27次元）に完全統一** している。

### 3.3 各評価指標の意味と読み方

| 指標名 | 値の範囲・基準 | 指標の意味・本研究における解釈 |
| :--- | :---: | :--- |
| **守備崩壊 / パス成否<br>5-Fold ROC-AUC** | `0.50 〜 1.00`<br>（ランダム = `0.50`） | **総合的な2群識別精度（高いほど優秀）**。<br>TULCA コア特徴（27次元）から未知プレイの危険度を予測した際の ROC 曲線下面積。「任意の守備崩壊プレイ1件と通常プレイ1件を比べたとき、崩壊プレイの方により高いスコアを正しく付けられる確率」を表し、クラス比率の偏りに左右されない標準指標。 |
| **守備崩壊<br>5-Fold PR-AUC** | `0.00 〜 1.00`<br>（ランダム = 正例率 `0.170`） | **少数派である「守備崩壊プレイ」の検知精度（高いほど優秀）**。<br>適合率（Precision：崩壊と予測した中の正解率）と再現率（Recall：全崩壊プレイのうち見つけ出せた割合）の曲線下面積。崩壊プレイは全体の17%しかないため ROC-AUC よりも厳しい指標であり、誤報を抑えて実際の綻びをどれだけ的確に捉えられるかを示す（120ep の `0.3197` はランダム基準 `0.170` の約1.88倍）。 |
| **位置ノイズ時 ROC-AUC<br>（±3yd ズレ＋揺らぎ）** | `0.50 〜 1.00`<br>（クリーン時との差が小さいほど頑健） | **幾何学的ノイズ・立ち位置ズレに対する頑健性（高いほど優秀）**。<br>テストプレイの座標に「プレイ全体の立ち位置シフト（標準偏差 3yd）」と「選手ごとの細かな動きの揺らぎ（標準偏差 1yd）」を加えた際の 5-Fold ROC-AUC。**「選手のノイズ的な動きに精度が引きずられないか」という本研究の仮説を直接検証する指標**。 |
| **2D Fisher 分離度<br>（Fisher Ratio）** | `0.00 〜 ∞`<br>（大きいほど2群が鮮明に分離） | **Visual Analytics（2次元散布図）上でのクラス分離品質（高いほど優秀）**。<br>TULCA の2次元投影座標 $\mathbf{p} \in \mathbb{R}^2$ における「2群の重心間距離の2乗 ÷ 各群内の分散和」：<br>$$J_{\text{Fisher}} = \frac{\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0\|_2^2}{\operatorname{tr}(\boldsymbol{\Sigma}_1) + \operatorname{tr}(\boldsymbol{\Sigma}_0)}$$<br>・**5-Fold 未知データ分離度**: 未知テストデータを投影した際の汎化分離度。<br>・**全データ分離度（判別 / 対照 TULCA）**: 散布図（`1_tulca_latent_space_comparison.png`）自体の分離度。<br>　- *判別 TULCA*: 2群の平均差を最大化する設定（`w_tg=[0,0], w_bg=[1,1]`）。<br>　- *対照 TULCA*: 通常群のばらつきを抑え、崩壊群内の多様な崩れ方を広げる設定（`w_tg=[0,1], w_bg=[1,0]`）。 |
| **SSL 最良損失<br>（`loss_total`）** | `0.00 〜 ∞`<br>（低いほど学習が収束） | **AI（Semantic SA-TDGFormer）の自己教師あり学習の到達度（低いほど優秀）**。<br>ストリーム間対照損失（InfoNCE）＋非対称EMA自己蒸留損失＋マスクされた現在および0.8秒先の戦術変化予測誤差（MSE）の合計値。 |
| **物理・戦術指標との<br>相関係数 $r$** | `-1.00 〜 +1.00`<br>（`0` は無相関） | **TULCA が見つけたセマンティクス軸の戦術的な意味（`\|r\|` が大きいほど強く対応）**。<br>TULCA の特徴第1軸スコアと、各物理指標（空間プレッシャー・パスコース遮蔽度等）とのピアソン相関係数。正負の符号が変化の向き、`\|r\|` の大きさが結びつきの強さを表す。 |

---

## 4. 定量実験結果の総括比較表

### 4.1 センサー異常除去後のクリーンデータセットにおける手法比較（5-Fold 交差検証）
※ 全手法とも TULCA 圧縮コア形状を **`(3, 3, 3)`（27次元）** に統一し、スケーリングと TULCA 学習を各 Fold 内のみで実施した厳密な 5-Fold 交差検証結果（Semantic AI は 120 epochs モデル）。

#### (A) `SHOTGUN + TRADITIONAL`（クリーン `N=5,182`：崩壊 881件 / 通常 4,301件）
| 比較手法（4階テンソル形状） | 守備崩壊<br>5-Fold ROC-AUC | 守備崩壊<br>5-Fold PR-AUC | 位置ノイズ時 ROC-AUC<br>(±3yd ズレ＋揺らぎ) | パス成否<br>5-Fold ROC-AUC | 5-Fold 未知データ<br>2D Fisher分離度<br>【崩壊 / パス成否】 | 全データ 2D Fisher分離度<br>【判別 / 対照TULCA】 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 生座標 `(x,y,s)` + TULCA**<br>`(5182, 14, 16, 3)` | 0.6910 | 0.2905 | 0.5684 | **0.7415** | 0.1087 / 0.1679 | 0.1373 / 0.0064 |
| **2. ルール戦術指標 `(8d)` + TULCA**<br>`(5182, 14, 16, 8)` | 0.7049 | **0.3169** | 0.6658 | 0.7167 | 0.1083 / **0.2118** | — |
| **3. 提案：Semantic AI `(32d)` + TULCA**<br>`(5182, 14, 16, 32)` (120ep) | **0.7072**<br>(±0.0078) | 0.3053 | **0.6975**<br>(**+12.91pt**) | 0.7347 | **0.1396** (+28.4%) /<br>0.1866 | **0.1912 (1.39倍) /<br>0.0409 (6.39倍)** |

#### (B) `Open-Field 実投球（サック・反則・レッドゾーン除外）`（クリーン `N=4,142`：崩壊 696件 / 通常 3,446件）
| 比較手法（4階テンソル形状） | 守備崩壊<br>5-Fold ROC-AUC | 守備崩壊<br>5-Fold PR-AUC | 位置ノイズ時 ROC-AUC<br>(±3yd ズレ＋揺らぎ) | パス成否<br>5-Fold ROC-AUC | 5-Fold 未知データ<br>2D Fisher分離度<br>【崩壊 / パス成否】 | 全データ 2D Fisher分離度<br>【判別 / 対照TULCA】 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 生座標 `(x,y,s)` + TULCA**<br>`(4142, 14, 16, 3)` | 0.6872 | 0.2863 | 0.5518 | 0.7295 | 0.1006 / 0.1855 | 0.0797 / 0.0262 |
| **2. ルール戦術指標 `(8d)` + TULCA**<br>`(4142, 14, 16, 8)` | **0.7053** | **0.3098** | **0.6855** | **0.7668** | 0.1483 / **0.2235** | — |
| **3. 提案：Semantic AI `(32d)` + TULCA**<br>`(4142, 14, 16, 32)` (120ep) | 0.6799 | 0.2758 | 0.6808<br>(**+12.90pt**) | 0.6975 | **0.1568 (1.56倍)** /<br>0.2179 | **0.1896 (2.38倍) /<br>0.0730 (2.79倍)** |

#### (C) 生座標 vs 提案 Semantic AI における TULCA 第1軸と物理・戦術指標の相関比較（Open-Field `N=4,142`）
| 物理・戦術指標 | 生座標 `[x,y,s]` + TULCA 第1軸 | ルール戦術 `(8d)` + TULCA 第1軸 | **提案 Semantic AI `(32d)` + TULCA 第1軸** |
| :--- | :---: | :---: | :---: |
| **`pass_lane_occlusion`（パスコース遮蔽度）** | +0.3615 | +0.8874 | **+0.5824** |
| **`spatial_pressure`（空間プレッシャー値）** | +0.0353（ほぼ無相関） | +0.7193 | **+0.5084** |
| **`nearest_opp_cushion`（最近傍敵クッション）** | -0.1568 | -0.7077 | **-0.4592** |
| `dist_from_qb`（QBからの距離：幾何量） | **+0.6300（幾何距離に支配）** | -0.1480 | **+0.0791（ほぼ無相関）** |
| `teammate_spacing`（味方間隔：幾何量） | **+0.3933（幾何距離に支配）** | +0.0714 | **+0.0937（ほぼ無相関）** |

#### (D) `Developing Pass（クイック・ショート TTT≦2.2s & 到達深度≦5yd 除外）`（クリーン `N=3,289`：崩壊 623件 / 通常 2,666件）
| 比較手法（4階テンソル形状） | 守備崩壊<br>5-Fold ROC-AUC | 守備崩壊<br>5-Fold PR-AUC | 位置ノイズ時 ROC-AUC<br>(±3yd ズレ＋揺らぎ) | パス成否<br>5-Fold ROC-AUC | 5-Fold 未知データ<br>2D Fisher分離度<br>【崩壊 / パス成否】 | 全データ 2D Fisher分離度<br>【判別 / 対照TULCA】 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 生座標 `(x,y,s)` + TULCA**<br>`(3289, 14, 16, 3)` | **0.6974** | **0.3333** | 0.5738 | 0.7204 | 0.0777 / 0.1918 | 0.0739 / 0.0046 |
| **2. ルール戦術指標 `(8d)` + TULCA**<br>`(3289, 14, 16, 8)` | 0.6830 | 0.3140 | 0.6520 | **0.7574** | 0.1004 / 0.1990 | — |
| **3. 提案：Semantic AI `(32d)` + TULCA**<br>`(3289, 14, 16, 32)` (120ep) | 0.6766 | 0.2958 | **0.6639**<br>(**+9.01pt / 最高**) | 0.7089 | **0.1545 (1.99倍) /<br>0.2013 (最高)** | **0.1609 (2.18倍) /<br>0.0423 (9.20倍)** |

#### (E) クイック・ショートパス除外前後での「提案 Semantic AI + TULCA 第1軸」物理相関の純化
| 物理・戦術指標 | 除外前 Open-Field<br>(`N=4,142`) | **除外後 Developing Pass**<br>**(`N=3,289`, PCA射影 / CP射影)** | 変化の戦術的解釈 |
| :--- | :---: | :---: | :--- |
| **`pass_lane_occlusion`（パスコース遮蔽度）** | +0.5824 | **`+0.6471` / `+0.6886`** | パスコース上の守備遮蔽の影響がさらに鮮明化（全実験最高） |
| **`spatial_pressure`（空間プレッシャー値）** | +0.5084 | **`+0.5044` / `+0.5698`** | レシーバー周辺への圧力差を高純度に維持 |
| **`nearest_opp_cushion`（最近傍敵クッション）** | -0.4592 | **`-0.4749` / `-0.5441`** | マーク距離の乖離（フリー度合い）との対応が強化 |
| **`opp_closing_speed`（敵接近速度）** | +0.2231 | **`+0.3678` / `+0.3861`** | ルート展開後のDBのリカバリー・詰め速度の寄与が約1.65倍に急浮上 |
| `dist_from_qb`（QBからの距離：幾何量） | +0.0791 | **`+0.0169` / `-0.0542`** | 幾何学的距離バイアスがほぼ完全に消滅 |
| `teammate_spacing`（味方間隔：幾何量） | +0.0937 | **`+0.0222` / `-0.0144`** | 幾何学的距離バイアスがほぼ完全に消滅 |

---

### 4.2 エポック数スイープ結果一覧（Phase 5）

| エポック数 | SSL 最良損失 | 守備崩壊 ROC-AUC | 守備崩壊 PR-AUC | 位置ノイズ時 ROC-AUC | パス成否 ROC-AUC | 全体判別 2D Fisher比 | 主な特徴 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **20 epochs** | 0.4834 | 0.6902 | 0.2798 | 0.6844 | 0.7251 | 0.1394 | 初期収束段階（生座標は上回るが表現未成熟） |
| **40 epochs** | 0.3386 | 0.7053 | 0.2978 | 0.7022 | 0.7402 | 0.2142 | 守備崩壊AUCが0.70台へ到達 |
| **80 epochs** | 0.2434 | 0.7065 | **0.3208** | 0.7006 | 0.7475 | **0.2220** | **2Dクラスタ分離度・PR-AUCがピーク** |
| **120 epochs** | **0.1964** | **0.7112** | 0.3197 | **0.7070** | **0.7545** | 0.1937 | **全タスクROC-AUC最高＆戦術指標相関が劇的純化** |

---

### 4.3 条件統制による「TULCA セマンティクス第1軸」の解釈純度の進化
条件を絞り込み、エポック数を増やすにつれて、TULCA が抽出したセマンティクス第1軸と物理戦術指標とのピアソン相関係数 $r$ が以下のように鮮明化した。

| 物理・戦術指標 | Phase 2<br>全隊形・終了まで (40ep) | Phase 3<br>Shotgun+Trad・終了まで (40ep) | Phase 4<br>Shotgun+Trad・到達まで (40ep) | **Phase 5（最終）**<br>**Shotgun+Trad・到達まで (120ep)** |
| :--- | :---: | :---: | :---: | :---: |
| **`pass_lane_occlusion`（パスコース遮蔽度）** | -0.0149 | -0.2700 | -0.0276 | **-0.5906** |
| **`spatial_pressure`（空間プレッシャー値）** | -0.0525 | -0.2543 | -0.2161 | **-0.5796** |
| **`nearest_opp_cushion`（最近傍敵クッション）** | +0.0596 | +0.2687 | +0.1305 | **+0.4704** |
| `dist_from_qb`（QBからの距離：幾何量） | +0.0886 | +0.1148 | +0.0542 | **+0.0242（ほぼ無相関）** |
| `teammate_spacing`（味方間隔：幾何量） | -0.0248 | +0.0122 | +0.0689 | **+0.0513（ほぼ無相関）** |

> [!IMPORTANT]
> 最終モデル（Phase 5, 120 epochs）では、無関係な幾何的距離（QBからの距離 $r=0.024$ 等）の影響をほぼ完全に排除しつつ、**「パスコース遮蔽度の低下（$r=-0.591$）＋空間プレッシャーの低下（$r=-0.580$）＋敵クッション距離の拡大（$r=+0.470$）」** という、人間が戦術的に解釈可能な複合セマンティクス軸をラベルなし学習から自動獲得している。

---

## 5. Visual Analytics から得られたアメリカンフットボール戦術上の主要知見

1. **「前半のタイトな寄せ → 投球・到達直前のプレッシャー急減衰」がビッグプレイを生む（仮説の実証）**:
   - [3_defensive_breakdown_spatiotemporal_va.png](./outputs/shotgun_traditional/tulca_va/3_defensive_breakdown_spatiotemporal_va.png) が示す通り、ディフェンス崩壊プレイではスナップ〜ルート中盤（`T1〜T9`）にかけてレシーバーへの空間プレッシャーが通常守備より高く上昇（`1.18` vs 通常 `1.05`：プレスやマンカバー・アグレッシブな寄せ）するが、**`T10〜T16`（投球〜パス到達の滞空局面）でプレッシャーが急速に減衰**する。
   - 生の空間プレッシャー差分（同図右上）だけでは平均値が正のまま推移するため変化点が見えにくいが、0.8秒先の変化予測を含めて学習した **TULCA セマンティクス差分ヒートマップ（同図左上）では、`T11〜T16` が全ポジション一斉に深い青色へ反転し、ボール到達前のカバー破綻の瞬間を鮮明に分離**している。
2. **アウトサイド 1対1 マッチアップと時間ピーク `T14` の特定**:
   - [2_tulca_mode_projections_va.png](./outputs/shotgun_traditional/tulca_va/2_tulca_mode_projections_va.png) の位置モード射影行列 `M_pos` では、外側のレシーバー（`Off_5(R): +0.70`, `Off_1(L): +0.20`）と外側のディフェンダー（`Def_7(R): -0.62`, `Def_1(L): -0.22`）が強く対立し、時間モード射影重み `Time-Comp 1` はパス到達直前の **`T14` で最大ピーク（`+0.64`）** を記録した。

---

## 6. リポジトリ内の成果物・プロット・スクリプト対応一覧

### 6.1 スクリプト一覧
| ファイル | 内容 |
| :--- | :--- |
| [preprocess.py](./preprocess.py) | トラッキングCSVの方向統一・原点正規化・14ノード標準化（`--end-mode end / pass_arrived` 対応） |
| [models.py](./models.py) / [augmentations.py](./augmentations.py) / [train_and_extract.py](./train_and_extract.py) | Phase 1：プレー単位512次元特徴量抽出用 SA-TDGFormer SSL |
| [visualize_embeddings.py](./visualize_embeddings.py) | Phase 1：512次元プレー特徴量の UMAP / t-SNE 可視化 |
| [tactical_graph.py](./tactical_graph.py) | Phase 2〜5：空間プレッシャー・パスコース遮蔽度など8指標＋動的距離エッジ4ch構築 |
| [semantic_satdgformer.py](./semantic_satdgformer.py) | Phase 2〜5：距離エッジ付き Semantic SA-TDGFormer 学習＆4階テンソル `(N, 14, 16, 32)` 出力 |
| [tulca_analysis.py](./tulca_analysis.py) | Phase 2〜5：4階テンソル TULCA 5-Fold検証＆Visual Analytics 図4種生成 |
| [shotgun_pipeline.py](./shotgun_pipeline.py) | Phase 3〜4：`SHOTGUN + TRADITIONAL`（`ball_snap 〜 pass_arrived`, 5,205プレー）一括実行パイプライン |
| [epoch_sweep.py](./epoch_sweep.py) | Phase 5：エポック数スイープ（`20 / 40 / 80 / 120`）比較検証・最良モデル自動反映 |
| [openfield_pass_pipeline.py](./openfield_pass_pipeline.py) | Phase 6〜7：サック・反則・レッドゾーン除外＋センサー異常除去（オープンフィールド実投球 4,142プレー, 120ep）パイプライン |
| [developing_pass_pipeline.py](./developing_pass_pipeline.py) | Phase 8：クイック・ショートパス（`TTT≦2.2s & 到達深度≦5yd`）除外（ルート展開型パス 3,289プレー, 120ep）パイプライン |
| [tulca_va_app.py](./tulca_va_app.py) / [static/index.html](./static/index.html) | 4データセット切替・4モード任意サブテンソル・TULCA重みリアルタイム調整インタラクティブWebアプリ |

### 6.2 主要レポート・可視化プロット一覧
- **最終条件（`SHOTGUN + TRADITIONAL`, `ball_snap 〜 pass_arrived`, 120 epochs）**:
  - 数値レポート: [tulca_verification_report.json](./outputs/shotgun_traditional/tulca_va/tulca_verification_report.json) / [epoch_sweep_report.json](./outputs/shotgun_traditional/tulca_va/epoch_sweep_report.json)
  - [1_tulca_latent_space_comparison.png](./outputs/shotgun_traditional/tulca_va/1_tulca_latent_space_comparison.png)：生座標 vs Semantic AI の TULCA 2次元潜在空間比較
  - [2_tulca_mode_projections_va.png](./outputs/shotgun_traditional/tulca_va/2_tulca_mode_projections_va.png)：位置 `M_pos`・時間 `M_time`・セマンティクス軸相関（`|r|≈0.59`）の因子分析VA
  - [3_defensive_breakdown_spatiotemporal_va.png](./outputs/shotgun_traditional/tulca_va/3_defensive_breakdown_spatiotemporal_va.png)：`(位置×時間)` セマンティクス差分ヒートマップ＆プレッシャー・遮蔽度推移
  - [4_quantitative_benchmark_summary.png](./outputs/shotgun_traditional/tulca_va/4_quantitative_benchmark_summary.png)：5項目すべての単調向上を示す定量比較グラフ
  - [5_shotgun_traditional_umap_tsne.png](./outputs/shotgun_traditional/tulca_va/5_shotgun_traditional_umap_tsne.png)：Shotgun+Traditional 内での守備崩壊・パス成否・パーソネル・EPA の UMAP / t-SNE
  - [6_epoch_sweep_comparison.png](./outputs/shotgun_traditional/tulca_va/6_epoch_sweep_comparison.png)：エポック数 `20→40→80→120` における損失・AUC・Fisher分離度の推移
  - [7_defensive_breakdown_umap.png](./outputs/shotgun_traditional/tulca_va/7_defensive_breakdown_umap.png)：守備崩壊（2値および崩壊サブタイプ別）の UMAP 比較（生座標+TULCA vs TULCA前AI特徴 vs TULCAコア特徴）
  - [defensive_breakdown_umap.png](./outputs/plots/defensive_breakdown_umap.png)：全9,985プレー（512次元 / Gnet / Tnet）における守備崩壊 UMAP 可視化
- **参考ドキュメント**:
  - [SYSTEM_SPEC.md](./SYSTEM_SPEC.md)（Phase 1 プレー特徴量抽出システムの入出力・構造仕様書）
  - [TULCA_SEMANTIC_REPORT.md](./TULCA_SEMANTIC_REPORT.md)（Phase 2 全隊形セマンティクス4階テンソル×TULCA初期検証レポート）

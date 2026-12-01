# セマンティクス4階テンソル × TULCA 比較分析システム 設計・検証レポート

本資料は、選手の生のトラッキング座標 `(x, y)` が持つ幾何学的ノイズへの依存を解消するため、**距離エッジ付き時空間AI（Semantic SA-TDGFormer）** で高次セマンティクス特徴を抽出し、**4階テンソル（プレイ × 位置 × 時間 × セマンティクス特徴）** を構築して **TULCA（Tensor Unified Linear Comparative Analysis）** で比較分析（Visual Analytics）を行った設計仕様および検証結果をまとめたものです。

---

## 1. 全体パイプライン構造

```mermaid
flowchart LR
    A["生トラッキングデータ: (N, 3, 64, 14) [x, y, s]"] --> B["戦術関係グラフ構築: tactical_graph.py"]
    B --> C["ノード戦術特徴 8ch (生x,y除外) + 動的距離エッジ 4ch"]
    C --> D["距離エッジ付き SA-TDGFormer SSL: semantic_satdgformer.py"]
    D --> E["4階セマンティクステンソル: (9985, 14, 16, 32)"]
    E --> F["TULCA 比較分解 (コア 3×3×3): tulca_analysis.py"]
    F --> G["Visual Analytics: 潜在空間・因子重み・守備崩壊パターン分析"]
```

### 構成ファイル一覧

| ファイル | 役割 | 主な入出力 |
| :--- | :--- | :--- |
| [tactical_graph.py](file:///home/riku/SA_TDGFormer/tactical_graph.py) | 座標平行移動不変な戦術関係特徴＆動的距離エッジ構築 | 出力: [nfl_tactical_graph.npz](file:///home/riku/SA_TDGFormer/data/nfl_tactical_graph.npz) |
| [semantic_satdgformer.py](file:///home/riku/SA_TDGFormer/semantic_satdgformer.py) | 距離エッジ ST-GCN + エッジバイアス Transformer の自己教師あり学習＆4階テンソル抽出 | 出力: [semantic_4d_tensor.npz](file:///home/riku/SA_TDGFormer/outputs/semantic_4d_tensor.npz) `(9985, 14, 16, 32)` |
| [tulca_analysis.py](file:///home/riku/SA_TDGFormer/tulca_analysis.py) | 生座標4階テンソル vs セマンティクス4階テンソルの TULCA 定量検証＆Visual Analytics | 出力: [tulca_verification_report.json](file:///home/riku/SA_TDGFormer/outputs/tulca_va/tulca_verification_report.json) ほか VA 図4種 |

---

## 2. 時空間グラフとセマンティクス空間の設計

### 2.1 生座標 `(x, y)` を排除した戦術関係ノード特徴（`C_rel = 8`）と動的距離エッジ（`E = 4`）
絶対座標のズレやノイズ的移動に引きずられないよう、選手間距離・接近速度・パスコース幾何から以下の特徴とエッジを定義しました：

| チャネル | 名称 | 物理・戦術的意味 |
| :---: | :--- | :--- |
| `ch 0` | `spatial_pressure` | 敵陣営からの連続空間プレッシャー値 $\sum_{u \in \text{Opp}} \exp(-d_{vu}^2 / 2\sigma^2)$（$\sigma=4.5\text{ yd}$） |
| `ch 1` | `nearest_opp_cushion` | 最近傍の敵選手までの分離距離（クッション距離 `/ 15 yd`） |
| `ch 2` | `opp_closing_speed` | 最近傍敵選手との接近速度 $-\Delta d_{\min}/\Delta t$（正＝間合い縮小、負＝引き離し） |
| `ch 3` | `pass_lane_occlusion` | QB→各レシーバー線分に対する守備選手のパスコース遮蔽度（垂線距離ガウス減衰 $\sigma=2.5\text{ yd}$） |
| `ch 4` | `dist_from_qb` | QBからの相対距離 `/ 20 yd`（ルート深さ・カバー深さ） |
| `ch 5` | `dist_from_ball` | ボールからの相対距離 `/ 20 yd`（ボール集散度） |
| `ch 6` | `vel_toward_ball` | ボール方向への速度射影成分 `/ 10 yd/s` |
| `ch 7` | `teammate_spacing` | 味方最近傍距離 `/ 15 yd`（バンチ/スタック vs 孤立アイランド） |

- **動的距離エッジ `e_sem: (N, 4, 16, 14, 14)`**: (0) 味方間ガウス近接度、(1) 敵味方間カバー近接度、(2) 接近速度重み付き相互作用、(3) ボール中心近接度。

### 2.2 Semantic SA-TDGFormer による4階テンソル構築
- **`DistanceEdgeGnet`**: 役割トポロジー3分割＋時間変化する動的距離エッジ4種を伝播する ST-GCN ＋ マルチスケール膨張時間畳み込み（TDCN）。
- **`EdgeBiasedTnet`**: 選手間距離エッジを Spatial Self-Attention のアテンションバイアスとして直接注入した Trajectory Transformer。
- **自己教師あり学習（ラベル完全不使用・40エポック）**:
  1. ストリーム間対照損失（InfoNCE）
  2. 非対称 EMA 自己蒸留損失
  3. **マスク戦術状態＋0.8秒先の将来プレッシャー/遮蔽度変化予測**: 75%マスクされた状態から、`D_emb = 32` ボトルネック経由で現在および将来の戦術変化を予測させることで、単なる現時点の位置ではなく「これからカバーが崩れるか／パスコースが空くか」という高次戦術文脈を32次元軸へ凝縮。
- **構築された4階テンソル**:
  $$\mathcal{X}_{\text{semantic}} \in \mathbb{R}^{9985 \times 14 \times 16 \times 32} \quad (\text{プレイ} \times \text{位置スロット} \times \text{時間フェーズ} \times \text{セマンティクス特徴})$$

---

## 3. TULCA 比較検証結果（生座標ベースライン vs 提案手法）

全手法とも TULCA による圧縮後コアテンソル形状を **`(3, 3, 3)`（計27次元）に完全統一** し、5-Fold 交差検証（スケーリングと TULCA 射影行列を各学習 Fold 内のみで推定）で厳密比較しました。

### 3.1 定量評価サマリー（[4_quantitative_benchmark_summary.png](file:///home/riku/SA_TDGFormer/outputs/tulca_va/4_quantitative_benchmark_summary.png)）

| 比較対象 4階テンソル | TULCA 2D 分離度 (Fisher比)<br>【守備崩壊 vs 通常】 | TULCA 2D 分離度 (Fisher比)<br>【パス成功 vs 不成功】 | 位置ノイズ耐性 ROC-AUC<br>（±3yd ズレ＋±1yd 揺らぎ） | パス戦術成否<br>5-Fold ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **1. 生データ `(x, y, s)` + TULCA** `(9985,14,16,3)` | 0.1459 | 0.3701 | 0.6402（-0.136 急落） | 0.8073 |
| **2. ルール戦術指標 `(8ch)` + TULCA** `(9985,14,16,8)` | 0.2866（1.96倍） | 0.7854（2.12倍） | 0.7453 | 0.8772 |
| **3. 提案：Semantic AI `(32d)` + TULCA** `(9985,14,16,32)` | **0.4419（3.03倍）** | **1.2092（3.27倍）** | **0.7533（劣化ほぼゼロ）** | **0.9002（+9.3pt）** |

> [!IMPORTANT]
> **検証から得られた3つの核心的知見**
> 1. **TULCA 潜在空間上の群間分離度が 3.0〜3.3倍に向上**: 生座標 `(x, y, s)` では選手の立ち位置や移動距離のばらつきに引きずられて通常プレイと特定プレイが大きく重なるのに対し（Fisher比 `0.146`）、Semantic AI 4階テンソルでは判別TULCA・対照TULCAともに **約3倍以上のクラス分離度**（`0.442` / パス成否では `1.209`）を達成しました（[1_tulca_latent_space_comparison.png](file:///home/riku/SA_TDGFormer/outputs/tulca_va/1_tulca_latent_space_comparison.png)）。
> 2. **位置ズレ・ノイズ的動きに対する圧倒的な頑健性**:  ±3ヤードの立ち位置シフト＋±1ヤードの選手ノイズを加えると、生座標＋TULCAの精度は `0.776 → 0.640` へと大きく崩壊しますが、提案手法は `0.753` を維持しました。
> 3. **純粋な戦術構造（パス成否）での大幅な精度向上**: `playResult >= 20` にはプレー終了時点の `x >= 20` という事後的な移動距離そのものが含まれるのに対し、移動距離だけでは判別できない「パス成功 vs 不成功/サック」では、生座標 `0.8073` → ルール戦術特徴 `0.8772` → **Semantic AI `0.9002`（+9.3pt）** と段階的かつ明確に高精度化しました。

---

## 4. TULCA Visual Analytics による「ディフェンスの綻び」要因分析

[2_tulca_mode_projections_va.png](file:///home/riku/SA_TDGFormer/outputs/tulca_va/2_tulca_mode_projections_va.png) および [3_defensive_breakdown_spatiotemporal_va.png](file:///home/riku/SA_TDGFormer/outputs/tulca_va/3_defensive_breakdown_spatiotemporal_va.png) から、ディフェンス崩壊プレイ（1,776件：`EPA ≧ 1.5` または `20yd以上獲得`）と通常守備プレイ（8,209件）を分ける明確な時空間パターンが抽出されました。

1. **「前半の過剰接近 → ルートブレイク後の空間プレッシャー急落」パターン（仮説の実証）**:
   - スナップ直後〜中盤前半（`T1〜T6`）では、ビッグプレイ被弾時の方がレシーバーへの空間プレッシャー値が**むしろ高い**（`T6` で `1.20` vs 通常 `1.09`、クッション距離も `3.7 yd` まで縮小＝プレスやマンカバー・ブリッツでの強い初期寄りに相当）。
   - しかしルートブレイク局面（**`T7〜T12`**）に入ると、ビッグプレイ被弾群では空間プレッシャーが **`1.20 → 1.02` へと急激に低下して通常守備群を下回り（T9で逆転）**、同時に最近傍守備選手とのクッション距離が **`3.7 yd → 5.5 yd` へと一気に拡大** しています。
   - すなわち、**「初期にタイトに寄りすぎた後にレシーバーに振り切られる急激なプレッシャー低下パターン」** こそがディフェンスの決定的な綻びとなっていることが、95%信頼区間付きで明確に可視化されました。
2. **位置モード射影行列 `M_pos` の解釈**:
   - 第1成分（`Pos-Comp 1`）では外側のスキルレシーバー（`Off_1(L): +0.36`, `Off_5(R): +0.35`）と外側のディフェンダー（`Def_1(L): -0.27`, `Def_7(R): -0.25`）が正負対称に大きな重みを持ち、**アウトサイドの1対1マッチアップの勝敗**がビッグプレイ発生の主因であることを捉えています。

---

## 5. 再実行方法・出力データ利用例

```bash
# 1. 戦術関係グラフ構築 (data/nfl_tactical_graph.npz)
/home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/tactical_graph.py

# 2. 距離エッジ付き Semantic SA-TDGFormer 学習 & 4階テンソル抽出 (outputs/semantic_4d_tensor.npz)
/home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/semantic_satdgformer.py --epochs 40

# 3. TULCA 比較検証 & Visual Analytics 画像出力 (outputs/tulca_va/)
/home/riku/SA_TDGFormer/.venv/bin/python /home/riku/SA_TDGFormer/tulca_analysis.py
```

### TULCA 結果データの読み込み例
```python
import numpy as np

# 4階セマンティクステンソル (9985, 14, 16, 32)
X_sem = np.load("/home/riku/SA_TDGFormer/outputs/semantic_4d_tensor.npz")["X_semantic"]

# TULCA 圧縮コアテンソル・各モード射影行列
res = np.load("/home/riku/SA_TDGFormer/outputs/tulca_va/tulca_results.npz")
Z_sem_disc = res["Z_sem_disc"]  # (9985, 3, 3, 3)
M_pos, M_time, M_feat = res["M_pos"], res["M_time"], res["M_feat"]
```

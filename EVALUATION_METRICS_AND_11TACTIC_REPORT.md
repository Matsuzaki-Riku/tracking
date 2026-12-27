# 5軸・14評価指標の体系的定義と全11戦術モデル直接比較レポート
## （提案 `Semantic SA-TDGFormer (32d)` vs 元の `SA-TDGFormer (Direct D=512)`）

対象母集団: NFL 2018 非ブリッツ統制パスプレー **`N = 2,492`（守備崩壊 `BD = 429`, 事前確率 $\pi = 17.2\%$）**  
評価プロトコル: **完全リークゼロ 5-Fold Stratified Cross-Validation**（閾値最適化・Platt 確率較正・標準化・TULCA 射影をすべて各 Fold の学習データ内のみで適合）

---

## 1. 新たに導入した「5軸・14評価指標」体系の全体像

従来の単一指標（`ROC-AUC` と `2D Fisher比`）だけでは、**「上位スカウティングで本当に当たるか」「不均衡クラスで閾値判定が機能するか」「確率予測が過信していないか」「2D 可視化が元の構造を歪めていないか」「ボール座標ショートカットに頼っていないか」**を見抜くことができません。

そこで本研究では、**既存 4 指標＋新規導入 10 指標（関連派生含め計 18 項目を算出）**からなる **5 軸評価体系** を構築しました。

| 評価軸 | 指標名 (記号) | 区分 | 良否 | 値域 | 実務・研究での役割 |
|---|---|---|---|---|---|
| **Axis I: ランキング識別** | 5-Fold ROC-AUC (`AUC_ROC` + 95%CI, $p$ vs Raw) | 既存＋**拡張** | 高いほど良 | $[0, 1]$ | 全閾値平均の順位識別力＋ブートストラップ有意差検定 |
| | 5-Fold PR-AUC (`AP`) | 既存 | 高いほど良 | $[0, 1]$ | 希少な崩壊（14〜19%）に対する適合率重視の識別力 |
| | **Lift@Top-10% / Top-20%** (`Lift@10%`, `20%`) | **NEW** | 高いほど良 | $[0, 1/\pi]$ | 上位 10% / 20% だけ映像確認した時の崩壊発見倍率 |
| | **Precision@Top-10%** (`P@10%`) | **NEW** | 高いほど良 | $[0, 1]$ | 最上位リスク 10% のうち実際に守備崩壊である的中率 |
| **Axis II: 不均衡決定性能** | **Matthews 相関係数 (`MCC`)** | **NEW** | 高いほど良 | $[-1, 1]$ | 混同行列 4 要素すべてを使う不均衡データ最強の単一指標 |
| | **Youden's J 統計量 (`J`)** | **NEW** | 高いほど良 | $[-1, 1]$ | 崩壊検出率(TPR)と通常阻止率(TNR)のバランス |
| | **均衡正解率 (`BAcc`)** | **NEW** | 高いほど良 | $[0, 1]$ | クラス頻度に偏らない正解率（ランダム = 0.50） |
| **Axis III: 確率較正** | **Brier Skill Score (`BSS`)** | **NEW** | 高いほど良 | $(-\infty, 1]$ | 事前確率予測比の確率精度改善率（過学習・過信を即検知） |
| | **期待較正誤差 (`ECE`, 10-bin)** | **NEW** | 低いほど良 | $[0, 1]$ | 予測確率と実測崩壊率のズレ（確率の信頼性） |
| **Axis IV: 潜在幾何・忠実度** | 未知 2D Fisher 比 (`F_2D`) | 既存 | 高いほど良 | $[0, \infty)$ | TULCA コア PCA 上位 2 次元での未知分離度 |
| | **未知コア Mahalanobis 距離 (`D_M`)** | **NEW** | 高いほど良 | $[0, \infty)$ | 2D 射影歪みのない TULCA コア全体でのクラス間距離 |
| | **多様体局所忠実度 (`T_15`: UMAP / PCA)** | **NEW** | 高いほど良 | $[0, 1]$ | 2D 可視化が元の高次コア近傍をどれだけ忠実に保持するか |
| **Axis V: 頑健性・戦術純度** | **並進シフト耐性 (`AUC_shift`, ±3yd)** | **NEW** | 高いほど良 | $[0, 1]$ | フィールド全体平行移動への不変性（`Semantic` は完全不変） |
| | ジッター耐性 (`AUC_jit`, ±3yd+1yd/frame) | 既存 | 高いほど良 | $[0, 1]$ | 高周波センサノイズ混入時の平滑化・頑健性 |
| | **ボール非依存選手注意比率 (`BFPAR`)** | **NEW** | 高いほど良 | $[0, 1]$ | ボール座標ショートカットを避け選手 13 名を見ている割合 |
| | **戦術過程最大相関 (`max|r_proc|`)** | **NEW** | 高いほど良 | $[0, 1]$ | 圧力・クッション・詰め速度・遮蔽度との最大相関（解釈性） |

---

## 2. 新規導入指標の数式定義

- **Lift@Top-K% & Precision@Top-K%（Axis I）** — 正例率 $\pi = \frac{1}{N}\sum_{i=1}^N y_i$、スコア上位 $K = \lfloor \alpha N \rfloor$ 件のインデックス集合を $\mathcal{I}_K$ とする:
  $$\text{Precision@}K = \frac{1}{K}\sum_{i \in \mathcal{I}_K} y_i, \qquad \text{Lift@}K = \frac{\text{Precision@}K}{\pi}$$
- **Paired Bootstrap 信頼区間・$p$値（Axis I）** — 層化復元抽出を $B=800$ 回実施し、$\text{AUC}_{\text{model}}^{(b)} - \text{AUC}_{\text{raw}}^{(b)}$ の両側 $p$ 値を算出。
- **Matthews 相関係数 MCC / Youden's $J$（Axis II）** — 閾値 $\tau_k^*$ は必ず Fold $k$ の**学習データのみ**で Youden's $J$ を最大化する値を選択し、未知テストに適用:
  $$\text{MCC} = \frac{TP\cdot TN - FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}, \qquad J = \text{TPR} + \text{TNR} - 1$$
- **Brier Skill Score / ECE（Axis III）** — 1D Platt 較正を学習 Fold のみで適合して得た較正済み確率 $\hat{p}_i$ に対し:
  $$\text{BS} = \frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2, \qquad \text{BSS} = 1 - \frac{\text{BS}}{\pi(1-\pi)}, \qquad \text{ECE} = \sum_{m=1}^{10} \frac{|B_m|}{N}\left|\text{acc}(B_m) - \text{conf}(B_m)\right|$$
- **未知コア Shrinkage Mahalanobis 距離 $D_M$（Axis IV）** — 学習 Fold の TULCA コア群内共分散 $\hat{\boldsymbol{\Sigma}}_W$（次元 $d \le 64$）を正則化し $\hat{\boldsymbol{\Sigma}}_{\text{reg}} = 0.85\,\hat{\boldsymbol{\Sigma}}_W + 0.15\,\frac{\operatorname{tr}(\hat{\boldsymbol{\Sigma}}_W)}{d}\mathbf{I}$ とし、未知テストのクラス平均差 $\boldsymbol{\delta}_{\text{te}} = \boldsymbol{\mu}_{1,\text{te}} - \boldsymbol{\mu}_{0,\text{te}}$ を評価:
  $$D_M = \sqrt{\max\!\left(0,\;\boldsymbol{\delta}_{\text{te}}^\top \hat{\boldsymbol{\Sigma}}_{\text{reg}}^{-1} \boldsymbol{\delta}_{\text{te}}\right)}$$
- **多様体局所忠実度 Trustworthiness $T_k$（Axis IV, $k=15$）** — 2D 座標で近傍 $k$ 位以内に入った点が元空間で $r(i,j)$ 位にある場合の罰則:
  $$T_k = 1 - \frac{2}{Nk(2N - 3k - 1)} \sum_{i=1}^{N}\sum_{j \in \mathcal{N}_k^{2D}(i)\setminus \mathcal{N}_k^{\text{orig}}(i)} \left(r(i,j) - k\right)$$
- **BFPAR / Process-Max $|r|$（Axis V）** — TULCA 空間モード行列 $M_{\text{pos}}$ の正規化行エネルギー $E_{\text{pos}}$ から:
  $$\text{BFPAR} = 1 - E_{\text{pos}}[\text{Ball}], \qquad \max|r_{\text{proc}}| = \max_{c \in \{\text{pressure, cushion, closing, occlusion}\}} \left|r(\text{Axis}_1, c)\right|$$

---

## 3. 全 11 戦術直接比較結果

![全11戦術 Semantic vs Original 直接対決 & 5軸平均プロファイル](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/fig1_11tactics_head_to_head_and_5axis.png)

![新指標ヒートマップ & 並進/ジッター頑健性比較](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/fig2_11tactics_new_metrics_heatmaps.png)

![確率較正曲線・Top-K獲得率・戦術純度マップ](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/fig3_calibration_lift_and_purity.png)

### 3.1 全 11 戦術マクロ平均（純教師なし SSL + 4D TULCA）

| モデル | ROC | PR | `Lift@10%` | `Lift@20%` | `MCC` | `J` | `BSS` | `ECE` | `F_2D` | `Core D_M` | `UMAP T_15` | `Shift` | `Jitter` | `BFPAR` | `max|r_proc|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw `(x,y,s)` | 0.658 | 0.321 | 1.97x | 1.85x | 0.200 | 0.250 | **-0.030** | **0.070** | 0.152 | 1.58 | 0.856 | 0.581 | 0.573 | 0.820 | 0.336 |
| Rule `(8ch)` | 0.672 | **0.349** | **2.35x** | 1.89x | 0.201 | 0.252 | -0.058 | 0.094 | 0.172 | **1.85** | — | **0.672** | 0.527 | — | — |
| **Sem Global (32d)** | 0.661 | 0.324 | 2.03x | 1.82x | 0.180 | 0.227 | -0.051 | 0.083 | 0.234 | 1.54 | 0.884 | **0.661** | 0.547 | 0.795 | 0.506 |
| **Sem Scratch (32d)** | 0.661 | 0.328 | 2.10x | 1.87x | 0.197 | 0.249 | -0.034 | 0.078 | 0.228 | 1.54 | **0.898** | **0.661** | 0.586 | 0.835 | **0.575** |
| **Sem WarmStart (32d)** | 0.659 | 0.327 | 2.10x | 1.82x | 0.190 | 0.239 | -0.044 | 0.081 | 0.229 | 1.53 | 0.885 | 0.659 | 0.539 | 0.793 | 0.528 |
| **Orig Global (D=512)** | **0.689** | 0.345 | 2.03x | **2.01x** | **0.230** | **0.290** | -0.052 | 0.088 | **0.257** | 1.69 | 0.881 | **0.666** | **0.661** | 0.811 | 0.457 |
| **Orig Scratch (D=512)** | 0.671 | 0.332 | 2.10x | 1.85x | 0.213 | 0.271 | -0.042 | 0.085 | 0.226 | 1.69 | 0.835 | 0.634 | 0.625 | **0.836** | 0.365 |
| **Orig WarmStart (D=512)** | 0.673 | 0.325 | 2.06x | 1.80x | 0.209 | 0.265 | -0.073 | 0.091 | 0.243 | 1.69 | 0.885 | 0.652 | 0.645 | 0.813 | 0.448 |

### 3.2 戦術別ベスト比較（`p` は Raw との Paired Bootstrap 検定）

| 戦術 (`N`, `BD`) | Raw | Rule | Sem Best (学習法) | `p` vs Raw | `Lift@10%` | `BSS` | Orig Best (学習法) | `p` vs Raw | `Lift@10%` | `BSS` |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|
| `off_3x1_Trips` (`1143`, `201`) | 0.680 | 0.677 | `0.717` (Scr) | 0.060 | **2.39x** | **+0.064** | **`0.721`** (Warm) | **0.035** | 2.10x | +0.045 |
| `off_2x2_Balanced` (`802`, `123`) | 0.617 | 0.698 | `0.706` (Warm) | **<0.001** | 2.20x | **+0.015** | **`0.709`** (Glob) | **0.003** | **2.69x** | +0.010 |
| `off_Condensed_Bunch` (`393`, `73`) | 0.659 | **0.661** | `0.582` (Glob) | 0.090 | 1.24x | -0.282 | `0.639` (Glob) | 0.520 | 1.79x | -0.143 |
| `def_1High_Press` (`736`, `138`) | 0.651 | **0.718** | `0.679` (Scr) | 0.218 | 1.87x | **+0.026** | `0.670` (Scr) | 0.428 | 2.02x | -0.033 |
| `def_1High_Off` (`500`, `96`) | **0.739** | 0.656 | `0.715` (Warm) | 0.548 | **2.40x** | **+0.010** | `0.679` (Glob) | 0.058 | 1.98x | -0.083 |
| `def_2High_Press` (`627`, `104`) | 0.673 | 0.699 | `0.672` (Glob) | 0.890 | **2.30x** | **+0.026** | **`0.702`** (Scr) | 0.498 | 2.10x | +0.010 |
| `def_2High_Off` (`629`, `91`) | 0.710 | 0.703 | `0.709` (Scr) | 0.973 | **3.07x** | +0.046 | **`0.758`** (Scr) | 0.140 | 2.96x | **+0.083** |
| `match_3x1_x_1High` (`512`, `93`) | 0.624 | 0.654 | **`0.724`** (Scr) | **0.003** | **2.16x** | **+0.041** | `0.694` (Warm) | **0.040** | **2.16x** | -0.026 |
| `match_3x1_x_2High` (`631`, `108`) | 0.642 | 0.623 | `0.675` (Warm) | 0.283 | **1.95x** | **-0.008** | **`0.713`** (Glob) | **0.038** | 1.85x | -0.023 |
| `match_2x2_x_1High` (`432`, `70`) | 0.533 | 0.565 | **`0.598`** (Scr) | 0.193 | **1.72x** | **-0.145** | `0.576` (Glob) | 0.338 | 0.86x | -0.338 |
| `match_2x2_x_2High` (`370`, `53`) | 0.711 | 0.740 | `0.700` (Scr) | 0.688 | 2.26x | -0.083 | **`0.774`** (Glob) | 0.238 | **2.45x** | **-0.032** |

---

## 4. 新評価指標から得られた 4 つの決定的な知見

1. **「識別・ジッター耐性」は元 `SA-TDGFormer (D=512)`、「解釈性・並進不変・可視化忠実度」は提案 `Semantic SA-TDGFormer (32d)` が圧勝**
   - `Orig Global (D=512)` は `ROC=0.689`, `MCC=0.230`, `J=0.290`, `Core D_M=1.69`, **`Jitter ROC=0.661`（Sem比 +0.114）** と生センサノイズ下の純粋な識別力で最良。
   - 一方、`Sem Scratch (32d)` は **`Process-Max |r|=0.575`（Orig比 +0.210, Raw比 +0.239）** と戦術的解釈純度で圧倒し、**`UMAP Trustworthiness T_15=0.898`** で 2D 可視化が最も忠実、かつ **`Shift ±3yd` に数理的に完全不変**（低下 `0.000`）。
2. **`ROC-AUC` が同点でも `Lift@10%` と `MCC` は大きく割れる**
   - `off_3x1_Trips`: ROC は `Sem 0.717 vs Orig 0.721` で互角だが、`Lift@10%` は **`Sem 2.39x vs Orig 2.10x`**。
   - `off_2x2_Balanced`: ROC は `Sem 0.706 vs Orig 0.709` で互角だが、**`Lift@10%` は `Orig 2.69x`**、**`MCC` は `Sem 0.250 vs Orig 0.200`**。
   - `def_2High_Off` では **`Sem Scratch` が `Lift@10% = 3.07x`（最上位 10% を見るだけでランダムの 3 倍以上崩壊を発見！）**。
3. **小標本（`N < 450`）での過信・過学習を `BSS` が正確に警告**
   - `off_Condensed_Bunch (N=393)`（`BSS: -0.282 / -0.143`）と `match_2x2_x_1High (N=432)`（`BSS: -0.145 / -0.338`）は `ROC` が `0.58〜0.64` 出ていても確率予測としては事前確率以下（**Platt 較正だけでは過学習を補正しきれない**）。
   - また `Pooled 4-Defense Shells (N=2,492)` でも `Raw` の確率較正が最も安定（`ECE=0.048, BSS=+0.024`）で、高次元ニューラル特徴の運用にはより強い正則化・温度スケーリングが有効。
4. **両モデルの推奨使い分け**
   - **映像スカウティング＆高周波ノイズ環境・総合ランキング精度重視** → **`Orig Global / Scratch (Direct D=512)` + 4D TULCA**
   - **コーチへの戦術根拠説明（圧力・遮蔽度・クッション）・座標シフト環境・忠実な 2D 可視化** → **`Sem Scratch / Warm-Start (32d)` + 4D TULCA**

---

## 5. 全11戦術 UMAP 多様体解析（TULCA前後比較・5-Fold 未知UMAP汎化検証）

得られた全11戦術のチェックポイント（再学習なし・44モデル＋Global 2モデル）から特徴テンソルを再抽出し、以下の 3 点を厳密に検証しました（[per_tactic_umap_study.py](file:///home/riku/SA_TDGFormer/per_tactic_umap_study.py) / [per_tactic_umap_report.json](file:///home/riku/SA_TDGFormer/outputs/per_tactic_studio/umap_study/per_tactic_umap_report.json)）。

1. **段階別アブレーション**: `Raw Direct UMAP` vs `Raw + 4D TULCA + UMAP` vs `Pre-TULCA SSL Direct UMAP`（TULCAなし） vs `Post-TULCA UMAP`（`Semantic 32d` / `Original D=512`）
2. **距離尺度比較**: TULCA コア `Z` 上での **`Euclidean` (`min_dist=0.20`) vs `Cosine` (`min_dist=0.25`)**
3. **厳密リークゼロ 5-Fold Out-of-Sample UMAP**: `UMAP.fit(F_tr) -> transform(F_te)`（`TULCA`・`UMAP`・`SVM/LR`・`kNN-15` すべて学習 Fold 内のみで適合）
4. **バグ修正**: `train_per_tactic_tulca_studio.py` の `knn15_lift` を全点平均から **正例（守備崩壊 `y=1`）中心の近傍濃縮度** $\mathbb{E}[y_j \mid j \in \mathcal{N}_{15}(i), y_i=1]/\pi$ へ修正し、全 22 個の `summary.json` を更新。

![UMAP段階別アブレーション (6戦術×5段階)](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/umap_fig1_stage_ablation_6tactics.png)

![全11戦術 Post-TULCA UMAP アトラス](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/umap_fig2_all11_tactics_dual_arch_atlas.png)

![5-Fold 未知UMAP汎化ベンチマーク](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/umap_fig3_5fold_out_of_sample_umap_benchmark.png)

### 5.1 全11戦術マクロ平均（5-Fold 未知UMAP汎化指標）

| モデル | 段階・距離尺度 | `OOF RBF-ROC` | `OOF Lin-ROC` | `Unseen Fisher` | `Unseen BD Lift` | `Unseen T_15` |
|---|---|---:|---:|---:|---:|---:|
| `Raw (x,y,s)` | Pre-TULCA Direct UMAP | 0.575 | 0.573 | 0.060 | 1.18x | 0.809 |
| `Raw (x,y,s)` | Post-TULCA Cosine | 0.650 | 0.661 | 0.165 | 1.45x | 0.805 |
| `Raw (x,y,s)` | Post-TULCA Euclidean | 0.635 | 0.648 | 0.133 | 1.27x | 0.803 |
| **`Sem Global (32d)`** | Pre-TULCA Direct UMAP | 0.639 | 0.616 | 0.073 | 1.25x | 0.818 |
| **`Sem Global (32d)`** | Post-TULCA Cosine | 0.642 | 0.649 | 0.192 | 1.38x | 0.856 |
| **`Sem Global (32d)`** | **Post-TULCA Euclidean** | **0.656** | **0.670** | 0.200 | 1.36x | **0.935** |
| **`Sem Scratch (32d)`** | Post-TULCA Euclidean | 0.644 | 0.669 | 0.196 | 1.33x | **0.937** |
| **`Sem Warm-Start (32d)`** | Post-TULCA Euclidean | 0.655 | 0.669 | 0.206 | 1.39x | 0.929 |
| **`Orig Global (D=512)`** | Pre-TULCA Direct UMAP | 0.578 | 0.585 | 0.059 | 1.23x | 0.827 |
| **`Orig Global (D=512)`** | Post-TULCA Cosine | 0.667 | 0.667 | 0.192 | **1.53x** | 0.851 |
| **`Orig Global (D=512)`** | **Post-TULCA Euclidean** | **0.676** | **0.685** | **0.236** | 1.51x | **0.911** |
| **`Orig Warm-Start (D=512)`** | **Post-TULCA Euclidean** | **0.674** | **0.684** | 0.210 | 1.48x | 0.907 |

### 5.2 主な発見
- **TULCA の不可欠性**: `Orig Global (D=512)` は `Pre-TULCA UMAP` では **`0.578`（`F=0.059`）** と崩壊をほぼ分離できないが、4D TULCA を挟むことで **`0.676`（`+0.098`、`F=0.236`）** へ劇的に向上する。
- **`Euclidean` 距離の圧倒的優位**: TULCA コアの一般化固有値目的関数と整合する `metric="euclidean"` は、`cosine` 比で **`T_15`（局所忠実度）を `0.85 → 0.937` へ大幅改善**し、未知 `Fisher`・線形/非線形 `ROC` も総じて上回った。
- **最高分離戦術**: `match_2x2_x_2High`（`Orig Global Euc`: **未知 OOF RBF-ROC `0.763` / Unseen Lift `1.91x` / Full `F=0.91`, `BD-Lift=2.39x`**）、`def_2High_Off`（`Orig Scratch Euc`: **`0.748` / `1.98x`**）、`def_2High_Press`（`Orig Warm Euc`: **`0.735` / `1.71x`**、Raw Pre-TULCA `0.519` 比 **`+0.216`**）。
- **Web アプリ連携**: Port-8520 スタジオ（`http://localhost:8520`）のデフォルト射影を `UMAP` に変更し、`Cosine` / `Euclidean` / `Pre-TULCA UMAP` の即時比較と全 6 図表ギャラリーを統合済み。

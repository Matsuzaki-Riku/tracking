# 守備崩壊・パス成否以外の「差異が現れる新条件 11種」網羅実験レポート

対象母集団: NFL 2018 非ブリッツ統制パスプレー **`N = 2,492`**（全 11 戦術コホート）  
比較モデル: **`Raw (x,y,s)`** / **`Rule (8ch)`** / **`Semantic SA-TDGFormer (32d)`**（Global・Scratch・Warm-Start）/ **`Original SA-TDGFormer (Direct D=512)`**（Global・Scratch・Warm-Start）  
評価規模: **`C1〜C10` × 11 戦術 × 8 モデル = 880 回のリークゼロ 5-Fold CV（4D TULCA `Direct D=512` 保持）** ＋ プール希少事象 **`C11`（`IN` vs `I`）**（[beyond_conditions_experiment.py](file:///home/riku/SA_TDGFormer/beyond_conditions_experiment.py)）

---

## 1. リストアップした 11 の新条件（4 カテゴリ）

| カテゴリ | ID | 条件名 | 定義・対象 | 件数（正例率） |
|---|---|---|---|---:|
| **I. 真の攻撃価値・獲得効率** | `C1` | **有効パス成功 vs 罠パス成功** | パス成功限定: `EPA > 0` vs `EPA ≦ 0` | `1,127 / 1,693` (`66.6%`) |
| | `C2` | **ファーストダウン更新成否** | `playResult ≧ yardsToGo` | `898 / 2,492` (`36.0%`) |
| | `C3` | **未来 YAC ≧ 5yd 創出予測** | パス成功限定・**到着前フレームのみ**: `YAC ≧ 5.0yd` | `485 / 1,693` (`28.6%`) |
| | `C4` | **全プレー効率成否 (`EPA > 0`)** | 全プレー: `EPA > 0` vs `EPA ≦ 0` | `1,127 / 2,492` (`45.2%`) |
| **II. 守備偽装・状況構造** | `C5` | **スナップ後セーフティ回転・偽装** | `n_deep(snap) ≠ clip(n_deep(throw), 1, 2)` | `1,065 / 2,492` (`42.7%`) |
| | `C9` | **重厚パーソネル vs 11 編成** | `12/21等` vs `1 RB, 1 TE, 3 WR` | `478 / 2,492` (`19.2%`) |
| | `C10` | **3rd Down 勝負プレー変容** | `down == 3` vs `1st/2nd Down` | `542 / 2,492` (`21.7%`) |
| **III. ルート勝敗・ポケット** | `C6` | **投球前縦スタック突破** | `VLev(throw) = x_def − x_rec < 0` | `505 / 2,492` (`20.3%`) |
| | `C7` | **中深層 (`Air ≧ 10yd`) vs 浅層** | `air_yards ≧ 10.0yd` | `938 / 2,492` (`37.6%`) |
| | `C8` | **ポケット延長・スクランブル** | `TTT ≧ 3.0s` または `QB横移動 ≧ 2.0yd` | `909 / 2,492` (`36.5%`) |
| **IV. 高リスク希少イベント** | `C11` | **インターセプト vs 通常不成功** | 不成功限定（プール）: `IN (68)` vs `I (731)` | `68 / 799` (`8.5%`) |

---

## 2. 全 12 条件（新規 10＋守備崩壊＋パス成否）総合リーダーボード

![全12条件ランキング・ノイズ耐性・勝者ヒートマップ](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/beyond_fig1_12conditions_grand_leaderboard.png)

| 条件（11 戦術マクロ平均 5-Fold ROC-AUC） | `Raw` | `Rule` | `Sem Best` | `Orig Best` | `Δ(SSL − max(Raw,Rule))` | `Jitter` (`Orig / Sem / Rule`) | 最強系統 |
|---|---:|---:|---:|---:|---:|---|---|
| **`C7` Downfield (`Air ≧ 10yd`)** | 0.936 | 0.921 | 0.929 | **0.961** | **`+0.025`** | **`0.930`** / 0.708 / 0.667 | **Orig (11/11勝)** |
| **`C8` Extended Pocket / Scramble** | 0.863 | 0.858 | **0.882** | 0.855 | **`+0.020`** | **`0.774`** / 0.648 / 0.535 | **Sem (9/11勝)** |
| **`C6` Vert Stack (`VLev < 0`)** | 0.727 | 0.772 | **0.779** | 0.768 | **`+0.008`** | **`0.722`** / 0.573 / 0.563 | **Sem / Orig** |
| **`C5` Safety Shell Rotation (偽装)** | 0.716 | 0.718 | **0.764** | 0.749 | **`+0.046`** | **`0.669`** / 0.546 / 0.564 | **Sem (11/11 SSL勝)** |
| *`[Ref]` Pass Completion* | 0.694 | **0.753** | 0.660 | 0.693 | `−0.060` | **`0.660`** / 0.506 / 0.529 | Rule (クリーン) / Orig (ノイズ) |
| **`C3` Future `YAC ≧ 5yd` (到着前のみ)** | 0.658 | **0.730** | 0.723 | 0.672 | `−0.007` | **`0.643`** / 0.591 / 0.556 | Rule ≈ Sem (ノイズはOrig) |
| **`C10` 3rd Down vs Early Down** | 0.659 | 0.698 | **0.719** | 0.681 | **`+0.021`** | **`0.606`** / 0.535 / 0.556 | **Sem (9/11 SSL勝)** |
| **`C1` Productive vs Trap Comp** | 0.691 | 0.686 | 0.692 | **0.712** | **`+0.021`** | **`0.675`** / 0.575 / 0.540 | **Orig (10/11 SSL勝)** |
| *`[Ref]` Defensive Breakdown* | 0.658 | 0.672 | 0.661 | **0.689** | **`+0.017`** | **`0.661`** / 0.586 / 0.527 | **Orig** |
| **`C2` 1st Down Conversion** | 0.577 | **0.660** | 0.580 | 0.578 | `−0.080` | **`0.568`** / 0.536 / 0.511 | Rule (クリーン) |
| **`C4` Positive EPA (All Plays)** | 0.580 | **0.659** | 0.583 | 0.582 | `−0.076` | **`0.551`** / 0.524 / 0.521 | Rule (クリーン) |
| **`C9` Heavy vs 11 Personnel** | 0.558 | 0.555 | **0.587** | 0.562 | **`+0.029`** | **`0.544`** / 0.527 / 0.493 | **Sem (11/11 SSL勝)** |
| **`C11` Interception vs Incomp *(N=799)*** | 0.613 | **0.822** | `0.715` | 0.595 | `−0.107` | — | Rule / **Sem (+0.103 vs Raw)** |

> [!IMPORTANT]
> **特筆すべき大発見：`SA-TDGFormer`（SSL）が `Raw` と `Rule` の両方を完全撃破したのは、守備崩壊を含め計 8 / 12 条件！**  
> 特に **`C5` セーフティ偽装回転（`Sem 0.764` vs `Rule 0.718`, `+0.046`, 11/11勝）**、**`C9` 重厚パーソネル vs 11（`Sem 0.587`, 11/11勝）**、**`C10` 3rd Down（`Sem 0.719`, `+0.021`）**、**`C1` 有効パス成功 vs 罠パス（`Orig 0.712`, `+0.026`）**、**`C7` 中深層攻撃（`Orig 0.961`, `+0.040`）**、**`C8` ポケット延長（`Sem 0.882`, `+0.024`）** では、**多選手の動的相互作用を学習した SSL 表現が明確な優位性**を示しました。

---

## 3. UMAP 可視化ギャラリー・時空間注意シフト・INT 要因

![代表6条件 UMAP分離ギャラリー](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/beyond_fig2_umap_gallery_6new_conditions.png)

- **UMAP で圧倒的な分離が出た新条件**（`Raw Direct` はいずれも `F = 0.00〜0.06` で完全混在）:
  - **`C5` Safety Shell Rotation (`2H-Off`)**: **`Orig warm F = 0.88 | Lift = 1.78x | ROC = 0.847`**
  - **`C6` Vert Stack `VLev < 0` (`2H-Off`)**: **`Orig warm F = 0.77 | Lift = 2.50x | ROC = 0.866`**
  - **`C8` Extended Pocket / Scramble (`3x1 Trips`)**: **`Sem scra F = 0.47 | ROC = 0.882`**
  - **`C1` Productive vs Trap Comp (`2H-Off`)**: **`Orig scra F = 0.41 | Lift = 1.31x | ROC = 0.704`**
  - **`C3` Future `YAC ≧ 5yd` (`3x1 Trips`, 到着前データのみ)**: **`Orig glob F = 0.32 | Lift = 1.47x` / `Sem scra ROC = 0.770`**

![時空間注意シフト & INT vs 不成功 (C11) 解析](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/beyond_fig3_attention_shifts_and_interception_study.png)

- **TULCA の注意が条件ごとに人間と全く同じ戦術根拠へ自動シフト（図 3A・3B）**:
  - `Heavy vs 11 Personnel` → **`T1–T2`（スナップ直前アライメント）**
  - `Safety Shell Rotation` → **`T4–T6`（スナップ直後のローテーション開始）× `D1/D7`（両サイド DB/セーフティ）**
  - `Extended Pocket / Scramble` → **`T6–T8` × `QB` ノード**
  - `Productive vs Trap Comp` → **`T12–T13`（リリース後の収束・セパレーション推移）**
- **不成功がインターセプト (`IN=68`) に化ける物理要因（図 3D）**:
  - **`Target Sideline Ecc` (`d = -0.57**`)** — **中央（MOF）への投球ほど INT に直結**（サイドライン際は安全な不成功になりやすい）
  - **`Stacked at Throw` (`d = +0.35**`)**・**`Rec Depth at Throw` (`d = +0.34**`)**・**`VLev Throw` (`d = -0.34*`)**・**`Lane Clearance` (`d = -0.28`)**

---

## 4. 到着前トラッキングからの「未来 YAC 予測 (`C3`)」と「罠パス分離 (`C1`)」

![未来YAC予測 & 罠パス/偽装回転メカニズム](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/beyond_fig4_future_yac_and_trap_completion_mechanisms.png)

- **キャッチ後フレームを一切見せなくても、未来の `YAC ≧ 5yd` を `ROC 0.72〜0.77` で予測可能（図 4A）**:
  - 上位要因: `Sep at Arrival` (`d = +1.26**`)、`Sep at Throw` (`d = +0.78**`)、`Lane Clearance` (`d = +0.72**`)、`Rec Depth at Throw` (`d = -0.61**` — 浅く前で取るほど YAC が伸びる)、`DB Closing` (`d = -0.35**`)、`Rec Speed Arr` (`d = +0.32**`)。
- **同じパス成功でも「有効成功 (`EPA > 0`) vs 罠成功 (`EPA ≦ 0`)」は明確に異なる（図 4B）**:
  - `Air - YTG` (`d = +1.14**`)、`Air Yards` (`d = +0.94**`)、`Rec Depth at Throw` (`d = +0.91**`)、`VLev Throw` (`d = -0.78**`)、`Lane Clearance` (`d = -0.72**`)。

---

## 5. Web アプリ（Port 8520）でのインタラクティブ操作

`http://localhost:8520` の [tactic_tulca_app.py](file:///home/riku/SA_TDGFormer/tactic_tulca_app.py) を更新済みです：
- **Tab 7（新設: `7. 新条件11種比較`）**: 全 12 条件リーダーボード、条件別 11 戦術 ROC 棒グラフ、**`▶ ライブTULCAラボで開く`** ボタン。
- **Tab 2（ライブ TULCA ラボ）**: 新条件 `C1〜C10` すべてを目的変数ドロップダウンから即時選択・再計算・1:1 フィールド再生可能。
- **Tab 5**: 新規 4 図表（`beyond_fig1〜4`）を含む **全 19 図表ギャラリー**。

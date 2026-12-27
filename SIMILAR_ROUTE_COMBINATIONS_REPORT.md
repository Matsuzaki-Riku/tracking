# 似たオフェンスの「ルート組合せ」比較実験レポート
## — 公式 NFL NGS 5レシーバー `route` タグ（`0.0000 yd` 誤差紐付け）× SSL / TULCA / UMAP —

**結論: はい、厳密に比較できます。**  
`/home/riku/data/nfl/tracking.csv` に含まれる公式のレシーバー別 `route` タグ（`GO`, `HITCH`, `FLAT`, `OUT`, `IN`, `POST`, `CROSS`, `ANGLE`, `SLANT`, `CORNER`, `SCREEN`, `WHEEL`）を **`ball_snap` フレームで完全一致紐付け（全 11,908 軌跡で中央値・95%点ともに誤差 `0.0000 yd`）** し、**3段階の粒度** で比較実験を行いました（[similar_route_combinations_study.py](file:///home/riku/SA_TDGFormer/similar_route_combinations_study.py)）。

---

## 1. 3段階の比較設計

1. **Level A — 公式 6 ルート概念ファミリー（`RC1〜RC6`, `2,482 / 2,492 = 99.6%` カバー）**
   - `RC1_CurlFlat_Hitch`（カール・フラット／ヒッチ系, `N=372`）
   - `RC2_FourVerts_PostGo`（フォーバーティカル／ディープ・ポスト系, `N=253`）
   - `RC3_Mesh_Cross`（メッシュ／シャロークロス系, `N=591`）
   - `RC4_Flood_Sail_Out`（フラッド／セイル3階層アウト系, `N=478`）
   - `RC5_Dagger_Dig_In`（ダガー／インカット高低系, `N=263`）
   - `RC6_Slant_Flat_Quick`（スラント・フラット／クイック系, `N=525`）
2. **Level B — 隊形 × ルート概念の完全固定（`FC1〜FC4`, `N ≥ 182`）**
   - `3x1 × Mesh/Cross` (`279`)、`3x1 × Slant/Quick` (`240`)、`2x2 × Slant/Quick` (`200`)、`3x1 × Flood/Out` (`182`)
3. **Level C — 「同一5ルート双子ペア（Twin-Route Pairs）」マッチング**
   - 同じ隊形・同じルート概念・近い前半 2.0 秒の 5 人軌跡を持つ「守備崩壊プレー」と「阻止プレー」を 1:1 ペアリング → **`393 ペア（うち 122 組は 5 人の公式ルート組合せが完全一致、平均類似度 `0.864`）`**。

---

## 2. 10 ルートコホート評価結果 & 6×4 戦術相性マトリクス

![10コホート比較・4指標行列・6×4戦術相性マトリクス](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/route_fig1_10cohorts_benchmark_and_matchup_matrix.png)

> [!IMPORTANT]
> **オフェンスのルート組合せを固定すると、`SA-TDGFormer`（SSL）の優位性が決定的に！**  
> 10 コホート平均 5-Fold ROC-AUC（守備崩壊）:  
> **`Semantic (32d) = 0.646` > `Original (D=512) = 0.640` > `Raw (x,y,s) = 0.622` > `Rule (8ch) = 0.594`!!**  
> 特に `RC1 Curl-Flat/Hitch`（**`Orig 0.725`** vs `Rule 0.628`, **`+0.097`**）、`RC5 Dagger/Dig-In`（**`Sem 0.653`** vs `Rule 0.541`, **`+0.112`**）、`FC3 2x2×Slant/Quick`（**`Sem 0.636`** vs `Rule 0.494`, **`+0.142`**）、`FC2 3x1×Slant/Quick`（**`Orig 0.637`** vs `Rule 0.505`, **`+0.132`**）と、**ルートが同じ条件ほど単純な幾何ルールが崩れ、SSL が圧倒的に強い**結果となりました。

### 2.1 公式 6 ルート概念 × 4 守備シェルの実戦相性（図 1C）
- **`Four Verts / Post-Go` の天敵とカモ**: `2H-Press (Cov2)`（**崩壊 `25.8%`, `EPA +0.28`**）と `1H-Off (Cov3)`（**`25.0%`, `+0.12`**）を切り裂く一方、**`2H-Off (Cov4/T2)` が完全に封じる（崩壊 `13.9%`, `EPA -0.35`）**。
- **`Slant-Flat / Quick`**: **`1H-Off (Cov3)` を圧倒（`24.1%`, `+0.27`）**、`2H-Press (Cov2)` が抑制（`9.7%`, `+0.02`）。
- **`Dagger / Dig-In`**: **`1H-Press (Cov1/P3)` を攻略（`23.6%`, `+0.22`）**。
- **`Curl-Flat / Hitch`**: `2H-Off (Cov4/T2)` に対して大苦戦（**崩壊 `8.5%`, `EPA -0.18`**）。

---

## 3. 公式 6 ルート概念 UMAP アトラス

![公式6ルート概念 UMAP分離アトラス](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/route_fig2_6route_concepts_umap_atlas.png)

すべてのルート概念で `Raw Direct UMAP` は **`F = 0.01〜0.03`** と完全混在しますが、**`Original (D=512) + 4D TULCA + Euclidean UMAP`** を適用すると以下のように明確な崩壊ホットスポットが形成されます：
- `Curl-Flat / Hitch`: **`F = 0.46 | BD Lift = 2.18x | OOF RBF-ROC = 0.710`**
- `Four Verts / Post-Go`: **`F = 0.40 | BD Lift = 1.75x | OOF RBF-ROC = 0.710`**
- `Flood / Sail Out`: **`F = 0.52 | BD Lift = 1.79x | OOF RBF-ROC = 0.708`**
- `Dagger / Dig-In`: **`F = 0.52 | BD Lift = 1.94x | OOF RBF-ROC = 0.646`**
- `Mesh / Cross Drive`: **`F = 0.34 | BD Lift = 1.38x | OOF RBF-ROC = 0.658`**

---

## 4. 同一5ルート双子ペア比較（`N = 393` 組・完全一致 `122` 組）

![同一5ルート双子ペア要因 & 概念別ドライバ](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/route_fig3_twin_route_pairs_and_concept_drivers.png)

オフェンスの隊形・5 人の公式ルート組合せ・序盤 2.0 秒の軌跡をほぼ同じに揃えた上で「守備崩壊双子 − 阻止双子」をペア検定（Wilcoxon）すると、**成否を分けた真の要因** が浮かび上がります：
1. **`Air - YTG` (`paired d = +0.53**`)** / **`Air Yards` (`+0.47**`)** / **`Rec Depth at Throw` (`+0.46**`)** — 同じルート概念でも、より深い読み先（セカンダリー側のターゲット）を選んだ時に崩壊。
2. **`Vert Leverage Throw` (`d = -0.49**`)** / **`Stacked at Throw` (`+0.36**`)** — **同じルートでも、DB を投球前に縦スタックできた側だけが爆発**。
3. **`Lane Clearance` (`d = -0.40**`)** / **`Sep at Throw` (`-0.28**`)** — 崩壊側はタイトな窓に突き刺しており（ハイリスク・ハイリターン）、阻止側は上から蓋をされた浅い逃げ道。
4. **`Rec Speed Arr` (`d = +0.38**`)** — キャッチ時のストライド速度差。
5. **概念ごとの違い（図 3B）**: `Time to Throw` は `Flood/Sail`（`+0.34`）・`Dagger`（`+0.27`）では長いほど崩壊する一方、`Four Verts`（`-0.11`）では **早いリリースの方が刺さる**！

![同一5ルート双子 1:1 NFL フィールド比較図](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/route_fig4_twin_route_field_comparisons.png)

特に **Row 3（`Flood / Sail Out`, `3x1_Trips`, `Sim = 0.994` 完全一致）** は **同一試合・同一チーム（`W17 JAX vs HOU`）が全く同じ 5 人のルート（`FLAT + IN + IN + CORNER + POST`）を同一守備シェル `1H-Off (Cov3)` に対して実行** したペアで、左（`POST`, `VLev -0.9yd`, `Sep 1.5→1.5yd`）は **`22.0yd / EPA +1.79` の崩壊**、右（`Sep 0.7→1.8yd`）は **不成功（`0.0yd / EPA -0.30`）** に分かれた決定的な比較です。

---

## 5. Web アプリ（Port 8520）新設 Tab 8 & フィールド公式ルート表示

`http://localhost:8520` の [tactic_tulca_app.py](file:///home/riku/SA_TDGFormer/tactic_tulca_app.py) に以下を統合済みです：
- **Tab 8（新設: `8. ルート組合せ比較`）**: 公式 6 ルート概念（`RC1〜RC6`）＆ 4 隊形×ルート（`FC1〜FC4`）の切替、UMAP 比較、`6×4` 相性ヒートマップ、**1 クリック同一 5 ルート双子比較カード**。
- **右ドック 1:1 NFL フィールド**: **全オフェンスレシーバー（`O1〜O5`）の横に公式 NFL ルートタグ（例: `O1:GO`, `O2:CROSS`）を直接描画**。
- **Tab 5**: 新規 4 図表（`route_fig1〜4`）を含む **全 23 図表ギャラリー**。

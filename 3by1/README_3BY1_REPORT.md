# `3x1_Trips` Standalone Analysis Package (`3by1/`)

他フォーメーション（`2x2_Balanced`, `Condensed_Bunch`）を一切混ぜず、**`3x1_Trips` のみ（`N = 1,143` プレー）**で正規化定数・トラッキング CSV・SSL 学習・TULCA/UMAP・C1〜C4 クラスタ分析・厳密時空間寄与マップ（誤差 `< 4e-14`）まで完結させた自己完結型解析フォルダです。

---

## 1. ディレクトリ構成と主要ファイル

```text
/home/riku/SA_TDGFormer/3by1/
├── 01_build_3x1_dataset.py               # 3x1_Trips抽出・Trips-Left鏡像正準化・NPZ/CSV出力 (--from-3x1-only対応)
├── 02_train_and_analyze_3x1.py           # 3x1専用SSL学習・Mirror Ablation・5タスクCV・UMAP/C1-C4・13x16寄与解析
├── 03_plot_3x1_figures.py                # 論文品質4図 (fig1..fig4) 出力
├── run_all_3by1.sh                       # ワンコマンド実行スクリプト (01 -> 02 -> 03)
├── requirements.txt                      # 必要Pythonパッケージ一覧
├── README_3BY1_REPORT.md                 # 本レポート
├── lib/                                  # 親フォルダ非依存の学習・グラフ・TULCAライブラリ一式
│   ├── __init__.py
│   ├── sample.py                         # MLPHead / symmetric_info_nce / motion target
│   ├── models.py                         # Original SA-TDGFormer (Gnet/Tnet/SSL) & 隣接行列
│   ├── augmentations.py                  # Skeleton weak/strong 拡張・チューブマスク
│   ├── tactical_graph.py                 # 8ch戦術ノード特徴量 & 4ch動的距離エッジ生成
│   ├── semantic_satdgformer.py           # DynamicDistanceGCNLayer / EdgeBiasedTnet / 拡張
│   ├── trips_ssl_trainers.py             # ConfigurableSemanticSSL & 両モデルの学習/抽出/graph builder
│   └── tulca_utils.py                    # Mode-0標準化・重み付きTULCA学習・2D正規化
├── data/
│   ├── dataset_manifest.json             # N=1,143統計サマリ・3x1専用正規化定数
│   ├── trips3x1_plays_metadata.csv       # 1,143行 × 98列 (戦術・Disguise・正準ルート・物理指標・勝敗)
│   ├── trips3x1_tracking_keyframes.csv   # 48,006行 × 19列 (Snap/Throw/Arrival × 14ノード)
│   ├── trips3x1_tracking_16phases.csv    # 256,032行 × 11列 (16位相[4frame平均] × 14ノード)
│   ├── trips3x1_T64_original_orient.npz  # 元左右向き (Left 497 / Right 646)
│   ├── trips3x1_T64_trips_left_canonical.npz # Trips-Left(+y) 正準化済み
│   ├── trips3x1_T64_trips_left_shift3yd.npz  # +3yd平行移動ロバスト検証用
│   └── trips3x1_T64_trips_left_shift_jitter.npz # +3yd移動 + 0.5ydガウスジッター検証用
├── checkpoints/
│   ├── sem_satdgformer_3x1_orig_orient.pt
│   ├── sem_satdgformer_3x1_trips_left.pt
│   ├── orig_satdgformer_3x1_orig_orient.pt
│   └── orig_satdgformer_3x1_trips_left.pt
├── results/
│   ├── trips3x1_cv_benchmarks.csv        # 64行: 5タスク × 8表現 × Clean/Shift/Jitter
│   ├── trips3x1_clusters_c1_c4_summary.csv # C1〜C4プロファイル (Sem32d & OrigD512)
│   ├── trips3x1_route_x_shell_and_disguise.csv # 6ルート×4シェル / 6ルート×4Disguise / TargetSide集計
│   ├── trips3x1_trips_role_time_attribution.csv # 13正準役割×16位相 厳密寄与テーブル
│   ├── trips3x1_play_embeddings_and_clusters.csv # 全1,143プレーのUMAP座標・C1-C4・OOFスコア・決定的瞬間
│   ├── trips3x1_play_st_attribution.npz  # 全1,143プレーの (13×16) 厳密寄与テンソル
│   └── trips3x1_master_report.json       # 全実験メトリクス統合JSON
└── figures/
    ├── fig1_trips_mirror_ablation_and_cv.png
    ├── fig2_trips3x1_umap_clusters_and_strong_weak.png
    ├── fig3_trips3x1_route_disguise_and_role_time_attr.png
    └── fig4_trips3x1_field_archetypes_trips_left.png
```

---

## 2. コア設計: Trips-Side 鏡像正準化 (`Trips -> +y Left`)

`3x1_Trips` 内部には `Trips Left (+y) = 497` プレーと `Trips Right (-y) = 646` プレーが混在します（タイ 0 件）。Trips Right の 646 プレーに対して全 64 フレーム・14 ノードで `y -> -y` 反転を行い、同時にオフェンススロット `2..6` とディフェンススロット `7..13` を逆順化することで、**100.00% のプレーが同一の Trips 戦術役割に整列**しました。

| ノード | 正準役割 (`Trips-Left`) | スナップ平均 `x` (yd) | スナップ平均 `y` (yd) | 検証 |
|---:|---|---:|---:|---|
| 0 | `Ball` | — | — | — |
| 1 | `QB` | — | — | — |
| 2 | `Solo_X` (弱側単独 WR) | `-0.35` | `-12.23` | **100.00% `y < 0`** |
| 3 | `RB_Back` (バックフィールド) | `-4.44` | `-2.03` | — |
| 4 | `Trips_3_In` (Trips 内側スロット/TE) | `-0.90` | `+6.47` | **100.00% `y > 0`** |
| 5 | `Trips_2_Mid` (Trips 中央スロット) | `-0.97` | `+11.22` | **100.00% `y > 0`** |
| 6 | `Trips_1_Out` (Trips 外側 WR) | `-0.94` | `+18.56` | **100.00% `y > 0`** |

- **`3x1_Trips` 単独正規化定数**: `xy_rms = 10.881499`（全体 2,492 プレー時は `10.657861`）、`s_mean = 3.584551`、`s_std = 3.003964`。
- **SSL 学習損失も改善**:
  - `Sem32d`: `OrigOrient best_loss = 0.5758` → **`TripsCanon best_loss = 0.5616`**
  - `OrigD512`: `OrigOrient best_loss = 1.3451` → **`TripsCanon best_loss = 1.2948`**

---

## 3. 主要な定量結果

### 3.1 左右鏡像バイアス除去 Ablation
| 表現 | Raw Direct UMAP 2D の `Trips Left/Right` 判別 AUC | Fisher 比 |
|---|---:|---:|
| `Raw (Original Orient)` | **`0.9964`** | **`80.8547`** |
| `Raw (Trips-Left Canon)` | **`0.5167`** | **`0.0048`** |
| `Sem 32d (Original Orient)` | **`0.9976`** | — |
| `Sem 32d (Trips-Left Canon)` | **`0.5127`** | **`0.0021`** |

→ Trips-Side 鏡像正準化により、左右反転アーティファクトが Fisher 比ベースで **約 16,800 倍低下**し、純粋に戦術役割構造へ整列。

### 3.2 リークなし 5-Fold CV（5 タスク、Clean / Trips-Left Canon）
| 表現 | T1 Breakdown (`1,143`) | T2 Prod vs Trap (`794`) | T3 Disguise (`1,143`) | T4 Trips vs Solo-X (`858`) | T5 2H vs 1H (`1,143`) |
|---|---:|---:|---:|---:|---:|
| `Raw (3ch)` | `0.666` | `0.690` | **`0.664`** | `0.854` | `0.910` |
| `Rule (8ch)` | `0.667` | `0.644` | `0.616` | **`0.979`** | **`0.918`** |
| **`Sem 32d (3x1-Only)`** | **`0.685`** (`0.693` Shift+Jitter) | **`0.705`** | `0.642` | `0.963` | `0.902` |
| `Orig D=512 (3x1-Only)` | `0.511` (`0.532` Shift+Jitter) | `0.663` | `0.597` | `0.869` | `0.851` |

- `3x1_Trips` 単独（`N = 1,143`）では、高容量 `Direct D=512` が TULCA 段で過適合・低下する一方、**`Semantic SA-TDGFormer (32d)` が Breakdown（T1）・Trap Completion 弁別（T2）・耐ノイズ性のすべてで最高性能**を示しました。
- また `Trips-Left Canon` 化によって `Sem 32d` の `T2` は `0.648 → 0.705`（`+0.057`）、`T3` は `0.568 → 0.642`（`+0.074`）、`T4` は `0.790 → 0.963`（`+0.173`）へ大幅向上しています。

### 3.3 Post-TULCA UMAP `C1〜C4`（`Sem 32d Trips-Canon`, BD Fisher = `0.125`, Side AUC = `0.541`）
| Cluster | `N` | BD% | Comp% | Prod Comp% | **Trap Comp%** | **Mean EPA** | Air Yards | Trips Strong% | Solo-X% | Backfield% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C1`** | 347 | `6.63%` | **`80.98%`** | `44.09%` | **`36.89%`** | **`-0.095`** | `4.47 yd` | `43.5%` | `22.8%` | `33.7%` |
| `C2` | 307 | `18.24%` | `73.29%` | `45.93%` | `27.36%` | `+0.044` | `9.60 yd` | `47.9%` | `20.9%` | `31.3%` |
| `C3` | 272 | `21.69%` | `68.75%` | `49.63%` | `19.12%` | `+0.186` | `8.02 yd` | `52.6%` | `29.0%` | `18.4%` |
| **`C4`** | 217 | **`29.03%`** | `46.54%` | `38.25%` | **`8.29%`** | **`+0.244`** | **`22.02 yd`** | `58.1%` | `31.8%` | `10.1%` |

### 3.4 `3x1_Trips` 特有の非対称性: `Trips Strong` vs `Backside Solo-X` vs `Backfield`
| Target Side | `N` | BD% | Comp% | Trap Comp% | Mean EPA |
|---|---:|---:|---:|---:|---:|
| `Trips_Strong` (3-WR 側) | 567 | **`22.05%`** | `66.84%` | `20.28%` | `+0.139` |
| **`Backside_SoloX`** (孤立 X 側) | 291 | `19.93%` | `68.73%` | **`15.46%`** | **`+0.251`** |
| `Backfield` (RB チェックダウン) | 285 | `6.32%` | **`75.44%`** | **`42.81%`** | **`-0.238`** |

- **`RC2 FourVerts/PostGo` では `Solo-X` が `EPA = +0.728`（vs Trips `+0.091`）、`RC5 Dagger/Dig` では `Solo-X +0.483`（vs Trips `+0.016`）、`2H Off (Cov4)` では `Solo-X +0.350`（vs Trips `+0.021`）** と圧倒的に効率が高い一方、**`RC3 Mesh/Cross` のみ `Trips Strong` が `EPA = +0.496`（vs Solo-X `-0.014`）** で優位です。

### 3.5 厳密多重線形 `13×16` 時空間寄与マップ（誤差 `< 4e-14`）
- `Sem32d_TripsCanon (13×16)`: **ROC-AUC = `0.6810`**, PR-AUC = `0.2875`, **最大保存則誤差 = `2.78e-15`**
- `OrigD512_TripsCanon (13×16)`: ROC-AUC = `0.5153`, PR-AUC = `0.1958`, 最大保存則誤差 = `3.91e-14`
- `Sem32d` 上位寄与プレイヤー（絶対値シェア）: **`RB_Back (18.86%)`**, **`QB (13.73%)`**, **`Def4_Mid2 (12.99%)`**, **`Def1_SoloCB (7.75%)`**, **`Trips_3_In (7.47%)`**, **`Def3_Mid1 (7.04%)`**。

---

## 4. スタンドアロン実行・再学習方法

この `3by1/` フォルダを**別ディレクトリや別マシンへそのままコピー**しても、親フォルダ `SA_TDGFormer/` なしで学習・解析・作図まで完結します。

```bash
cd 3by1/

# (初回のみ・別環境へ移した場合)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 既存チェックポイント再利用で一括実行
./run_all_3by1.sh

# ゼロから 3x1_Trips 専用 SSL 4 モデルを再学習して全解析を再実行
./run_all_3by1.sh --retrain

# 個別実行
python 01_build_3x1_dataset.py --from-3x1-only   # 親フォルダなしで派生NPZ/CSV再構築
python 02_train_and_analyze_3x1.py --smoke-train # 4ckpt strict読込 + 両SSL 1エポック検証
python 02_train_and_analyze_3x1.py --retrain     # フル学習 + 全5タスクCV + UMAP + 13x16寄与
python 03_plot_3x1_figures.py                    # 論文品質4図生成
```

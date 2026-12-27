# 公式ルート概念内 `C1〜C4` サブクラスタ詳細 & 守備側カバレッジ偽装 掛け合わせ解析レポート

完全版（画像埋込済み）はアーティファクト [route_concept_clusters_and_coverage_disguise_report.md](file:///home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/route_concept_clusters_and_coverage_disguise_report.md) を参照してください。

## 出力ファイル一覧
- スクリプト: `route_concept_clusters_and_disguise_study.py`
- レポートJSON: `outputs/per_tactic_studio/route_disguise_cluster_study/route_clusters_and_disguise_report.json`
- データCSV: `outputs/per_tactic_studio/route_disguise_cluster_study/noblitz2482_route_cluster_disguise.csv`
- 図表:
  - `outputs/per_tactic_studio/route_disguise_cluster_study/rdisg_fig1_6concepts_c1_to_c4_atlas_and_target_selection.png`
  - `outputs/per_tactic_studio/route_disguise_cluster_study/rdisg_fig2_physical_and_within_cluster_drivers_by_concept.png`
  - `outputs/per_tactic_studio/route_disguise_cluster_study/rdisg_fig3_route_x_coverage_disguise_interaction.png`
  - `outputs/per_tactic_studio/route_disguise_cluster_study/rdisg_fig4_disguise_vs_route_field_archetypes.png`

## 主要結論サマリ
- **全24サブクラスタ (`RC1〜RC6 × C1〜C4`)**: ルート概念を固定したままでも、`C1` は罠パス逃げ（平均罠パス率 `35.7%`, 崩壊率 `7.1%`）、`C4` は主概念/深層クリアアウト突破（平均罠パス率 `5.1%`, 崩壊率 `39.7%`）に一貫して分離。
- **守備側カバレッジ偽装 (`N = 2,482`)**: `Static_1H = 1,192`, `Static_2H = 529`, `Disguise_2H_to_1H = 438`, `Disguise_1H_to_2H = 323`（偽装率 `30.7%`）。
- **Task D2（偽装の回転方向検出）**:
  - `2H→1H Robber vs Static 2H`: **`Orig D=512 = 0.811` (`+3yd+Jitter 0.794`)** vs `Rule 0.778 (0.634)`
  - `1H→2H Invert vs Static 1H`: **`Orig D=512 = 0.794` (`+3yd+Jitter 0.762`)** vs `Rule 0.771 (0.533)`
- **Task D3（偽装下での崩壊分離, `RC1〜RC6` 平均）**: `Sem Global` が正直シェル `0.666` / 偽装プレー `0.663` と無劣化を維持（`Rule` は `0.639 → 0.611`）。
- **Webアプリ**: `http://localhost:8520` の Tab 8 に統合済み（Tab 5 全27図）。

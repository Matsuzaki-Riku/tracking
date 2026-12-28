# 研究手法・学習方法 完全解説マニュアル（ワークスペース控え）

完全版（Mermaid構成図・全数式・全ハイパーパラメータ表付き）はアーティファクト [tier_s_detailed_methodology_and_training.md](file:///home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/tier_s_detailed_methodology_and_training.md) を参照してください。

## 収録セクション構成
1. 全体パイプライン俯瞰（Mermaid 構成図）
2. データ統制（No-Blitz `N=2,492`）・方向統一・14ノード割当・進行度リサンプリング（`T=64`）・公式 NFL `route` タグ整列（`0.0000 yd`誤差）・4分類カバレッジ偽装定義（`Static_1H=1,197 / Static_2H=531 / 2H→1H=440 / 1H→2H=324`）
3. 平行移動不変な8チャネル戦術関係指標と4チャネル動的距離エッジの数式
4. `Original SA-TDGFormer (Direct D=512)` vs `Semantic SA-TDGFormer (32d)` の完全アーキテクチャ対比
5. 3項統合 SSL 損失（InfoNCE + 非対称 EMA 蒸留 + MMP / 0.8s先Δ予測）・データ拡張・Tube/Block マスク（`0.80 / 0.75`）・4学習パラダイム（`Global`, `Scratch`, `Warm-Start`, `Route Warm-Start`）の全ハイパーパラメータ表
6. トレース比例正則化付き `4D TULCA`（`γ_b = 0.30 * size / max(V, T_s, D)`）と空間・時間モード重み抽出
7. `Post-TULCA Euclidean UMAP`・`C1〜C4` Ward クラスタリング・双子ルートペア設計（`N=393`, 完全一致 `122`）
8. リークゼロ 5-Fold Stratified CV・摂動耐性試験（`Shift ±3yd` / `Shift+Jitter`）・6主要評価指標

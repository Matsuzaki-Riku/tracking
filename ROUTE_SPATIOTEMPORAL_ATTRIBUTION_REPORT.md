# 公式ルート概念別「時空間寄与マップ」解析レポート（ワークスペース控え）

完全版（図4枚埋込済み）はアーティファクト [route_spatiotemporal_attribution_report.md](file:///home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/route_spatiotemporal_attribution_report.md) を参照してください。

## 主要数値サマリ
- 加法保存誤差: `Orig = 1.82e-14`, `Sem = 1.02e-14`
- グローバル13選手（ボール除外）5-Fold ROC: `Sem 32d = 0.713` / `Orig D=512 = 0.687`
- `RC5_Dagger_Dig_In`: 投球前限定 `Sem Pre-T11` が **`0.717`**（14ノード全期間 `0.652` を上回る）
- 出力ファイル:
  - `route_spatiotemporal_attribution_study.py`
  - `outputs/per_tactic_studio/spatiotemporal_attribution_study/route_spatiotemporal_attribution_report.json`
  - `outputs/per_tactic_studio/spatiotemporal_attribution_study/play_st_attribution_2492.npz`
  - `outputs/per_tactic_studio/spatiotemporal_attribution_study/st_attr_fig1..4.png`
- Webアプリ: `http://localhost:8520`（Tab 8 `役割(10)×時間(T1-16)` ヒートマップ + 右ドック `選手13×時間T1〜T16` クリック連動発光ハイライト、Tab 5 全31図表）

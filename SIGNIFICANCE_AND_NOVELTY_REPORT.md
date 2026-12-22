# 時空間自己教師あり表現学習（SA-TDGFormer）と4階テンソル比較分析（TULCA）によるスポーツ戦術要因抽出：研究意義・新規性および数理定式化レポート

---

## 1. 本研究の学術的・実用的意義（Why This Method Matters）

### 1.1 従来のスポーツトラッキングデータ解析が抱える「3つの構造的ジレンマ」
アメリカンフットボールをはじめとする集団球技の選手トラッキングデータ（位置座標 $(x, y)$ と移動速さ $s$ の多個体時系列）から、「なぜ守備が崩壊したのか」「チームごとにどのような戦術哲学の違いがあるのか」を解明しようとするとき、既存アプローチには以下の3つの限界が存在していた。

1. **幾何学的ノイズ・立ち位置ズレへの脆弱性（線形テンソル解析の限界）**
   生の座標系列 $[x, y, s]$ を主成分分析（PCA）や高階テンソル比較分析（TULCA）に直接入力すると、フィールド上のわずかな初期配置のズレ（数ヤードの平行移動）や個人ごとの細かな揺らぎがそのまま分散として計上される。結果として、主成分軸が「QBからの絶対距離」や「ボールの飛距離」といった単純な幾何量に支配され、マークの密着度やパスコースの遮蔽といった関係的・戦術的構造を抽出できない（位置ノイズ付加時に識別精度が `0.70 → 0.57` 台へ崩壊）。
2. **事後結果（YAC・飛距離）へのショートカット依存（原因と結果の混同）**
   プレー終了までの軌跡やボールの最終到達位置に依存した解析を行うと、「捕球後にどれだけ走ったか（YAC）」や「何ヤード先にボールが飛んだか」という**事後的な結果**ばかりが抽出され、「投球前・捕球前にどのポジションでどのようにカバーの綻びが生じたか」という**戦術的原因**に到達できない。
3. **ブラックボックス化と時空間構造の喪失（深層学習の限界）**
   グラフニューラルネットワーク（GCN）や Transformer でプレー特徴を学習しても、プレー全体を Global Average Pooling 等で1本のベクトルに集約してしまうと、「**いつ（Time）・どの役割の選手で（Position）・どの戦術的意味が（Semantic Feature）**変化したか」という多重線形構造が失われ、コーチやアナリストが視覚的に要因を解釈する Visual Analytics（視覚分析）が困難になる。

### 1.2 本研究がもたらすブレークスルーと意義
本研究は、**「平行移動不変な戦術関係グラフ」→「距離エッジ認識型2ストリーム自己教師あり学習（Semantic SA-TDGFormer）」→「時空間格子を保持した4階セマンティクステンソル構築」→「トレース比例正則化付き4階テンソル TULCA」** を一気通貫で統合することで、深層表現学習の**非線形な文脈抽出能力・ノイズ頑健性**と、テンソル比較分解の**明示的な多モード解釈性・高速な対話的視覚分析**を両立させた点に最大の意義がある。

> [!IMPORTANT]
> **実用・応用上の価値**：本フレームワークは学習時に勝敗・EPA・チーム名などの教師ラベルを一切必要としない。そのため、**1度だけラベルなしで学習した単一の4階セマンティクステンソルを再学習ゼロで使い回し**、後段の TULCA に与える比較ラベルを切り替えるだけで「守備崩壊の要因特定」「投球前2.7秒の早期予兆検知」「非ブリッツ下でのマンカバー対ソフトゾーンスキームの6.46倍分離」「32チームの戦術プロファイリング」など多様な戦術分析課題に即応できる汎用戦術基盤となる。

---

## 2. 提案手法の4つの核心的新規性（Core Novelties）

```mermaid
flowchart LR
    A["生トラッキングデータ (x, y, s)"] --> B["1. 平行移動不変な戦術関係グラフ (物理8指標 + 動的距離エッジ4ch)"]
    B --> C["2. Semantic SA-TDGFormer SSL (75%マスク + 0.8秒先変化予測)"]
    C --> D["3. 4階セマンティクステンソル (Play x Pos x Time x Emb)"]
    D --> E["4. 正則化4階TULCA 比較分解 (判別 / 対照モード + CP 2D射影)"]
    E --> F["Visual Analytics (位置・時間・戦術相関の統合解釈)"]
```

### 新規性①：絶対座標を排した「動的距離エッジ付き戦術関係グラフ」と2ストリーム時空間統合
絶対座標 $(x, y)$ をモデル入力から完全に排除し、選手間の相対幾何から導出した戦術指標と時間変動する4チャネルの動的距離エッジを構築した。さらに、局所的なマーク・密集構造を捉える **動的距離エッジ ST-GCN + マルチスケール時間畳み込み（`DistanceEdgeGnet`）** と、距離エッジを空間 Self-Attention のバイアスに直接注入してフィールド全体の連携を捉える **Trajectory Transformer（`EdgeBiasedTnet`）** を並列統合することで、単一ストリームを上回る潜在空間分離度を達成した（[semantic_satdgformer.py](file:///home/riku/SA_TDGFormer/semantic_satdgformer.py)）。

### 新規性②：「時空間を潰さない4階セマンティクステンソル設計」と平坦化手法に対する優位の実証
従来の自己教師あり動作認識モデル（[models.py](file:///home/riku/SA_TDGFormer/models.py)）が空間・時間軸を平均プーリングして1次元ベクトルを出力するのに対し、本研究では各 `(位置 v, 時間フェーズ t)` ごとに32次元ボトルネック表現を正規化出力し、**4階テンソル $\mathcal{X}_{\text{sem}} \in \mathbb{R}^{N \times 14 \times 16 \times 32}$** として TULCA に接続する新構造を提案した。同一AI特徴を1ベクトルに平坦化した PCA（未知2D分離度 `0.1024`）や正則化 LDA（同 `0.0317`）と比較して、4階テンソル TULCA（同 `0.1472`）は **+43.8% 〜 4.64倍** の汎化分離度を達成し、多重線形構造保持の有効性を数理・実験の両面で実証した（[noblitz_comprehensive_experiments.py](file:///home/riku/SA_TDGFormer/noblitz_comprehensive_experiments.py)）。

### 新規性③：【理論・実証上の新発見】マスク付きSSLによる「精度と解釈性の乖離（Accuracy–Interpretability Decoupling）」の解明
時空間マスクを外した簡易教師なし学習（Denoising Autoencoder）と提案手法（75% Tube/Block マスク＋0.8秒先変化 $\Delta$ 予測）を厳密比較した結果、**識別精度（ROC-AUC `0.710`）自体は簡易SSLでも同等に維持されるにもかかわらず、マスクを外すと抽出軸がボールとの幾何距離コピー（$r = +0.781$）へ退化し、空間プレッシャー（$r = +0.048$）やクッション距離（$r = +0.033$）の戦術的意味が消失する**という新現象を発見した。すなわち、**「マスク＋未来変化予測の本質的役割は単なる精度向上ではなく、局所の幾何距離ショートカットを封じて関係的・戦術的解釈性を純化することにある」** という新たな知見を確立した。

### 新規性④：スケール適応型正則化4階 TULCA とアメフト戦術における新規ドメイン知見の発見
高階テンソル TULCA のクラス内共分散行列のトレーススケールに比例する正則化則を導入して高周波過適合を解決した（[tulca_analysis.py](file:///home/riku/SA_TDGFormer/tulca_analysis.py)）。さらに厳密な条件統制実験により、①**ボールを完全除外（選手13名のみ）または投球前の平均2.7秒間のみに削っても生座標の2.05〜5.74倍の分離度でカバー破綻予兆を純粋抽出できること**、②**非ブリッツ（7人カバー）下では大外1対1よりも中央インサイド空間が守備崩壊の主戦場であること**、③**NFL各チームは結果（崩壊率・EPA）では有意差がない（$p > 0.13$）にもかかわらず戦術プロセスでは極端な有意差（$p < 10^{-35}$）を持つ「戦術的均衡（Equifinality）」にあること**を初めて定量的に明らかにした。

---

## 3. 前処理・戦術関係グラフ・動的距離エッジの数理定式化

本節以降では、パイプライン内で使用しているすべての変数・指標・損失・評価式の厳密な計算式を記述する。

### 3.1 座標標準化・進行度リサンプリング・等方正規化（[preprocess.py](file:///home/riku/SA_TDGFormer/preprocess.py)）
各プレー $i \in \{1, \dots, N\}$ について、スナップ発生フレーム $f_{\text{snap}}$ から終了基準フレーム $f_{\text{end}}$（パス到達 `pass_arrived` または投球瞬間 `pass_forward`）までの実フレーム長を $L_i = f_{\text{end}} - f_{\text{snap}} + 1$（サンプリング周波数 $10\text{ Hz}$）とする。

1. **攻撃方向の統一**：左向き攻撃（`playDirection == "left"`）のプレーは、フィールド中心 $(60.0, 26.65)$ 周りに $180^\circ$ 回転し、全プレーを左から右（$+x$ 方向）への攻撃に統一する（このとき $+y$ 方向がオフェンスから見て左サイド、$-y$ 方向が右サイドとなる）：
   $$x' = 120.0 - x, \qquad y' = 53.3 - y$$
2. **スナップ原点基準化と14ノード標準割当**：スナップ時点（$f_{\text{snap}}$）のボール位置 $(x_{i,\text{ball}}(0), y_{i,\text{ball}}(0))$ を原点 $(0, 0)$ に平行移動する。エンティティ集合 $V = 14$ は、`0`: Ball、`1`: QB、`2..6`: 攻撃スキル選手5名（スナップ時の $y$ 昇順）、`7..13`: 守備バックセブン選手7名（スナップ時の $y$ 昇順）に決定論的に割り当てる。
3. **プレー進行度への線形リサンプリング**：異なる時間長 $L_i$ を持つ各プレーを相対進行度 $\xi \in [0, 1]$ 上で等間隔の固定フレーム数 $T = 64$ に線形補間し、戦術フェーズを整合させる：
   $$\mathbf{p}_{i,v}(t) = \operatorname{Interp}\!\left(\xi_t;\; \left\{\left(\frac{\tau}{L_i - 1},\; \tilde{\mathbf{p}}_{i,v}(\tau)\right)\right\}_{\tau=0}^{L_i-1}\right), \qquad \xi_t = \frac{t}{T - 1} \quad (t = 0, \dots, T-1)$$
4. **等方空間スケーリングと速度標準化**：2次元空間拡張や角度計算の幾何学的整合性を保つため、$(x, y)$ には共通の等方二乗平均平方根（RMS）スケール $\sigma_{xy}$ を適用し、速さ $s$ には Z-score 標準化を適用する：
   $$\sigma_{xy} = \sqrt{\frac{1}{2 N T V} \sum_{i=1}^{N} \sum_{t=0}^{T-1} \sum_{v=0}^{V-1} \left(x_{i,v}(t)^2 + y_{i,v}(t)^2\right)}$$
   $$x_{\text{norm}} = \frac{x}{\sigma_{xy}}, \qquad y_{\text{norm}} = \frac{y}{\sigma_{xy}}, \qquad s_{\text{norm}} = \frac{s - \mu_s}{\sigma_s}$$

---

### 3.2 平行移動不変な8チャネル戦術関係指標の計算式（[tactical_graph.py](file:///home/riku/SA_TDGFormer/tactical_graph.py)）
時刻 $t \in \{0, \dots, 63\}$ におけるノード $v$ の物理ヤード座標を $\mathbf{p}_v(t) = (x_v(t), y_v(t))^\top \in \mathbb{R}^2$、10 Hz 軌道差分から求めた速度ベクトルを $\mathbf{v}_v(t) = 10 \cdot (\mathbf{p}_v(t) - \mathbf{p}_v(t-1))$、任意の2ノード $(v, u)$ 間のユークリッド距離を $d_{vu}(t) = \|\mathbf{p}_v(t) - \mathbf{p}_u(t)\|_2$ とする。

攻撃選手集合を $\mathcal{V}_{\text{off}} = \{1, \dots, 6\}$（うちレシーバー群 $\mathcal{V}_{\text{rec}} = \{2, \dots, 6\}$、QB $= 1$）、守備選手集合を $\mathcal{V}_{\text{def}} = \{7, \dots, 13\}$、ボールを $v = 0$ とし、ノード $v$ から見た敵対ノード集合を $\text{Opp}(v)$、自身を除く同陣営ノード集合を $\text{Same}(v)$ と定義する。各ノード・各フレームにおける8つの戦術関係特徴 $\mathbf{x}_{\text{rel}}(t, v) \in \mathbb{R}^8$ は次式で算出される。

1. **空間プレッシャー値（`spatial_pressure`, ch 0）**：周囲の敵選手全員から受けるガウス近接圧力の総和（減衰スケール $\sigma_p = 4.5\text{ yd}$）：
   $$x_{\text{rel}}^{(0)}(t, v) = \sum_{u \in \text{Opp}(v)} \exp\!\left(-\frac{d_{vu}(t)^2}{2 \cdot 4.5^2}\right)$$
2. **最近傍敵クッション距離（`nearest_opp_cushion`, ch 1）**：最も近い敵選手までのセパレーション距離（$15\text{ yd}$ スケール正規化）：
   $$d_{v,\min}^{\text{opp}}(t) = \min_{u \in \text{Opp}(v)} d_{vu}(t), \qquad x_{\text{rel}}^{(1)}(t, v) = \frac{d_{v,\min}^{\text{opp}}(t)}{15.0}$$
3. **敵接近速度（`opp_closing_speed`, ch 2）**：最近傍の敵とのクッション距離が単位時間あたりに縮まる速度（正値ほど急接近、$10\text{ yd/s}$ 正規化）：
   $$x_{\text{rel}}^{(2)}(t, v) = \frac{10.0 \cdot \left(d_{v,\min}^{\text{opp}}(t-1) - d_{v,\min}^{\text{opp}}(t)\right)}{10.0} = d_{v,\min}^{\text{opp}}(t-1) - d_{v,\min}^{\text{opp}}(t)$$
4. **パスコース遮蔽度（`pass_lane_occlusion`, ch 3）**：QB（$v=1$）から各レシーバー $r \in \mathcal{V}_{\text{rec}}$ へのパスライン線分 $\mathbf{s}_r(t) = \mathbf{p}_r(t) - \mathbf{p}_1(t)$ に対する各守備選手 $u \in \mathcal{V}_{\text{def}}$ の射影比 $\hat{\beta}_{r,u}(t)$ と最短垂線距離 $d_{\perp}(r, u, t)$ を用いたガウス遮蔽スコア（幅 $\sigma_{\text{occ}} = 2.5\text{ yd}$）：
   $$\beta_{r,u}(t) = \frac{(\mathbf{p}_u(t) - \mathbf{p}_1(t))^\top \mathbf{s}_r(t)}{\max\!\left(\|\mathbf{s}_r(t)\|_2^2,\; 1.0\right)}, \qquad \hat{\beta}_{r,u}(t) = \operatorname{clip}\!\left(\beta_{r,u}(t),\; 0.05,\; 0.98\right)$$
   $$d_{\perp}^2(r, u, t) = \left\|\mathbf{p}_u(t) - \left(\mathbf{p}_1(t) + \hat{\beta}_{r,u}(t)\,\mathbf{s}_r(t)\right)\right\|_2^2$$
   $$\Omega_{r,u}(t) = \mathbb{I}\!\left(0.05 < \beta_{r,u}(t) < 1.05\right) \cdot \exp\!\left(-\frac{d_{\perp}^2(r, u, t)}{2 \cdot 2.5^2}\right)$$
   レシーバー $r$ は自身が受ける最大遮蔽 $\max_{u \in \mathcal{V}_{\text{def}}} \Omega_{r,u}(t)$、守備選手 $u$ は自身が塞いでいる最大遮蔽 $\max_{r \in \mathcal{V}_{\text{rec}}} \Omega_{r,u}(t)$、QB およびボールは全レシーバー平均遮蔽 $\frac{1}{5}\sum_{r \in \mathcal{V}_{\text{rec}}} \max_{u} \Omega_{r,u}(t)$ を値として持つ。
5. **QBからの距離（`dist_from_qb`, ch 4）** および **6. ボールからの距離（`dist_from_ball`, ch 5）**：
   $$x_{\text{rel}}^{(4)}(t, v) = \frac{d_{v,1}(t)}{20.0}, \qquad x_{\text{rel}}^{(5)}(t, v) = \frac{d_{v,0}(t)}{20.0}$$
7. **ボール方向への速度成分（`vel_toward_ball`, ch 6）**：現在ボール位置へ向かう単位方向ベクトルへの速度射影（$10\text{ yd/s}$ 正規化）：
   $$x_{\text{rel}}^{(6)}(t, v) = \frac{1}{10.0}\, \mathbf{v}_v(t)^\top \frac{\mathbf{p}_0(t) - \mathbf{p}_v(t)}{\|\mathbf{p}_0(t) - \mathbf{p}_v(t)\|_2 + 10^{-4}}$$
8. **最近傍味方スペーシング（`teammate_spacing`, ch 7）**：バンチ密集とワイド配置を識別する最近傍味方距離（$15\text{ yd}$ 正規化）：
   $$x_{\text{rel}}^{(7)}(t, v) = \frac{1}{15.0} \min_{u \in \text{Same}(v)} d_{vu}(t)$$

モデル入力時には、データセット全体のチャネル別平均・標準偏差 $(\mu_c, \sigma_c)$ で各チャネルを標準化した $\tilde{\mathbf{x}}_{\text{rel}}$ を用いる。

> [!NOTE]
> **アブレーション実験用の派生指標**（[single_side_pipeline.py](file:///home/riku/SA_TDGFormer/single_side_pipeline.py), [noblitz_comprehensive_experiments.py](file:///home/riku/SA_TDGFormer/noblitz_comprehensive_experiments.py)）：「ディフェンス＋ボールのみ（$V=8$）」では攻撃座標を一切用いず、スナップ時のボール座標 $\mathbf{p}_0(0)$ と現在ボール座標 $\mathbf{p}_0(t)$ を結ぶ飛行線分に対する守備選手の垂線距離遮蔽度 `flight_lane_occlusion` や味方守備ヘルプ密度 `def_help_density`（$\sigma=6.0\text{ yd}$）を定義した。また「ボール完全除外（$V=13$）」ではボール関連の ch 5・ch 6 およびボールノードを完全削除した6チャネルのみを使用する。

---

### 3.3 4チャネル動的距離エッジ $\mathcal{E}_{\text{sem}}$ の計算式
時間フレーム $T = 64$ を4フレーム単位（$K = T / T_s = 4$）で平均プーリングし、$T_s = 16$ 個の戦術フェーズ $\tau \in \{1, \dots, 16\}$ におけるペア間二乗距離 $\bar{D}^2_{\tau,vu}$ と正の接近速度 $\bar{C}_{\tau,vu}$ を求める：
$$\bar{D}^2_{\tau,vu} = \frac{1}{4} \sum_{k=0}^{3} d_{vu}(4(\tau-1)+k)^2, \qquad \bar{C}_{\tau,vu} = \frac{1}{4} \sum_{k=0}^{3} \max\!\Big(0,\; 10.0\big(d_{vu}(t_k - 1) - d_{vu}(t_k)\big)\Big)$$

これらを用いて、フェーズ $\tau$ ごとに以下の4チャネルの動的距離エッジ行列 $\mathcal{E}_{\text{sem}}[:, \tau] \in \mathbb{R}^{4 \times V \times V}$ を構築する（$\widetilde{\operatorname{RowNorm}}(\mathbf{W})_{vu} = W_{vu} / \max(\sum_{u'} W_{vu'}, 10^{-6})$ は行正規化作用素）：

1. **同陣営距離親和度（edge 0, $\sigma=8.0\text{ yd}$）**：
   $$E^{(0)}_{\tau,vu} = \widetilde{\operatorname{RowNorm}}\!\left(\mathbb{I}\big(u \in \text{Same}(v) \cup \{v\}\big) \cdot \exp\!\left(-\frac{\bar{D}^2_{\tau,vu}}{2 \cdot 8.0^2}\right)\right)$$
2. **敵陣営間カバー親和度（edge 1, $\sigma=6.0\text{ yd}$）**：
   $$E^{(1)}_{\tau,vu} = \widetilde{\operatorname{RowNorm}}\!\left(\mathbb{I}\big(u \in \text{Opp}(v)\big) \cdot \exp\!\left(-\frac{\bar{D}^2_{\tau,vu}}{2 \cdot 6.0^2}\right)\right)$$
3. **敵陣営間接近速度インタラクション（edge 2, $\sigma=10.0\text{ yd}$）**：
   $$E^{(2)}_{\tau,vu} = \mathbb{I}\big(u \in \text{Opp}(v)\big) \cdot \frac{\bar{C}_{\tau,vu}}{8.0} \cdot \exp\!\left(-\frac{\bar{D}^2_{\tau,vu}}{2 \cdot 10.0^2}\right)$$
4. **ボール中心近接親和度（edge 3, $\sigma=10.0\text{ yd}$）**：
   $$E^{(3)}_{\tau,vu} = \widetilde{\operatorname{RowNorm}}\!\left(\mathbb{I}\big(v=0 \lor u=0\big) \cdot \exp\!\left(-\frac{\bar{D}^2_{\tau,vu}}{2 \cdot 10.0^2}\right)\right)$$

---

## 4. Semantic SA-TDGFormer 自己教師あり学習の数理定式化

### 4.1 2ストリーム時空間エンコーダ（[semantic_satdgformer.py](file:///home/riku/SA_TDGFormer/semantic_satdgformer.py)）

#### (1) Gnet ストリーム（`DistanceEdgeGnet`: 動的距離エッジ ST-GCN + TDCN）
時間ステム畳み込み（stride 2 × 2層）により時間解像度を $T=64 \to T_s=16$ に圧縮した後、3分割の静的役割隣接行列 $\mathbf{A}_{\text{phys}} \in \mathbb{R}^{3 \times V \times V}$（自己ループ $\mathbf{I}_V$、陣営内結合、陣営間結合）、学習可能トポロジー補正 $\mathbf{A}_{\text{learn}}$、および4チャネル動的距離エッジ $\mathbf{E}^{(m)}_\tau$（学習可能スカラーゲート $\gamma_m$ 付き）を統合するグラフ畳み込みとマルチスケール時間畳み込み（dilation $d \in \{1, 2, 3\}$ ＋ 時間 MaxPool の4分岐結合）を4層適用する：
$$\mathbf{H}^{(\ell+1)}_{\text{spatial}}(\tau) = \operatorname{GELU}\!\left(\operatorname{BN}\!\left(\sum_{k=0}^{2} \mathbf{W}_{\text{st},k}^{(\ell)} \mathbf{H}^{(\ell)}(\tau) \left(\mathbf{A}_{\text{phys}}^{(k)} + \mathbf{A}_{\text{learn}}^{(k)}\right) + \sum_{m=0}^{3} \gamma_m^{(\ell)} \mathbf{W}_{\text{dyn},m}^{(\ell)} \mathbf{H}^{(\ell)}(\tau) \mathbf{E}^{(m)}_\tau\right) + \mathbf{H}^{(\ell)}_{\text{res}}(\tau)\right)$$
$$\mathbf{F}_g = \operatorname{Gnet}(\tilde{\mathbf{x}}_{\text{rel}}, \mathcal{E}_{\text{sem}}) \in \mathbb{R}^{D_s \times T_s \times V} \qquad (D_s = 128)$$

また、オンライン `Gnet` および射影ヘッドのパラメータ $\theta_q$ の指数移動平均（EMA）により、勾配を流さない安定教師エンコーダ `Gnet_ema`（パラメータ $\theta_k$）を更新する：
$$\theta_k \leftarrow \mu \theta_k + (1 - \mu) \theta_q \qquad (\mu = 0.995)$$

#### (2) Tnet ストリーム（`EdgeBiasedTnet`: 距離エッジバイアス付き Trajectory Transformer）
カーネル・ストライド $(4, 1)$ の時間チューブレット埋め込みで $T_s = 16$ トークンに変換し、空間位置埋め込み $\mathbf{P}_V \in \mathbb{R}^{1 \times V \times D_s}$ と時間位置埋め込み $\mathbf{P}_T \in \mathbb{R}^{T_s \times 1 \times D_s}$ を加算する。各層の空間 Multi-Head Self-Attention（ヘッド数 $H = 4$, $d_h = D_s / H = 32$）では、4チャネル動的距離エッジを線形射影したヘッド別バイアス $\mathbf{B}_{\tau}^{(h)} = (\mathbf{W}_{\text{edge}} \mathcal{E}_{\text{sem}}[:, \tau])^{(h)} \in \mathbb{R}^{V \times V}$ をアテンションロジットへ直接加算し、続いて各ノード独立の時間 Self-Attention を適用する：
$$\operatorname{Attn}_{\text{spatial}}^{(h)}(\mathbf{Q}_\tau, \mathbf{K}_\tau, \mathbf{V}_\tau) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}_\tau \mathbf{K}_\tau^\top}{\sqrt{d_h}} + \mathbf{B}_{\tau}^{(h)}\right)\mathbf{V}_\tau$$
$$\mathbf{F}_t = \operatorname{Tnet}(\tilde{\mathbf{x}}_{\text{rel}}, \mathcal{E}_{\text{sem}}) \in \mathbb{R}^{D_s \times T_s \times V}$$

#### (3) 時空間ボトルネック融合（`semantic_neck`）と4階テンソル出力
推論時（マスク・拡張なし）には、教師 $\mathbf{F}_{g,\text{ema}}$ と $\mathbf{F}_t$ をチャネル結合（$256$ 次元）し、$1 \times 1$ 畳み込みネックと各 $(v, \tau)$ 単位の `LayerNorm` によって $D_{\text{emb}} = 32$ 次元の整ったセマンティクス表現へ写像し、軸を並べ替えて4階テンソル $\mathcal{X}_{\text{sem}}$ を出力する：
$$\mathbf{S} = \operatorname{LayerNorm}_{D_{\text{emb}}}\!\Big(\operatorname{Neck}\big([\mathbf{F}_{g,\text{ema}} \,\|\, \mathbf{F}_t]\big)\Big) \in \mathbb{R}^{N \times D_{\text{emb}} \times T_s \times V} \;\xrightarrow{\text{permute}}\; \mathcal{X}_{\text{sem}} \in \mathbb{R}^{N \times V \times T_s \times D_{\text{emb}}}$$

---

### 4.2 3つの自己教師あり学習（SSL）損失関数
学習時には同一サンプルから弱拡張ビュー $(\mathbf{x}^{(1)}, \mathcal{E}^{(1)})$ と強拡張ビュー $(\mathbf{x}^{(2)}, \mathcal{E}^{(2)})$ を生成し、View 2 に対してマスク率 $\rho = 0.75$ の時間チューブマスクと2D平滑化ブロックマスクの混合バイナリマスク $\mathbf{M} \in \{0, 1\}^{T_s \times V}$（$1$: マスク対象、$0$: 可視）を適用する。マスク位置は学習可能トークン $\mathbf{m}_{\text{tok}}$ に置換し、接続エッジも $1 - 0.7 M_{\tau,v}$ で減衰させる。

1. **クロスストリーム対照損失 $\mathcal{L}_{\text{con}}$（Symmetric InfoNCE）**
   時空間平均プーリング（GAP）後に MLP 射影・$\ell_2$ 正規化したバッチ内特徴 $\mathbf{z}_{g,i}, \mathbf{z}_{t,i} \in \mathbb{R}^{128}$（$B = 128$, 温度 $\tau_{\text{temp}} = 0.1$）に対し、2ストリーム間の視点不変なプレー表現の一致を課す：
   $$\mathcal{L}_{\text{con}} = -\frac{1}{2B} \sum_{i=1}^{B} \left[ \log \frac{\exp(\mathbf{z}_{g,i}^\top \mathbf{z}_{t,i} / \tau_{\text{temp}})}{\sum_{j=1}^{B} \exp(\mathbf{z}_{g,i}^\top \mathbf{z}_{t,j} / \tau_{\text{temp}})} + \log \frac{\exp(\mathbf{z}_{t,i}^\top \mathbf{z}_{g,i} / \tau_{\text{temp}})}{\sum_{j=1}^{B} \exp(\mathbf{z}_{t,i}^\top \mathbf{z}_{g,j} / \tau_{\text{temp}})} \right]$$

2. **非対称 EMA 自己蒸留損失 $\mathcal{L}_{\text{distill}}$**
   75%マスク入力を受けた `Tnet` 側の Predictor 出力 $\mathbf{p}_{t,i} = \operatorname{ normalize }(\operatorname{Pred}(\mathbf{z}_{t,i}))$ から、マスクなし教師 `Gnet_ema` の出力 $\mathbf{z}_{g,\text{ema},i}$（勾配停止）を予測させる：
   $$\mathcal{L}_{\text{distill}} = \frac{1}{B} \sum_{i=1}^{B} \left(1 - \mathbf{p}_{t,i}^\top \,\operatorname{sg}\big(\mathbf{z}_{g,\text{ema},i}\big)\right)$$

3. **マスク現在戦術状態 ＋ 0.8秒先戦術変化（$\Delta$）予測損失 $\mathcal{L}_{\text{tac}}$**
   マスク入力から得た32次元ボトルネック表現 $\mathbf{S}_{\text{masked}} \in \mathbb{R}^{B \times 32 \times T_s \times V}$ のみから、軽量 $1 \times 1$ デコーダによって **「現在フェーズ $\tau$ の戦術状態 $\bar{\mathbf{x}}_{\tau} \in \mathbb{R}^{C_{\text{in}}}$」と「2フェーズ（約 $0.8\text{ 秒}$）先の戦術変化量 $\Delta \bar{\mathbf{x}}_{\tau} = \bar{\mathbf{x}}_{\min(\tau+2, T_s)} - \bar{\mathbf{x}}_{\tau} \in \mathbb{R}^{C_{\text{in}}}$」の計 $2 C_{\text{in}}$ チャネル** を同時に復元する（推論時の非マスク入力でも表現が正確に保たれるよう可視トークンにも重み $\eta_{\text{vis}} = 0.15$ を付与）：
   $$\mathbf{Y}_{\text{target}}(\tau, v) = \begin{bmatrix} \bar{\mathbf{x}}_{\tau,v} \\ \bar{\mathbf{x}}_{\min(\tau+2, T_s),v} - \bar{\mathbf{x}}_{\tau,v} \end{bmatrix} \in \mathbb{R}^{2 C_{\text{in}}}, \qquad w_{\tau,v} = M_{\tau,v} + 0.15\,(1 - M_{\tau,v})$$
   $$\mathcal{L}_{\text{tac}} = \frac{\sum_{b,\tau,v} w_{b,\tau,v} \cdot \frac{1}{2 C_{\text{in}}} \left\|\widehat{\mathbf{Y}}_{b,\tau,v} - \mathbf{Y}_{\text{target},b}(\tau, v)\right\|_2^2}{\sum_{b,\tau,v} w_{b,\tau,v} + 10^{-6}}$$

4. **総合損失関数**（初期15エポックの蒸留ウォームアップ付き）：
   $$\mathcal{L}_{\text{total}} = 1.0\,\mathcal{L}_{\text{con}} + \lambda_{\text{distill}}(e)\,\mathcal{L}_{\text{distill}} + 1.5\,\mathcal{L}_{\text{tac}}, \qquad \lambda_{\text{distill}}(e) = 0.5 \cdot \min\!\left(1.0,\; \frac{e}{15.0}\right)$$

---

## 5. スケール適応型正則化4階テンソル TULCA と 2D 射影の定式化

### 5.1 4階テンソル TULCA の多重線形比較目的関数（[tulca_analysis.py](file:///home/riku/SA_TDGFormer/tulca_analysis.py)）
Mode-0（プレー軸）展開に対して学習データ内のみで標準化した4階テンソル $\mathcal{X} \in \mathbb{R}^{N \times I_1 \times I_2 \times I_3}$（提案手法では $I_1 = V = 14,\; I_2 = T_s = 16,\; I_3 = D_{\text{emb}} = 32$）と比較ラベル $y_i \in \{0, 1\}$ を入力とする。TULCA は Mode 1（位置）・Mode 2（時間）・Mode 3（特徴）の3つのモード射影行列 $\mathbf{M}_m \in \mathbb{R}^{I_m \times K_m}$（全手法公平比較のため圧縮コア形状を $(K_1, K_2, K_3) = (3, 3, 3)$、計 $27$ 次元に統一）を推定し、各プレーを圧縮コアテンソル $\mathcal{Z}_i \in \mathbb{R}^{3 \times 3 \times 3}$ へ多重線形射影する：
$$\mathcal{Z} = \mathcal{X} \times_1 \mathbf{M}_1^\top \times_2 \mathbf{M}_2^\top \times_3 \mathbf{M}_3^\top$$

各モード $m \in \{1, 2, 3\}$ において、他モードを固定射影したもとでのクラス $c \in \{0, 1\}$ のクラス内共分散行列を $\mathbf{C}_{w,c}^{(m)}$、クラス間共分散行列を $\mathbf{C}_{\text{bw},c}^{(m)}$ とすると、重みパラメータ $(\mathbf{w}_{\text{tg}}, \mathbf{w}_{\text{bg}}, \mathbf{w}_{\text{bw}})$ および正則化係数 $(\gamma_a, \gamma_b)$ を用いた分子共分散 $\mathbf{C}_a^{(m)}$ と分母（背景）共分散 $\mathbf{C}_b^{(m)}$ は次式で表される：
$$\mathbf{C}_a^{(m)} = \sum_{c \in \{0,1\}} w_{\text{bw},c}\,\mathbf{C}_{\text{bw},c}^{(m)} + \sum_{c \in \{0,1\}} w_{\text{tg},c}\,\mathbf{C}_{w,c}^{(m)} + \gamma_a \mathbf{I}_{I_m}$$
$$\mathbf{C}_b^{(m)} = \sum_{c \in \{0,1\}} w_{\text{bg},c}\,\mathbf{C}_{w,c}^{(m)} + \gamma_b \mathbf{I}_{I_m}$$

各モードの射影行列 $\mathbf{M}_m$（$\mathbf{M}_m^\top \mathbf{M}_m = \mathbf{I}_{K_m}$）は、以下のトレース比最大化問題を反復固有値分解（$\mathbf{C}_a^{(m)} - \alpha_m \mathbf{C}_b^{(m)}$ の上位 $K_m$ 固有ベクトル抽出と $\alpha_m \leftarrow \operatorname{tr}(\mathbf{M}_m^\top \mathbf{C}_a^{(m)} \mathbf{M}_m) / \operatorname{tr}(\mathbf{M}_m^\top \mathbf{C}_b^{(m)} \mathbf{M}_m)$ の交互更新）によって大域最適に求解される：
$$\max_{\mathbf{M}_m^\top \mathbf{M}_m = \mathbf{I}_{K_m}} \frac{\operatorname{tr}\!\left(\mathbf{M}_m^\top \mathbf{C}_a^{(m)} \mathbf{M}_m\right)}{\operatorname{tr}\!\left(\mathbf{M}_m^\top \mathbf{C}_b^{(m)} \mathbf{M}_m\right)}$$

- **判別 TULCA モード（2群分離）**：$\mathbf{w}_{\text{tg}} = [0, 0],\; \mathbf{w}_{\text{bg}} = [1, 1],\; \mathbf{w}_{\text{bw}} = [1, 1]$（両群内の分散を抑え、2群間の重心差を最大化）。
- **対照 TULCA モード（崩壊多様性展開）**：$\mathbf{w}_{\text{tg}} = [0, 1],\; \mathbf{w}_{\text{bg}} = [1, 0],\; \mathbf{w}_{\text{bw}} = [1, 1]$（通常守備群 $c=0$ を1点に凝縮しつつ、守備崩壊群 $c=1$ 内の多様な崩れ方の分散を広げる）。

### 5.2 スケール適応型トレース比例共分散正則化（数理的改良）
標準化済み4階テンソルに対する `TULCA` 内部のクラス内散布行列 $\mathbf{C}_{w,c}^{(m)}$ は、全要素数 $|\mathcal{X}| = N \cdot I_1 \cdot I_2 \cdot I_3$ オーダー（$10^6 \sim 10^7$）のトレースを持つため、微小な固定正則化（$10^{-3}$ 等）では `LayerNorm` の零空間方向や時間軸の高周波ジグザグ固有ベクトルへ過適合する。これを防ぐため、平均対角スケールに比例する以下の**トレース比例スケーリング正則化則**を導入した：
$$\gamma_b = 0.30 \cdot \frac{N \cdot I_1 \cdot I_2 \cdot I_3}{\max(I_1, I_2, I_3)}, \qquad \gamma_a = 10^{-3}\,\gamma_b$$

### 5.3 圧縮コアテンソルから 2次元比較空間への射影
1. **全データ Visual Analytics（Rank-2 CP / PARAFAC 分解）**：圧縮コアテンソル $\mathcal{Z} \in \mathbb{R}^{N \times 3 \times 3 \times 3}$ の多重線形構造を崩さずに2次元座標 $\mathbf{P} \in \mathbb{R}^{N \times 2}$ を得るため、SVD 初期化による Rank-2 CP 分解を行い、Mode-0 因子行列 $\mathbf{U}^{(0)} \in \mathbb{R}^{N \times 2}$ を列ごとに標準化・正例正方向へ符号整合する：
   $$\mathcal{Z} \approx \sum_{r=1}^{2} \lambda_r\, \mathbf{u}_r^{(0)} \circ \mathbf{u}_r^{(1)} \circ \mathbf{u}_r^{(2)} \circ \mathbf{u}_r^{(3)}, \qquad \tilde{p}_{i,r} = \operatorname{sign}_r \cdot \frac{u_{i,r}^{(0)} - \bar{u}_r^{(0)}}{\sigma_{u_r^{(0)}}}$$
2. **5-Fold 未知テストデータ評価（Out-of-Sample Core PCA）**：未知サンプルへの厳密な out-of-sample 射影を保証するため、各 Fold の学習コア展開行列 $\mathbf{F}_{\text{tr}} = \operatorname{unfold}_0(\mathcal{Z}_{\text{tr}}) \in \mathbb{R}^{N_{\text{tr}} \times 27}$ のみで学習した上位2主成分へテストコア $\mathbf{F}_{\text{te}}$ を線形射影する。

---

## 6. 評価指標・解釈性指標・統計検定の計算式一覧

### 6.1 5-Fold 識別精度（ROC-AUC / PR-AUC）と位置ノイズ頑健性プロトコル
5-Fold 層化交差検証の各 Fold 内で学習したバランス重み付きロジスティック回帰による正例予測確率を $\hat{p}_i \in (0, 1)$、正例集合を $\mathcal{I}_1$（$N_1 = |\mathcal{I}_1|$）、負例集合を $\mathcal{I}_0$（$N_0 = |\mathcal{I}_0|$）とする。
- **ROC-AUC**（クラス不均衡に不変な順序識別確率）：
  $$\text{ROC-AUC} = \frac{1}{N_1 N_0} \sum_{i \in \mathcal{I}_1} \sum_{j \in \mathcal{I}_0} \left[\mathbb{I}(\hat{p}_i > \hat{p}_j) + \frac{1}{2}\mathbb{I}(\hat{p}_i = \hat{p}_j)\right]$$
- **PR-AUC（Average Precision）**（少数派である守備崩壊クラスの適合率 $P_k$・再現率 $R_k$ 曲線下面積）：
  $$\text{PR-AUC} = \sum_{k} (R_k - R_{k-1})\,P_k$$
- **位置ノイズ負荷モデル**：テスト時に各プレー全体の立ち位置平行シフト $\boldsymbol{\delta}_i \sim \mathcal{N}(\mathbf{0}, (3.0\text{ yd})^2 \mathbf{I}_2)$ と各選手・各時刻の独立揺らぎ $\boldsymbol{\epsilon}_{i,v,t} \sim \mathcal{N}(\mathbf{0}, (1.0\text{ yd})^2 \mathbf{I}_2)$ を重畳した $\tilde{\mathbf{p}}_{i,v}(t) = \mathbf{p}_{i,v}(t) + \boldsymbol{\delta}_i + \boldsymbol{\epsilon}_{i,v,t}$ に対する 5-Fold ROC-AUC を計測する。

### 6.2 2次元潜在空間クラス分離度（2D Fisher 判別比 $J_{\text{Fisher}}$）
2次元投影座標 $\mathbf{p}_i \in \mathbb{R}^2$ におけるクラス $c \in \{0, 1\}$ の標本平均ベクトルを $\boldsymbol{\mu}_c = \frac{1}{N_c}\sum_{i \in \mathcal{I}_c} \mathbf{p}_i$、共分散行列を $\boldsymbol{\Sigma}_c$ としたとき、群間重心距離の2乗と群内総分散の比として定義する：
$$J_{\text{Fisher}} = \frac{\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0\|_2^2}{\operatorname{tr}(\boldsymbol{\Sigma}_1) + \operatorname{tr}(\boldsymbol{\Sigma}_0) + 10^{-9}}$$

### 6.3 多重線形サリエンシー整合型の物理・戦術指標相関係数 $r_c$
TULCA が抽出した位置第1成分 $\mathbf{M}_{\text{pos}}[:, 1]$ と時間第1成分 $\mathbf{M}_{\text{time}}[:, 1]$ の積から、ボールを除く選手ノード集合 $\mathcal{V}_{\text{player}}$ 上の時空間重要度重み $w_{v,\tau}$ を構成し、各プレーの物理指標 $c$ の加重代表値 $\bar{q}_{i,c}$ と TULCA 第1軸スコア $a_i = \tilde{p}_{i,1}$ とのピアソン相関係数 $r_c$ を算出する：
$$w_{v,\tau} = \frac{|M_{\text{pos}}(v, 1)| \cdot |M_{\text{time}}(\tau, 1)|}{\sum_{v' \in \mathcal{V}_{\text{player}}} \sum_{\tau'=1}^{T_s} |M_{\text{pos}}(v', 1)| \cdot |M_{\text{time}}(\tau', 1)|}$$
$$\bar{q}_{i,c} = \sum_{v \in \mathcal{V}_{\text{player}}} \sum_{\tau=1}^{T_s} w_{v,\tau}\, x_{\text{rel,phys}}^{(c)}(i, \tau, v), \qquad r_c = \frac{\sum_{i=1}^{N} (a_i - \bar{a})(\bar{q}_{i,c} - \bar{q}_{\cdot,c})}{\sqrt{\sum_{i=1}^{N}(a_i - \bar{a})^2}\sqrt{\sum_{i=1}^{N}(\bar{q}_{i,c} - \bar{q}_{\cdot,c})^2}}$$

### 6.4 チーム間分散分析（ANOVA）と分散説明率（効果量 $\eta^2$）
NFL チーム群 $g \in \{1, \dots, G\}$（攻撃 $G=32$、4-DL主体守備 $G=25$）ごとの標本数を $n_g$、群平均を $\bar{z}_g$、全体平均を $\bar{z}$ としたとき、一元配置分散分析の $F$ 統計量およびチーム間分散説明率 $\eta^2 \in [0, 1]$ を次式で評価する（併せて順位ベースの Kruskal-Wallis 検定統計量 $H$ と Benjamini-Hochberg FDR 補正 $q$ 値を算出）：
$$\text{SS}_{\text{between}} = \sum_{g=1}^{G} n_g (\bar{z}_g - \bar{z})^2, \qquad \text{SS}_{\text{within}} = \sum_{g=1}^{G} \sum_{i \in \mathcal{G}_g} (z_i - \bar{z}_g)^2, \qquad \text{SS}_{\text{total}} = \text{SS}_{\text{between}} + \text{SS}_{\text{within}}$$
$$F = \frac{\text{SS}_{\text{between}} / (G - 1)}{\text{SS}_{\text{within}} / (N - G)}, \qquad \eta^2 = \frac{\text{SS}_{\text{between}}}{\text{SS}_{\text{total}}}$$

---

## 7. 提案手法の優位性と新規知見を証明する実証エビデンス総括

- [1_noblitz_data_reduction_benchmark.png](./outputs/noblitz_suite/1_noblitz_data_reduction_benchmark.png)（エンティティ視点・データ削減4手法の5-Fold比較）
- [2_noblitz_architecture_and_emergent_correlations.png](./outputs/noblitz_suite/2_noblitz_architecture_and_emergent_correlations.png)（AIストリーム・SSLマスク目標・平坦化比較・空間ロール・創発的戦術相関）
- [3_noblitz_multitask_and_team_variance.png](./outputs/noblitz_suite/3_noblitz_multitask_and_team_variance.png)（再学習ゼロ4タスク比較ラベル切替と非ブリッツ守備チーム分散）
- [1_team_anova_effect_sizes.png](./outputs/developing_pass/team_profiles/1_team_anova_effect_sizes.png)（攻撃32チーム・守備25チームの結果 vs 戦術プロセス分散説明率）

### 7.1 アピールすべき5つの定量的エビデンス（論文・発表の主張骨子）

| 主張（アピールポイント） | 比較対象（ベースライン / アブレーション） | 実証された定量結果（すべてリークなし5-Fold CV または全体統計） |
| :--- | :--- | :--- |
| **1. 圧倒的な位置ノイズ耐性と2D潜在空間分離度** | 生座標 `[x,y,s]` + TULCA vs 提案 `Semantic AI` + TULCA | ・ルート展開型パス（$N=3,289$）で未知2D Fisher分離度が **`0.0777 → 0.1545`（1.99倍、対照TULCAで9.20倍）**、位置ノイズ時ROC-AUCが **`0.5738 → 0.6639`（+9.0pt）**。<br>・非ブリッツ統制（$N=2,492$）で Clean ROC **`0.7107`**（3手法中最高）、ノイズ時 **`0.5901 → 0.6917`（+10.2pt）**、パス成功限定（$N=1,693$）で **ROC `0.8083`・未知2D Fisher `0.4633`**。 |
| **2. 4階テンソル構造保持（TULCA）の必然性** | 同一AI特徴の平坦化 PCA (27d) / 正則化 LDA (7,168d) vs 4階 TULCA (27d) | ・5-Fold ROC-AUC：`LDA 0.6489 < PCA 0.6993 < 提案4階TULCA 0.7107`。<br>・未知2D Fisher分離度：`LDA 0.0317` / `PCA 0.1024` に対し **提案4階TULCA `0.1472`（PCA比 +43.8%、LDA比 4.64倍）**。 |
| **3. 75%時空間マスク＋未来予測が幾何ショートカットを封じる証明** | マスクなし簡易 DAE (`mask=0`) vs 提案フルSSL (`mask=75% + ΔFuture`) | ・マスクなしDAEは精度（ROC `0.7099`）こそ維持するが、TULCA軸が**ボール幾何距離（$r=+0.781$）に支配され空間圧力相関（$r=+0.048$）が消失**。<br>・75%マスク＋未来予測により幾何距離依存を抑え、遮蔽度・圧力・詰め速度の複合戦術軸を獲得（未来予測除外時は ROC `-0.88pt` 低下）。 |
| **4. ボール飛距離に頼らない「投球前2.7秒」のカバー破綻予兆抽出** | ボール完全除外 (`V=13`) ＆ 投球瞬間打ち切り (`pass_forward`, 中央2.7秒) | ・**ボール完全除外**でも未知2D Fisher **`0.1596`（生座標の2.05倍）**。<br>・**投球前のみ**では生座標が分離不能（Fisher `0.0163`）になる中、提案手法は **`0.0936`（5.74倍）** で分離し、幾何距離相関ゼロ（$|r| \le 0.07$）のもとで**遮蔽度 $r=+0.841$・空間圧力 $r=+0.736$・クッション $r=-0.647$** を純度100%で抽出。 |
| **5. 再学習ゼロでのチーム戦術スキーム分離と Equifinality の発見** | 32チーム分散分析 ＆ 非ブリッツ下のマンカバー軍 vs ソフトゾーン軍識別 | ・チーム間で結果（崩壊率 $p=0.97/0.30$、EPA $p=0.13/0.73$）は有意差がない一方、プロセス（攻撃初期味方間隔 $\eta^2=11.3\%, p<10^{-60}$、守備初期クッション $p<10^{-37}$）と提案AI軸（対照TULCA $F=9.79, p=4.1\times 10^{-35}$ vs 生座標 $F=1.71$）に極端な有意差。<br>・非ブリッツ4メンラッシュ時の**マンカバー対ソフトゾーン守備識別で、生座標比 6.46倍（未知2D Fisher `0.1044 → 0.6744`、ROC `0.7138 → 0.7917`）** を再学習ゼロで達成。 |

---

## 8. コードベース・検証システムとの対応参照表
- **前処理・センサー欠陥除去・リサンプリング**：[preprocess.py](file:///home/riku/SA_TDGFormer/preprocess.py), [noblitz_build_datasets.py](file:///home/riku/SA_TDGFormer/noblitz_build_datasets.py)
- **8チャネル戦術関係指標・4チャネル動的距離エッジ**：[tactical_graph.py](file:///home/riku/SA_TDGFormer/tactical_graph.py)
- **Semantic SA-TDGFormer 2ストリームSSL**：[semantic_satdgformer.py](file:///home/riku/SA_TDGFormer/semantic_satdgformer.py)
- **正則化4階 TULCA・CP 2D射影・5-Fold検証**：[tulca_analysis.py](file:///home/riku/SA_TDGFormer/tulca_analysis.py)
- **非ブリッツ網羅アブレーション・チーム分散分析**：[noblitz_comprehensive_experiments.py](file:///home/riku/SA_TDGFormer/noblitz_comprehensive_experiments.py), [team_profile_analysis.py](file:///home/riku/SA_TDGFormer/team_profile_analysis.py)
- **対話的検証Webアプリケーション（Port 8510）**：[noblitz_discovery_app.py](file:///home/riku/SA_TDGFormer/noblitz_discovery_app.py), [discovery.html](file:///home/riku/SA_TDGFormer/static/discovery.html)

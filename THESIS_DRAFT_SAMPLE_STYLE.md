# 自己教師あり時空間表現とテンソル統合線形比較分析に基づくアメリカンフットボールの視覚的戦術要因分析

---

## 要旨

近年，スポーツ分野では選手およびボールの位置座標を高頻度で計測するトラッキングデータの蓄積が進み，従来の結果統計だけでは捉えきれなかった動的な戦術理解や意思決定支援への活用が期待されている．特にアメリカンフットボールのパスプレーでは，攻撃側のルート概念と守備側のカバレッジや偽装ローテーションが数秒間のうちに複雑に相互作用するため，成否を分けた戦術的要因を時空間的な連なりとして解明することの意義は大きい．しかし，生の座標系列をそのまま比較・可視化すると，隊形の左右反転やフィールド上の初期位置といった幾何学的バイアスおよび計測ノイズに分析結果が支配されやすい．一方で，深層学習モデルによって高次特徴を抽出する従来手法の多くは，時間軸や選手軸を平均化してベクトルへ平坦化するため，いつのどの選手の動きが局面間の差異に寄与したかという解釈性が損なわれるという課題がある．

そこで本研究では，トラッキングデータから自己教師あり学習によって抽出した時空間特徴を平坦化せずに 4 次元テンソルとして保持し，テンソル統合線形比較分析法（Tensor Unified Linear Comparative Analysis; TULCA）と組み合わせることで，戦術局面の比較と差異要因の特定を一体的に支援する視覚的分析手法を提案する．提案手法では，座標入力型の高次元モデルと，絶対座標を排した平行移動不変な戦術関係グラフモデルの 2 変種の自己教師あり時空間ネットワークを構築し，プレー・選手役割・時間フェーズ・潜在特徴の 4 軸からなる特徴テンソルを生成する．さらに，TULCA の各軸投影行列と線形判別重みを用いた厳密な多重線形逆投影を導入することで，非線形クラスタリングを介することなく，プレーの成否や守備崩壊に対する各選手役割・各時間帯の寄与度を元の時空間およびフィールド軌跡上に直接可視化する対話的システムを実装した．

提案手法の有効性を検証するため，NFL（National Football League）の公式トラッキングデータからパスラッシュ人数の交絡を統制したパスプレー群および非対称な 3×1 Trips 隊形プレー群を対象として定量評価と事例分析を行った．その結果，提案手法は生座標の可視化で生じる左右鏡像バイアスを除去し，平坦化手法や手設計ルールを上回る識別性能と位置ノイズ耐性を達成した．また，同一ルート概念内の成否要因，守備カバレッジ偽装との相性，ならびに投球前後の決定的な選手と時間帯を直感的に特定できることを確認した．

---

## 目次

- **1 序論**
  - 1.1 背景
  - 1.2 先行研究
    - 1.2.1 集団球技およびアメリカンフットボールのトラッキング戦術分析
    - 1.2.2 テンソル分解・比較分析および視覚的分析に関する研究
  - 1.3 本研究
- **2 提案手法**
  - 2.1 概要
  - 2.2 トラッキングデータの前処理と戦術関係グラフの構築
    - 2.2.1 攻撃方向の正規化と進行度リサンプリング
    - 2.2.2 選手ノード整列と非対称隊形の鏡像正準化
    - 2.2.3 平行移動不変な戦術関係特徴量と動的距離エッジ
  - 2.3 自己教師あり時空間学習による 4 次元特徴テンソルの構築
    - 2.3.1 SA-TDGFormer の 2 変種構成
    - 2.3.2 時空間マスク付き自己教師あり学習と 4 次元テンソル保持
  - 2.4 TULCA を用いた戦術比較分析と時空間逆投影
    - 2.4.1 TULCA の概要と 4 次元テンソルへの適用
    - 2.4.2 低次元特徴テンソルの 2 次元可視化
    - 2.4.3 多重線形逆投影による選手役割・時間フェーズごとの厳密寄与度算出
  - 2.5 視覚的分析システムの実装
- **3 実験**
  - 3.1 使用データと評価設定
  - 3.2 定量評価実験
    - 3.2.1 左右鏡像バイアス除去と 4 次元テンソル・マスク学習の有効性検証
    - 3.2.2 戦術・ルート統制下および位置ノイズ摂動下の識別性能比較
    - 3.2.3 多様な戦術条件横断評価とカバレッジ偽装の回転方向検出
  - 3.3 分析事例
    - 3.3.1 事例 1：公式ルート概念統制下の双子ルートペアとカバレッジ偽装分析
    - 3.3.2 事例 2：3×1 Trips 隊形における鏡像正準化・線形判別軸と役割×時間寄与分析
- **4 考察**
- **5 結論**
- **参考文献**

---

## 1 序論

### 1.1 背景

近年，スポーツアナリティクスの発展に伴い，得点や獲得ヤードといった離散的な結果統計だけでなく，試合中の選手およびボールの移動を連続的に記録する時空間トラッキングデータの取得が可能になった [1, 2]．バスケットボールやサッカーをはじめとする多様な集団球技でデータ活用が進んでいるが，その中でもアメリカンフットボールは，スナップごとに明確に区切られたプレー単位で攻撃隊形・ルート概念と守備カバレッジが激しく駆け引きを行う競技特性を持つ．特に NFL（National Football League）では，全選手とボールの位置・速度を毎秒 10 フレーム（10 Hz）で計測する Next Gen Stats（NGS）トラッキングデータが整備されており [3]，従来のパス成功率や獲得ヤードといった事後結果の集計だけでは捉えきれなかった，レシーバー間のスペーシングやディフェンスバック（DB）のローテーションといった動的な戦術理解への期待が高まっている．

アメリカンフットボールのパスプレー分析において指導者やアナリストが本質的に知りたい問いは，プレー終了後の獲得ヤードそのものではなく，「同じプレーコールや隊形でありながら，なぜ一方のプレーでは守備崩壊（爆発的ゲイン）が起き，他方では阻止あるいは浅いチェックダウンに封じ込められたのか」という到着前の戦術的メカニズムである．特に現代のパス守備では，スナップ直前のセーフティ配置からスナップ後に別のカバレッジへ回転するカバレッジ偽装（Disguise）が頻繁に用いられるため，単一フレームの静止画や捕球瞬間の距離のみを切り取っても，プレー全体の成否を分けた本質的な要因を把握することは難しい．

しかし，大規模なトラッキングデータから戦術的な差異要因を体系的に抽出し，人間が解釈可能な形で比較分析することには 3 つの構造的な困難が伴う．第一に，生の座標・速度系列をそのまま次元削減や統計比較に入力すると，隊形の左右反転（例：3×1 Trips 隊形における左サイド偏重配置と右サイド偏重配置）やスナップ時のハッシュマーク位置といった，戦術の本質とは無関係な幾何学的配置がデータの分散を支配してしまう．さらに，実計測データに含まれる位置ずれや高周波ジッターによって，手設計の幾何ルール指標は容易に不安定化する．第二に，パス到達後のラン・アフター・キャッチやボールそのものの飛距離を含めたまま無制約に学習を行うと，モデルが「どれだけ深くボールが飛んだか」という結果ショートカットに依存し，投球前のカバーの綻びという原因過程を捉え損ねる恐れがある．第三に，グラフニューラルネットワーク（GNN）や Transformer などの深層学習手法は多選手間の非線形な相互作用を抽出できる一方で，最終層で時間軸および選手軸を平均プーリングして 1 次元ベクトルへと平坦化することが一般的である [4]．このような平坦化処理を施すと，「どの時間帯に・どの役割の選手が・どのような関係変化を起こしたか」という固有の多次元構造が失われ，分析者が結果を戦術的知見へと結び付けることが困難になる．

このような高次元かつ多モードな時系列データを構造を損なわずに扱う枠組みとして，多次元配列（テンソル）を用いたデータ表現とテンソル分解・比較分析手法が注目されている [5, 6]．アメリカンフットボールのトラッキングデータは本来「プレー × 選手役割 × 時間フェーズ × 特徴量」という固有の多次元構造を有しており，深層自己教師あり学習による文脈特徴抽出とテンソル線形比較分析を結合することができれば，幾何ノイズに対する頑健性と，選手役割・時間帯に直結した高い解釈性を両立できると期待される．

### 1.2 先行研究

集団球技のトラッキングデータ解析および多次元データの比較可視化に関して，これまでに多くの手法が提案されてきた．本節では，先行研究を「集団球技およびアメリカンフットボールのトラッキング戦術分析」と「テンソル分解・比較分析および視覚的分析」の 2 つの観点から整理する．

#### 1.2.1 集団球技およびアメリカンフットボールのトラッキング戦術分析

トラッキングデータを用いたチームスポーツの戦術解析では，選手群の移動軌跡から戦術パターンや期待値を定量化する機械学習手法が発展してきた．Yue ら [7] や Le ら [8] は，複数選手の協調的な移動軌跡を深層学習および模倣学習によってモデル化し，攻撃行動の予測や理想的な守備配置（ゴースティング）の推定を実現した．アメリカンフットボールにおいても，NFL Big Data Bowl を契機としてパスカバレッジの自動識別やパス到達確率・期待獲得ヤードの推定モデルが数多く提案されており [3, 9]，GNN や時空間 Transformer を用いて攻撃レシーバーと守備 DB 間の局所的なマッチアップを捉える試みが進んでいる．また，骨格動作や集団行動の分野では，空間グラフ畳み込みと時間方向の Attention を統合した自己教師あり表現学習モデル（SA-TDGFormer 等）によって，ラベルなしデータからノイズに頑健な運動表現を獲得できることが示されている [10]．

しかし，これらの深層学習に基づく予測・分類モデルの多くは，プレー単位の勝敗やイベント確率を高精度に推定することを主目的としており，最終段で時空間特徴を単一ベクトルへ集約してしまう．そのため，特定の攻撃ルート概念や守備カバレッジを固定した条件下で「どの時間のどの選手の動きが成否を分けたか」を分析者が対話的に比較・検証する用途には直接対応していない．

#### 1.2.2 テンソル分解・比較分析および視覚的分析に関する研究

複数の要因が同時に関与するスポーツデータを構造的に分析するアプローチとして，テンソル分解および比較視覚分析の研究が進められている．Papalexakis らが提案した tHoops [11] は，バスケットボールの時空間データを選手・時間・空間のテンソルとして表現し，CP 分解（CANDECOMP/PARAFAC 分解）[12] によって代表的な戦術パターンを抽出した先駆的研究である．しかし，教師なしのテンソル分解はデータ全体の主要な分散パターンを要約することには適しているものの，特定の比較条件（例えば成功局面と失敗局面，あるいはカバレッジ偽装の有無）の間にある微細な差異要因を強調して抽出することは難しい．

一方，高次元データの比較分析と可視化を統合する枠組みとして，Fujiwara らは判別分析と対照学習を単一の線形最適化問題として統合した ULCA（Unified Linear Comparative Analysis）[13] を提案し，さらに Okami らはこれを行列から高階テンソルへと拡張したテンソル統合線形比較分析法（Tensor Unified Linear Comparative Analysis; TULCA）[14] を提案した．TULCA は，テンソルの各軸に対する直交投影行列を求めることで多次元構造を保持したままクラス間の差異を強調でき，投影行列を介した元の軸空間への逆投影によって差異要因の解釈を可能にする．また，Fu らの HoopInSight [15] に代表されるように，スポーツ領域の視覚的分析システムでは統計的指標とコート・フィールド上の空間表現を連動させた対話的比較の有効性が示されている．

しかしながら，TULCA のような多重線形手法を生のトラッキング座標テンソルへ直接適用すると，隊形の左右反転や平行移動といった非線形な幾何変動を吸収しきれず，位置ノイズに対する脆弱性が残る．逆に，可視化後の 2 次元埋め込み空間上で K-means 法や階層クラスタリング等の非線形クラスタリングを介してグループ比較を行う設計では，アルゴリズムや初期値に依存した恣意的な境界が混入し，テンソル線形比較が本来持つ厳密な加算的解釈性が損なわれるという課題があった．

### 1.3 本研究

先行研究の課題を踏まえ，本研究では，自己教師あり時空間表現学習（SA-TDGFormer）の出力をプーリングせずに 4 次元テンソルとして保持し，正則化付き 4 次元 TULCA および厳密な多重線形逆投影と統合することで，アメリカンフットボールのパスプレーにおける戦術的差異要因を非線形クラスタリングに頼らず解明・可視化する手法を提案する．特に，原論文準拠の座標入力型モデル（`Original SA-TDGFormer`）に加え，絶対座標を完全に排除した平行移動不変な戦術関係グラフモデル（`Semantic SA-TDGFormer`）を構築し，精度・ノイズ耐性と戦術的解釈純度の両面から比較検証を行う．さらに，抽出した TULCA 投影行列と線形判別重みを結合した厳密な多重線形逆投影により，各プレーの判別ロジットを「13 名の選手役割 × 16 個の時間フェーズ」の寄与度へと誤差なく分解し，フィールド上の実軌跡と連動して探索できる視覚的分析システムを構築する．

本論文の構成は以下の通りである．第 2 章では提案手法の数理的定式化と，それに基づき実装した視覚的分析システムについて説明する．第 3 章では NFL 公式トラッキングデータを用いた定量評価実験と，ルート概念・カバレッジ偽装および 3×1 Trips 隊形を対象とした分析事例を示す．第 4 章では実験結果に対する考察を行い，第 5 章では結論と今後の課題を述べる．

---

## 2 提案手法

### 2.1 概要

Fig. 1 に提案手法の全体像を示す．本手法は大きく，(a) トラッキングデータの前処理・鏡像正準化および戦術関係グラフの構築，(b) 2 変種の自己教師あり `SA-TDGFormer` による 4 次元特徴テンソル $\mathcal{X} \in \mathbb{R}^{N \times V \times T_s \times D}$ の抽出，(c) トレース比例正則化付き `4D TULCA` による戦術比較次元削減，および (d) 多重線形逆投影による選手役割×時間フェーズの厳密寄与度算出と視覚的分析システムへの統合の 4 段階から構成される．なお，本研究では解釈性と再現性を担保するため，低次元空間上での非線形クラスタリングは一切行わず，ドメイン定義に基づく正解戦術ラベルおよび線形判別軸のみを用いて比較分析を行う．以下，2.2 節から 2.5 節において各段階の詳細を述べる．

```mermaid
flowchart LR
    A["(a) NFL 10Hz トラッキング<br/>方向正規化・T=64補間<br/>Trips鏡像正準化・関係グラフ構築"] --> B1["(b-1) Original SA-TDGFormer<br/>座標(x,y,s) 3ch 入力<br/>80%マスク + EMA + MMP"]
    A --> B2["(b-2) Semantic SA-TDGFormer<br/>関係指標8ch + 動的距離エッジ4ch<br/>75%マスク + EMA + 0.8s先Δ予測"]
    B1 --> C["(c) 4次元特徴テンソル保持<br/>X ∈ R^(N × 14 × 16 × D)<br/>正則化付き 4D TULCA"]
    B2 --> C
    C --> D1["線形PCA / UMAP可視化<br/>(非線形クラスタリング不使用)"]
    C --> D2["(d) 厳密多重線形逆投影<br/>選手役割(13)×時間(16)寄与マップ<br/>& 対話的フィールド可視化"]
```
*Fig. 1: Overview of the proposed visual tactical analysis framework combining self-supervised 4D spatio-temporal representations, 4D TULCA, and exact multilinear spatio-temporal back-projection.*

### 2.2 トラッキングデータの前処理と戦術関係グラフの構築

#### 2.2.1 攻撃方向の正規化と進行度リサンプリング

NFL トラッキングデータではプレーごとに攻撃方向（左向きまたは右向き）やスナップからパス到達までのフレーム長が異なる．そこでまず，左向き攻撃のプレーに対してフィールド中心 $(60.0, 26.65)$（単位：ヤード）周りの $180^\circ$ 回転

$$x' = 120.0 - x, \qquad y' = 53.3 - y \tag{1}$$

を適用し，全プレーを $+x$ 方向（左から右）への攻撃に統一する．この座標系では $+x$ が敵陣エンドゾーン方向，$+y$ が攻撃側から見てフィールド左サイドに対応する．続いて，スナップ時点（$t = 0$）におけるボール座標 $(x_{\text{ball}}(0), y_{\text{ball}}(0))$ を原点 $(0, 0)$ へ平行移動することで，スクリメージライン（LOS）を $x = 0$ に揃える．

次に，スナップからパス到達（`pass_arrived`）または投球瞬間（`pass_forward`）までの実フレーム長 $L_i$ がプレーごとに異なる問題に対処するため，相対進行度 $\xi_t = t / (T - 1) \in [0, 1]$（$T = 64$）に沿って各エンティティの位置座標 $(x, y)$ と速さ $s$ を線形補間する．補間後の座標には空間的な角度と距離比を歪めない等方二乗平均平方根（RMS）スケール $\sigma_{xy}$ による正規化を，速さ $s$ には平均 $\mu_s$・標準偏差 $\sigma_s$ による標準化を適用する．

#### 2.2.2 選手ノード整列と非対称隊形の鏡像正準化

アメリカンフットボールのパスカバー局面に関与する主要エンティティとして，ボール（ノード `0`），クォーターバック（QB，ノード `1`），攻撃スキルポジション選手 5 名（`Off_1..Off_5`，ノード `2..6`），および守備バックセブン選手 7 名（`Def_1..Def_7`，ノード `7..13`）の計 $V = 14$ ノードを定義する．基本整列では，スナップ時点の $y$ 座標昇順（右サイド $-y$ から左サイド $+y$ の順）に攻撃 5 名および守備 7 名をそれぞれ決定論的に割り当てる．

さらに，片側に 3 名のレシーバーを配置し反対側に単独レシーバー（Solo-X）を配置する非対称隊形 `3×1 Trips` を単独で精密分析する場合には，左右鏡像配置の違いを完全に除去する **Trips-Left 鏡像正準化** を導入する．具体的には，スナップ時点で QB より右サイド（$y < y_{\text{QB}} - 1.0\text{ yd}$）に位置する攻撃レシーバー数が左サイドより多いプレーに対し，全フレーム・全 14 ノードにわたって $y \leftarrow -y$ の鏡像反転を施すと同時に，`Off_1..Off_5`（`2..6`）および `Def_1..Def_7`（`7..13`）のスロット順序を逆転させる．この操作により，すべての `3×1 Trips` プレーにおいて，ノード `2` が弱側単独 WR（`Solo_X`, $100\%$ が $y < 0$），ノード `3` がバックフィールド（`RB_Back`），ノード `4, 5, 6` が強側 Trips 3 レシーバー（内側から `Trips_3_In`, `Trips_2_Mid`, `Trips_1_Out`, $100\%$ が $y > 0$）へと一意に対応する．

#### 2.2.3 平行移動不変な戦術関係特徴量と動的距離エッジ

座標入力モデルに加え，フィールド上の絶対位置平行移動に対して数理的に完全不変な表現を獲得するため，絶対座標 $(x, y)$ を一切含まない 8 チャネルの戦術関係特徴量 $\mathbf{x}_{\text{rel}}(t, v) \in \mathbb{R}^8$ と 4 チャネルの動的距離エッジ $\mathcal{E}_{\text{sem}} \in \mathbb{R}^{4 \times T_s \times V \times V}$（$T_s = 16$ は 4 フレーム単位の時間フェーズ）を構築する．時刻 $t$ におけるノード $v, u$ 間ユークリッド距離を $d_{vu}(t) = \|\mathbf{p}_v(t) - \mathbf{p}_u(t)\|_2$，敵陣営集合を $\text{Opp}(v)$，味方集合を $\text{Same}(v)$ とすると，8 チャネルのノード特徴は以下で構成される．

1. **空間プレッシャー**: $\sum_{u \in \text{Opp}(v)} \exp(-d_{vu}(t)^2 / (2 \cdot 4.5^2))$
2. **最近傍敵クッション距離**: $\min_{u \in \text{Opp}(v)} d_{vu}(t) / 15.0$
3. **敵接近速度**: 直前フレームからの最近傍敵距離の減少量 $d_{v,\min}^{\text{opp}}(t-1) - d_{v,\min}^{\text{opp}}(t)$
4. **パスコース遮蔽度**: QB と各レシーバーを結ぶ線分に対する守備選手の垂線距離に基づくガウス遮蔽量（幅 $2.5\text{ yd}$）
5. **対 QB 相対距離**: $d_{v,1}(t) / 20.0$
6. **対ボール相対距離**: $d_{v,0}(t) / 20.0$
7. **ボール方向速度射影**: ボール方向単位ベクトルへの速度内積成分
8. **最近傍味方スペーシング**: $\min_{u \in \text{Same}(v)} d_{vu}(t) / 15.0$

また，4 フレーム平均したフェーズ $\tau \in \{1, \dots, 16\}$ ごとに，(0) 同陣営距離親和度（$\sigma = 8\text{ yd}$），(1) 敵陣営カバー親和度（$\sigma = 6\text{ yd}$），(2) 敵陣営接近速度相互作用（$\sigma = 10\text{ yd}$），(3) ボール近接親和度（$\sigma = 10\text{ yd}$）の 4 チャネル動的距離エッジを行正規化付きガウスカーネルにより算出する．

### 2.3 自己教師あり時空間学習による 4 次元特徴テンソルの構築

#### 2.3.1 SA-TDGFormer の 2 変種構成

本研究では，戦術ラベルや勝敗ラベルを一切用いずに時空間相互作用を抽出する自己教師ありバックボーンとして，特性の異なる 2 変種の `SA-TDGFormer` を構築する．両モデルとも，局所的なグラフ構造とマルチスケール時間畳み込みを担う `Gnet` ストリームと，大域的な時空間 Attention を担う `Tnet` ストリームの 2 ストリーム構造を持つ．

- **`Original SA-TDGFormer`（`Direct D = 512`）**: 正規化された座標・速度系列 $(x, y, s) \in \mathbb{R}^{3 \times 64 \times 14}$ を入力とする．`Gnet` は適応的グラフ畳み込み（AGCN）と 4 分岐マルチスケール時間畳み込み（TDCN）を 6 層積層して $(256, 16, 14)$ 特徴を出力し，`Tnet` は 4 フレームパッチ化後に空間・時間分離型 Transformer を 4 層適用する．2 ストリーム出力を結合することで，1 プレーあたり $(V, T_s, D) = (14, 16, 512)$ の高次元特徴を得る．
- **`Semantic SA-TDGFormer`（`D = 32`）**: 2.2.3 項で定義した平行移動不変な関係特徴 $\mathbf{x}_{\text{rel}} \in \mathbb{R}^{8 \times 64 \times 14}$ と動的距離エッジ $\mathcal{E}_{\text{sem}}$ のみを入力とする．`Gnet` では学習可能ゲート付き動的距離 GCN を用い，`Tnet` では動的距離エッジを空間 Self-Attention の加法バイアスとして直接注入する `EdgeBiasedTnet` を採用する．さらに，両ストリーム出力を `1×1` 畳み込みと `LayerNorm` からなるボトルネック層（`semantic_neck`）へ通すことで，特徴次元を $1/16$ に凝縮した $(14, 16, 32)$ の軽量・高純度テンソルを得る．

#### 2.3.2 時空間マスク付き自己教師あり学習と 4 次元テンソル保持

モデルが単なる局所座標やボール飛距離のコピーに退化するのを防ぐため，`Gnet` には弱拡張ビューを，`Tnet` には強拡張および高率の時空間マスク（`Original` で $80\%$，`Semantic` で $75\%$ の Tube/Block 混合マスク）を施したビューを入力し，以下の 3 項統合損失を最小化する．

$$\mathcal{L}_{\text{SSL}} = \lambda_{\text{con}}\,\mathcal{L}_{\text{InfoNCE}} + \lambda_{\text{distill}}(e)\,\mathcal{L}_{\text{EMA}} + \lambda_{\text{pred}}\,\mathcal{L}_{\text{masked}} \tag{2}$$

ここで，$\mathcal{L}_{\text{InfoNCE}}$ は `Gnet` と `Tnet` の大域表現間の対称対照損失，$\mathcal{L}_{\text{EMA}}$ は指数移動平均（EMA）で更新される教師 `Gnet_ema` から生徒 `Tnet` への非対称自己蒸留損失である．第 3 項 $\mathcal{L}_{\text{masked}}$ はマスク領域の時空間文脈復元損失であり，`Original` では 1 フレーム先の運動差分予測（MMP），`Semantic` では現在フェーズおよび 2 フェーズ（$0.8$ 秒）先の戦術関係変化量 $\Delta \bar{\mathbf{x}}_{t16}$ の同時予測を行う．

学習完了後，本研究では Global Average Pooling による平坦化を行わず，$N$ プレーすべてについて選手役割軸 $V = 14$・時間フェーズ軸 $T_s = 16$・特徴軸 $D$ を完全に保持した **4 次元特徴テンソル** $\mathcal{X} \in \mathbb{R}^{N \times 14 \times 16 \times D}$ を構築し，次節の比較分析へ直接入力する．

### 2.4 TULCA を用いた戦術比較分析と時空間逆投影

#### 2.4.1 TULCA の概要と 4 次元テンソルへの適用

抽出された 4 次元特徴テンソル $\mathcal{X} \in \mathbb{R}^{N \times V \times T_s \times D}$ に対し，比較対象とする戦術ラベルや成否クラス（クラス数 $C$）の識別性を高めつつ多重線形構造を保持した次元削減を行うため，TULCA [14] を適用する．基準軸であるプレー軸（モード 0，要素数 $N$）を保持し，訓練データ上でモード 0 ごとの標準化を施したテンソルに対し，選手役割軸（$n = 1$）・時間フェーズ軸（$n = 2$）・特徴軸（$n = 3$）のそれぞれに対応する直交投影行列 $\mathbf{M}_1 \in \mathbb{R}^{V \times K'_1}$，$\mathbf{M}_2 \in \mathbb{R}^{T_s \times K'_2}$，$\mathbf{M}_3 \in \mathbb{R}^{D \times K'_3}$ を以下の最適化問題により求める．

$$\mathbf{M}_n = \operatorname*{argmax}_{\mathbf{M}_n^\top \mathbf{M}_n = \mathbf{I}_{K'_n}} \frac{\operatorname{tr}\!\left(\mathbf{M}_n^\top \mathbf{C}_a^{(n)} \mathbf{M}_n\right)}{\operatorname{tr}\!\left(\mathbf{M}_n^\top \mathbf{C}_b^{(n)} \mathbf{M}_n\right)} \qquad (n \in \{1, 2, 3\}) \tag{3}$$

ここで，分子の共分散行列 $\mathbf{C}_a^{(n)}$ および分母の共分散行列 $\mathbf{C}_b^{(n)}$ は，クラス $j \in \{1, \dots, C\}$ のモード $n$ 展開におけるクラス内分散行列 $\mathbf{C}_{\text{wi}, j}^{(n)}$ とクラス間分散行列 $\mathbf{C}_{\text{bw}, j}^{(n)}$ を用いて次式で定義される．

$$\mathbf{C}_a^{(n)} = \sum_{j=1}^{C} w_{\text{tg}, j}\,\mathbf{C}_{\text{wi}, j}^{(n)} + \sum_{j=1}^{C} w_{\text{bw}, j}\,\mathbf{C}_{\text{bw}, j}^{(n)} + \gamma_a \mathbf{I}_{K_n} \tag{4}$$

$$\mathbf{C}_b^{(n)} = \sum_{j=1}^{C} w_{\text{bg}, j}\,\mathbf{C}_{\text{wi}, j}^{(n)} + \gamma_b \mathbf{I}_{K_n} \tag{5}$$

重みパラメータ $(w_{\text{tg}, j}, w_{\text{bw}, j}, w_{\text{bg}, j})$ はそれぞれ対象クラス内分散の保持，クラス間分離の強調，背景クラス内分散の抑制を制御する．また，高次元特徴軸（特に $D = 512$）や小標本戦術コホートでの過剰適合を防ぐため，本研究ではテンソル要素数に比例する適応的トレース正則化 $\gamma_b = 0.30 \cdot \operatorname{size}(\mathcal{X}_{\text{tr}}) / \max(V, T_s, D)$，$\gamma_a = 10^{-3}\gamma_b$ を導入した．算出された投影行列を元の 4 次元テンソルへモード積で作用させることで，圧縮された低次元コアテンソル $\mathcal{Z} \in \mathbb{R}^{N \times K'_1 \times K'_2 \times K'_3}$（本研究では各軸最大 $4$ 次元）を得る．

$$\mathcal{Z} = \mathcal{X} \times_2 \mathbf{M}_1^\top \times_3 \mathbf{M}_2^\top \times_4 \mathbf{M}_3^\top \tag{6}$$

#### 2.4.2 低次元特徴テンソルの 2 次元可視化

得られたコアテンソル $\mathcal{Z}$ をプレー軸方向に展開した行列 $\mathbf{F} \in \mathbb{R}^{N \times (K'_1 K'_2 K'_3)}$ に対し，全体の線形分離構造を忠実に観察するための主成分分析（線形 `PCA-2D`）および局所・大域の多様体構造を俯瞰するためのユークリッド距離 `UMAP` [16]（`Post-TULCA Euclidean UMAP`）を適用し，2 次元平面上の点群として可視化する．

ここで重要な設計方針として，本研究では 2 次元埋め込み空間上での非線形クラスタリング（K-means 法や階層クラスタリング等）を実験・分析に一切用いない．非線形多様体上で形成されたクラスタ境界は近傍パラメータへの依存性が高く，後段の要因解釈に非線形な歪みを持ち込むためである．代わりに，守備崩壊の有無，有効捕球（$\text{EPA} > 0$）対罠捕球（パス成功かつ $\text{EPA} \le 0$），カバレッジ偽装区分といった客観的な正解戦術ラベル，ならびに次項で定義する純線形判別スコアの四分位区分（`Q1〜Q4`）のみを用いて構造を評価する．

#### 2.4.3 多重線形逆投影による選手役割・時間フェーズごとの厳密寄与度算出

TULCA によって抽出されたコア特徴ベクトル $\mathbf{f}_i \in \mathbb{R}^{K'_1 K'_2 K'_3}$（プレー $i$ のコアテンソル $\mathcal{Z}_i$ のベクトル化）に対し，L2 正則化付き線形ロジスティック回帰分類器を学習すると，クラス判別ロジット $g_i$ は重みテンソル $\mathcal{W}_{\text{core}} \in \mathbb{R}^{K'_1 \times K'_2 \times K'_3}$ と切片 $b$ を用いて $g_i - b = \langle \mathcal{W}_{\text{core}}, \mathcal{Z}_i \rangle$ と表される．TULCA の変換式 (6) および線形分類器はいずれも多重線形演算であるため，コア空間の重みテンソル $\mathcal{W}_{\text{core}}$ を 3 つの投影行列 $\mathbf{M}_1, \mathbf{M}_2, \mathbf{M}_3$ で元のテンソル空間へ引き戻すことにより，入力空間と同じ形状の結合感度テンソル $\mathcal{G} \in \mathbb{R}^{V \times T_s \times D}$ を閉形式で得ることができる．

$$\mathcal{G}_{v, \tau, d} = \sum_{a=1}^{K'_1}\sum_{b=1}^{K'_2}\sum_{c=1}^{K'_3} (\mathcal{W}_{\text{core}})_{a,b,c}\,(\mathbf{M}_1)_{v,a}\,(\mathbf{M}_2)_{\tau,b}\,(\mathbf{M}_3)_{d,c} \tag{7}$$

この $\mathcal{G}$ と標準化済み特徴テンソル $\widetilde{\mathcal{X}}_i$ の特徴軸 $d$ にわたる内積をとることで，プレー $i$ における選手役割 $v$・時間フェーズ $\tau$ の **厳密時空間寄与度** $S_i(v, \tau)$ を定義する．

$$S_i(v, \tau) = \sum_{d=1}^{D} \widetilde{\mathcal{X}}_{i, v, \tau, d}\,\mathcal{G}_{v, \tau, d} \tag{8}$$

式 (7)・(8) は多重線形性の恒等変形であるため，すべての未知テストプレー $i$ について

$$\sum_{v}\sum_{\tau} S_i(v, \tau) = g_i - b \tag{9}$$

が機械精度（倍精度浮動小数点誤差 $< 10^{-13}$）で厳密に成立する．なお，ボール自体の飛距離による結果ショートカットを排除して選手間の因果的行動のみを帰属させる場合には，ノード `0`（Ball）を除いた 13 名の選手サブテンソル（$V_{\text{causal}} = 13$）上で TULCA および式 (7)・(8) を計算する．これにより，$S_i(v, \tau) > 0$ はその時間帯のその選手の動きが守備崩壊（または対象クラス）方向へ判別スコアを押し上げた量，$S_i(v, \tau) < 0$ は守備阻止方向へ押し下げた量として，加法的に完全な解釈が可能となる．また，クラス間の平均差分マップ $\Delta S(v, \tau) = \mathbb{E}_{y_i=1}[S_i(v, \tau)] - \mathbb{E}_{y_i=0}[S_i(v, \tau)]$ により，特定のルート概念や隊形において勝敗を分ける決定的な選手役割と時間帯を定量化できる．

### 2.5 視覚的分析システムの実装

提案手法に基づき，研究全体の比較検証を行う統合システムおよび `3×1 Trips` 隊形に特化したスタンドアロン視覚的分析システムを Web アプリケーションとして実装した．バックエンドは Python および FastAPI，フロントエンドは外部ネットワークに依存しない HTML5 Canvas / SVG で構築しており，以下の 4 つの連動ビューと右固定のフィールドインスペクタから構成される．

1. **鏡像バイアス検証・交差検証ベンチマークビュー**: 生座標の元向き配置と正準化配置の 2 次元分布を並列比較するとともに，Clean・平行移動シフト・位置ジッターの各条件下での 5-Fold 交差検証スコアをタスク別に対話比較する．
2. **TULCA 潜在空間・線形スコア分析ビュー**: 純線形 `PCA-2D` 射影と可視化用 `Post-TULCA UMAP` を切り替えながら，正解アウトカム（守備崩壊・有効捕球・罠捕球・パス不成功），線形判別スコア四分位（`Q1〜Q4`），ターゲットサイド，カバレッジ偽装ごとにプレー分布と集計指標を確認する．
3. **13×16 厳密時空間寄与マップ & ルート×守備相性ビュー**: 式 (8) に基づく 13 選手役割 × 16 時間フェーズの差分寄与ヒートマップ $\Delta S(v, \tau)$ と，6 ルート概念 × 4 カバレッジ偽装（または 4 守備シェル）の EPA・崩壊率マトリクスを表示する．ヒートマップ上の任意の `(役割, 時間フェーズ)` セルを選択すると，その瞬間が最も強く寄与した代表プレー群が即座に抽出される．
4. **1:1 NFL フィールドリプレイ & 個別プレー寄与ドック**: 任意の散布図・表・ヒートマップから選択されたプレーについて，64 フレームの選手・ボール移動軌跡アニメーション（`Trips-Left` 正準向き／元フィールド向きの切替対応）と個別プレーの `13×16` 寄与ヒートマップを連動表示する．ヒートマップのセルをクリックすると該当フレームへジャンプし，決定的な働きをした選手の該当 4 フレーム区間（0.4 秒間）の軌跡がフィールド上に強調描画される．

---

## 3 実験

本章では，NFL 公式トラッキングデータに提案手法を適用し，その有効性を定量評価と視覚的分析事例の両面から検証する．3.1 節で使用データと評価プロトコルを述べ，3.2 節でアブレーションおよび識別性能・ノイズ耐性の定量比較を示し，3.3 節で具体的な戦術分析事例を示す．

### 3.1 使用データと評価設定

実験には，NFL Big Data Bowl 2021 で公開された 2018 年 NFL レギュラーシーズンの公式 10 Hz トラッキングデータおよびプレーメタデータを使用した．パスラッシュ人数の違い（ブリッツの有無）による守備カバー人数の交絡を厳密に排除するため，パスラッシャー 4 名以下（守備バックセブン 7 名全員がパスカバーに残留）のショットガン展開パス **`N = 2,492` プレー** を統一母集団として抽出した．主たる比較ラベルである「守備崩壊（Breakdown）」は，期待得点増分 $\text{EPA} \ge 1.5$ または獲得ヤード $20\text{ yd}$ 以上の爆発的パス成功と定義し，全 `2,492` プレー中 `429` 件（$17.2\%$）が該当する．

さらに，戦術条件を厳密に統制した比較を行うため，公式トラッキングデータに含まれるレシーバー別 `route` タグ（12 種類）をスナップフレームの座標完全一致（ハンガリアン法割当誤差の中央値・95% 点ともに $0.0000\text{ yd}$）で各攻撃ノードへ紐付け，`2,482` プレーを 6 つの公式ルート概念ファミリー（`RC1: Curl/Flat`, `RC2: FourVerts/PostGo`, `RC3: Mesh/Cross`, `RC4: Flood/Sail`, `RC5: Dagger/Dig`, `RC6: Slant/Flat`）に分類した．また，スナップ時点（$t = 0$）の最深守備 2 名の投球瞬間（$t_{\text{thr}}$）における深度維持・回転量から，守備側カバレッジ偽装を `Static_1H`（正直 1-High，`1,197` 件），`Static_2H`（正直 2-High，`531` 件），`Disguise_2H_to_1H`（2-High 偽装から 1-High への回転，`440` 件），`Disguise_1H_to_2H`（1-High 偽装から 2-High への後退，`324` 件）の 4 区分（偽装率 $30.7\%$）に分類した．加えて，単一隊形のみで鏡像正準化と自己教師あり学習を完結させる検証として，非対称隊形 **`3×1 Trips` 単独データセット（`N = 1,143` プレー，うち左 Trips `497` 件・右 Trips `646` 件，守備崩壊 `201` 件）** を構築した．

すべての定量評価は，特徴標準化・`4D TULCA` 投影行列・分類器（クラス重み均衡ロジスティック回帰）の学習をすべて訓練データ内のみで完結させるリークゼロの **5-Fold Stratified Cross-Validation** で統一した．評価指標には `ROC-AUC`，上位 10% スカウティング濃縮度 `Lift@10%`，`MCC`，近傍保存度 `Trustworthiness`（$T_{15}$），戦術過程指標との最大相関 $\max|r_{\text{proc}}|$，ならびにテスト時にランダムな平行移動シフト（$\pm 3\text{ yd}$）および高周波位置ジッターを印加した際の摂動下 `ROC-AUC` を用いた．

### 3.2 定量評価実験

#### 3.2.1 左右鏡像バイアス除去と 4 次元テンソル・マスク学習の有効性検証

まず，生座標テンソルへ直接 UMAP を適用した場合と，提案手法（`4D TULCA` 導入および `Trips-Left` 鏡像正準化）を適用した場合の比較結果を Fig. 2 に示す．代表戦術である `3×1 Trips`（`N = 1,143`）において，元向きの生座標へ直接 UMAP を適用すると，点群は $99.9\%$（`1,142 / 1,143` プレー，左右判別 `AUC = 0.996`，Fisher 比 `80.85`）の精度で単なる「左 Trips 対 右 Trips」の鏡像 2 島に分裂し，守備崩壊に関する分離度は `0.000` となった．これに対し，`4D TULCA` を前段に適用することで左右反転バイアスは `Fisher: 11.93 → 0.007`（$99.9\%$ 除去）へと解消され，未知テストデータの 2 次元分離性能も全 11 戦術平均で `Raw Pre-TULCA`（`OOF RBF-ROC = 0.575`, $T_{15} = 0.809$）から `Original + 4D TULCA`（**`0.676`**, $T_{15} = \mathbf{0.911}$）へと大幅に向上した．

![Fig. 2: Stage-by-stage ablation from Raw Direct UMAP to Post-TULCA Euclidean UMAP across six tactical cohorts.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/umap_fig1_stage_ablation_6tactics.png)
*Fig. 2: Stage-by-stage ablation comparing Raw Direct UMAP, Pre-TULCA UMAP, and Post-TULCA Euclidean UMAP.*

次に，4 次元テンソル構造の保持および時空間マスク付き自己教師あり学習の役割を検証した構造アブレーション結果を Fig. 3 に示す．同一の `Semantic SA-TDGFormer` 特徴を用いた比較において，4 次元テンソルのまま `4D TULCA` で比較した手法（`ROC-AUC = 0.711`, 未知 2D `Fisher = 0.147`）に対し，1 次元ベクトルへ平坦化した PCA（`Fisher = 0.102`, $-30.4\%$）や正則化 LDA（`Fisher = 0.032`, $1/4.64$）は大きく劣化した．また，学習時に時空間マスクを除去した自己符号化モデル（`no_mask_dae_14`）では，識別精度（`0.710`）こそ保たれるものの，抽出軸がボールからの幾何距離（$r = +0.781$）の単純コピーへ退化し，空間プレッシャー（$r = +0.048$）やクッション距離（$r = +0.033$）との戦術的相関が消失する現象が確認された．一方，提案するマスク付き学習では，投球前平均 $2.7$ 秒間のみに制限した `prethrow_14` 条件でも生座標比 $5.74$ 倍の未知分離度を維持し，ボール距離に依存せずパスコース遮蔽度（$r = +0.841$）と空間プレッシャー（$r = +0.736$）を純粋に抽出した．

![Fig. 3: Architecture and masked SSL ablation with emergent tactical correlations.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/fig2_architecture_correlations.png)
*Fig. 3: Ablation study on 4D tensor retention, masked SSL objectives, and emergent correlations with tactical process metrics.*

#### 3.2.2 戦術・ルート統制下および位置ノイズ摂動下の識別性能比較

攻撃隊形・守備シェル別の 11 戦術コホート平均，および公式ルート概念を固定した 10 コホート平均における各モデルの比較結果を Table 1，Fig. 4，および Fig. 5 に示す．

*Table 1: Leak-free 5-fold cross-validation comparison across 11 tactical cohorts (top) and 10 route-controlled cohorts (bottom).*

| 評価設定 / 手法 | `5-Fold ROC-AUC` | `Lift@10%` | `MCC` | `Shift (±3 yd)` | `Shift + Jitter` | `T_15` | `max\|r_proc\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **11 戦術平均**: `Raw (x, y, s)` | 0.658 | 1.97x | 0.200 | 0.581 | 0.573 | 0.856 | 0.336 |
| **11 戦術平均**: `Rule (関係 8ch)` | 0.672 | **2.35x** | 0.201 | **0.672** | 0.527 | — | — |
| **11 戦術平均**: `Semantic (32d)` | 0.661 | 2.10x | 0.197 | **0.661** *(劣化 0)* | 0.586 | **0.898** | **0.575** |
| **11 戦術平均**: `Original (D=512)` | **0.689** | 2.03x | **0.230** | 0.666 | **0.661** | 0.881 | 0.457 |
| **10 ルート固定平均**: `Raw (x, y, s)` | 0.622 | — | — | — | — | — | — |
| **10 ルート固定平均**: `Rule (関係 8ch)` | 0.594 | — | — | — | — | — | — |
| **10 ルート固定平均**: `Semantic (32d)` | **0.646** | — | — | — | — | — | — |
| **10 ルート固定平均**: `Original (D=512)` | 0.640 | — | — | — | — | — | — |

Table 1 より，11 戦術平均では `Original SA-TDGFormer (D=512)` が最高の識別精度（`0.689`）と位置ジッター耐性（`0.661`；手設計 `Rule` は有限差分速度の破綻により `0.527` へ急落）を達成した．一方で `Semantic SA-TDGFormer (32d)` は，特徴次元が $1/16$ でありながら平行移動シフトに対して劣化ゼロの完全不変性を持ち，最高の近傍保存度（$T_{15} = 0.898$）と戦術過程相関（$\max|r_{\text{proc}}| = 0.575$）を示した．さらに，攻撃側のルート概念まで固定した 10 コホート（Fig. 5）では，単純な幾何ルール `Rule` が `0.594` へと機能不全に陥るのに対し，`Semantic (0.646)` および `Original (0.640)` の両自己教師あり表現が一貫して優位に立った（特に `RC1 Curl/Flat` で `Original 0.725` vs `Rule 0.628`，`RC5 Dagger/Dig` で `Semantic 0.653` vs `Rule 0.541`）．

![Fig. 4: Head-to-head comparison and 5-axis profile across 11 tactical cohorts.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/fig1_11tactics_head_to_head_and_5axis.png)
*Fig. 4: Head-to-head 5-fold ROC-AUC comparison across 11 tactical cohorts and 5-axis evaluation profile.*

![Fig. 5: Benchmark across 10 official NFL route-controlled cohorts and 6x4 route-coverage matrix.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/route_fig1_10cohorts_benchmark_and_matchup_matrix.png)
*Fig. 5: Model comparison across 10 official route-controlled cohorts and the 6×4 route-concept by defense-shell efficiency matrix.*

#### 3.2.3 多様な戦術条件横断評価とカバレッジ偽装の回転方向検出

提案手法の適用範囲と境界を明確にするため，守備崩壊以外の 12 種類の戦術識別タスクで横断評価した結果を Fig. 6 に示す．提案する自己教師あり表現は，中深層攻撃（`0.961`），ポケット延長・スクランブル展開（`0.882`），セーフティ回転検出（`0.764`），3rd Down 変換局面（`0.719`），および **有効捕球（$\text{EPA} > 0$）対 罠捕球（パス成功かつ $\text{EPA} \le 0$）の弁別（`0.712`）** を含む 12 条件中 8 条件で `Raw` と `Rule` の双方を上回った．また，厳密な 4 分類カバレッジ偽装の回転方向検出においても，`Original (D=512)` は `2H→1H Robber` 検出で `ROC-AUC = 0.811`（ノイズ摂動下 `0.794` vs `Rule 0.634`），`1H→2H Invert` 検出で `0.794`（摂動下 `0.762` vs `Rule 0.533`）と高い頑健性を示した．対照的に，クリーン環境での単純なパス捕球成否のみは捕球瞬間の 1 次距離で決まるため `Rule (0.753)` が優位であり，多選手の時間的連動が本質となる高次戦術タスクこそが提案手法の有効領域であることが確認された．

![Fig. 6: Grand leaderboard across 12 diverse tactical tasks beyond defensive breakdown.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/beyond_fig1_12conditions_grand_leaderboard.png)
*Fig. 6: 5-fold ROC-AUC leaderboard across 12 tactical tasks averaged over 11 tactical cohorts.*

### 3.3 分析事例

本節では，実装した視覚的分析システムと厳密時空間寄与度 $S_i(v, \tau)$ を用いて，非線形クラスタリングを介さずに具体的な戦術要因を解明した 2 つの分析事例を示す．

#### 3.3.1 事例 1：公式ルート概念統制下の双子ルートペアとカバレッジ偽装分析

第一の事例として，「攻撃側が全く同じルート概念・同じ 5 人のルート構成を選択し，序盤 2 秒間の展開も酷似しているにもかかわらず，なぜ一方は守備崩壊に至り他方は阻止されたのか」を検証した．同一隊形・同一ルート概念に属し，公式ルート構成と序盤軌跡のコサイン類似度が $0.70$ 以上の **双子ルートペア `393` 組**（うち 5 レシーバー全員の公式ルート完全一致 `122` 組，平均類似度 `0.864`）を抽出して対応のある Wilcoxon 検定を行った結果，崩壊側は阻止側に比べ `Air Yards - YTG`（対応効果量 $d = +0.53$）および到達時レシーバー速度（$d = +0.38$）が有意に高く，投球瞬間の対 DB 縦レバレッジ `VLev`（$d = -0.49$；負値はレシーバーが DB の背後へ縦に食い込んでいる状態を表す）が有意に低かった．

Fig. 7 に代表的な双子ペアのフィールド軌跡比較を，Fig. 8 に全 6 ルート概念における `13×16` 時空間寄与マップを示す．例えば同一試合・同一 5 ルート完全一致ペア（Week 17 JAX vs HOU，`3×1 Trips`，類似度 `0.994`）では，投球前フェーズ（`T8〜T10`）でレシーバーが `VLev = -0.9 yd` まで縦にスタックしたプレーが $+22\text{ yd}$（$\text{EPA} = +1.79$）の守備崩壊を引き起こしたのに対し，クッションを残したまま浅い窓へ投球した双子プレーは不成功（$\text{EPA} = -0.30$）に終わっていた．Fig. 8 の厳密寄与マップ（保存則誤差 $< 2 \times 10^{-14}$）からも，ルート概念ごとに決定的な役割と時間帯が明確に分かれており，水平交差系の `RC3 Mesh/Cross` では中盤〜投球前後のクロッサーとボックス守備の相互作用に，深層系の `RC2 FourVerts` では深層レシーバーとセーフティの投球前後フェーズに寄与が集中していることが視覚的に確認できる．また，カバレッジ偽装との掛け合わせでは，`RC2 FourVerts` が両方向の偽装に対して脆弱（$\Delta\text{EPA} = -0.45 \sim -0.39$）である一方，`RC3 Mesh/Cross` は `2H→1H Robber` 回転に対して崩壊率 $+12.3\%$・$\Delta\text{EPA} = +0.35$ と有効に対抗していた．

![Fig. 7: Twin-route matched-pair field trajectory comparisons on a 1:1 NFL field.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/route_fig4_twin_route_field_comparisons.png)
*Fig. 7: 1:1 NFL field comparisons of twin-route matched pairs sharing identical route combinations but diverging in outcome.*

![Fig. 8: Exact multilinear role-by-time attribution heatmaps across the six official NFL route concepts.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/st_attr_fig1_6concepts_role_time_heatmaps.png)
*Fig. 8: Role-by-time exact multilinear attribution maps $\Delta S(v, \tau)$ across the six official route concepts.*

#### 3.3.2 事例 2：3×1 Trips 隊形における鏡像正準化・線形判別軸と役割×時間寄与分析

第二の事例として，現代 NFL で最も代表的な非対称隊形である **`3×1 Trips` のみ（`N = 1,143` プレー）** を抽出し，他隊形のデータを一切混入させずに `Trips-Left (+y)` 鏡像正準化（2.2.2 項）および単独自己教師あり学習を実行した分析結果を Fig. 9〜Fig. 12 および Table 2 に示す．

Fig. 9(A)・(B) に示す通り，`Trips-Left` 鏡像正準化によって生座標 UMAP の左右バイアス（`Side AUC: 0.996 → 0.517`，Fisher 比 `80.85 → 0.005`）は完全に消失し，全 `1,143` プレーが弱側単独 `Solo_X`（平均 $y = -12.23\text{ yd}$），`RB_Back`（平均 $x = -4.44\text{ yd}$），強側 `Trips #3 / #2 / #1`（平均 $y = +6.47, +11.22, +18.56\text{ yd}$）の統一戦術スロットへ整列した．さらに単一隊形・中規模標本（`N = 1,143`）での新規自己教師あり学習では，高容量な `Original (D=512)` が TULCA 段で過適合気味となる（守備崩壊 `AUC = 0.511`）のに対し，軽量ボトルネックを持つ **`Semantic SA-TDGFormer (32d)`** が守備崩壊識別（**`AUC = 0.685`**，シフト＋ジッター摂動下で **`0.694`**），有効捕球対罠捕球弁別（**`0.705`**；正準化前 `0.648` から `+0.057` 向上），および強側対弱側ターゲット識別（`0.964`；正準化前 `0.790` から `+0.174` 向上）のすべてで高い性能を達成した（Fig. 9(C)・(D)）．

![Fig. 9: 3x1 Trips mirror canonicalization ablation and 5-task leak-free CV benchmarks.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/fig1_trips_mirror_ablation_and_cv.png)
*Fig. 9: Mirror canonicalization ablation and 5-task leak-free cross-validation benchmarks strictly on 3×1 Trips plays (`N = 1,143`).*

次に，非線形クラスタリングを一切用いず，`Semantic (32d)` の未知テスト線形判別スコア（OOF ロジット）を昇順に 4 等分した線形四分位区分（`Q1〜Q4`）の統計を Table 2 および Fig. 10(B) に示す．

*Table 2: Monotonic tactical gradient along exact linear TULCA OOF score quartiles on 3×1 Trips (`N = 1,143`, no nonlinear clustering).*

| 線形判別四分位 | プレー数 `N` | 守備崩壊率 `BD%` | パス成功率 `Comp%` | 有効捕球率 `Prod%` | **罠捕球率 `Trap%`** | **平均 `EPA`** | 平均 `Air Yards` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q1`（最低スコア）** | 286 | 6.29% | **76.92%** | 37.06% | **39.86%** | **-0.125** | 4.46 yd |
| **`Q2`** | 285 | 14.04% | 74.39% | 44.56% | 29.82% | -0.009 | 6.99 yd |
| **`Q3`** | 286 | 18.18% | 72.38% | **49.65%** | 22.73% | **+0.249** | 10.64 yd |
| **`Q4`（最高スコア）** | 286 | **31.82%** | 54.20% | 47.90% | **6.29%** | +0.178 | **18.00 yd** |

Table 2 より，クラスタリングを行わず純粋な単一の線形 TULCA 判別軸に沿って並べるだけで，パス成功率が最も高い **`Q1`（成功率 $76.9\%$）の約半分近く（全体の $39.9\%$）が $\text{EPA} \le 0$ の「罠捕球（チェックダウン封じ）」となって平均 $\text{EPA} = -0.125$ に沈む** 一方，パス成功率が低い `Q3`・`Q4` で罠捕球率が $6.3\%$ まで単調減少し正の期待得点を生むという **「パス成功率と攻撃価値 EPA の逆転構造」** が明瞭に抽出された．また Fig. 10(C) のターゲットサイド比較からは，3 名が密集する強側 `Trips_Strong`（`567` 件，平均 $\text{EPA} = +0.139$）や `Backfield`（`285` 件，成功率 $75.4\%$ ながら罠捕球率 $42.8\%$ で $\text{EPA} = -0.238$）に対し，**弱側に孤立した `Backside Solo-X`（`291` 件）が最小の罠捕球率（$15.5\%$）と最高の平均効率（$\text{EPA} = +0.251$；特に `2-High Off` 守備に対して $+0.350$ vs 強側 $+0.021$）** を記録していることが判明した．唯一の例外は `RC3 Mesh/Cross` であり，この概念では強側 Trips からの交差ルート群が $\text{EPA} = +0.496$（対 Solo-X $-0.014$）と圧倒的に機能していた．

![Fig. 10: Ground-truth outcomes, pure linear TULCA OOF score quartiles, and target-side asymmetry in 3x1 Trips.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/fig2_trips3x1_outcomes_linear_and_strong_weak.png)
*Fig. 10: Visualization of ground-truth outcomes, linear TULCA OOF score quartiles (`Q1→Q4`), and target-side EPA asymmetry across defense shells in 3×1 Trips.*

さらに Fig. 11 に `3×1 Trips` 単独でのルート×偽装マトリクスと `13×16` 厳密時空間寄与マップ（保存則最大誤差 **`3.11 × 10^{-15}`**，`AUC = 0.681`）を，Fig. 12 に正準フィールド上の実プレー軌跡ハイライトを示す．Fig. 11(A) より，クイック系の `RC6 Slant/Flat` は `1H→2H` 偽装に対して守備崩壊 `0%`・平均 $\text{EPA} = -0.71$ と完全に封じられる一方，`RC3 Mesh/Cross` は同偽装に対しても $\text{EPA} = +0.49$ を維持していた．また Fig. 11(B) の役割×時間寄与マップでは，投球直前〜投球瞬間（`T10〜T12`）における `RB_Back`（全体寄与シェア $18.9\%$）および `QB`（$13.7\%$），ならびに中央ボックス守備 `Def4_Mid2`（$13.0\%$）・弱側コーナーバック `Def1_SoloCB`（$7.8\%$）・内側スロット `Trips_3_In`（$7.5\%$）に顕著な寄与ピークが現れた．これは，守備側が RB のチェックダウンと強側内側スロットにボックス守備を引き付けられた瞬間に深層・弱側へのパスコースが開くか，逆に QB が圧迫されて浅い RB へ逃げる（罠捕球）かが，`T10〜T12` の約 $1.2$ 秒間で決定づけられていることを示しており，Fig. 12 の個別プレー上の強調区間とも一貫して整合した．

![Fig. 11: Route x Coverage Disguise matrix and exact 13x16 spatio-temporal attribution in 3x1 Trips.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/fig3_trips3x1_route_disguise_and_role_time_attr.png)
*Fig. 11: (A) 6 Routes × 4 Coverage Disguise efficiency matrix and (B) exact 13×16 role-by-time attribution map (`Max Err = 3.1e-15`) in 3×1 Trips.*

![Fig. 12: Six canonical Trips-Left field archetypes with decisive (player, phase) trajectory highlights.](/home/riku/.gemini/antigravity/brain/f52d272f-82c9-46fd-af41-576b6132ba47/fig4_trips3x1_field_archetypes_trips_left.png)
*Fig. 12: Canonical Trips-Left (`+y`) 1:1 field diagrams highlighting the top-2 decisive `(Player, Time Phase)` trajectory segments for representative breakdown and stop/trap plays.*

---

## 4 考察

定量評価実験および 2 つの分析事例を通じて，自己教師あり 4 次元特徴テンソルと `4D TULCA`・厳密多重線形逆投影を統合した提案手法の有効性と理論的性質が明らかになった．

第一に，表現学習とテンソル構造保持の観点からは，「時空間マスク付き自己教師あり学習」と「4 次元テンソル構造の非平坦化保持」の双方が解釈性と汎化性能の鍵を握っていることが確認された．マスクなしの自己符号化器が識別精度を保ったままボール距離の単純コピーへ退化した結果（3.2.1 項）は，分類スコアのみを基準に学習目標を簡略化すると戦術的解釈性が失われることを示している．高率の時空間マスクと未来変化予測を課すことで初めて，モデルは局所座標の記憶ではなくパスコース遮蔽度や空間プレッシャーといった多選手間の関係構造を獲得する．また，同一特徴を平坦化した LDA が未知分離度で $1/4.64$ に劣化した事実および `3×1 Trips` 単独学習（`N = 1,143`）において軽量な `Semantic (32d)` が高次元な `Original (D=512)` を大きく上回った事実は，サンプル数が限られる戦術部分集合の分析において，モード構造の保持と関係グラフボトルネックが強力な構造的正則化として機能することを裏付けている．

第二に，2 変種の自己教師ありモデルの特性比較からは，分析目的に応じた明確な使い分け指針が得られた．全体母集団（`N = 2,492`）のように十分なサンプル数が確保され，かつ計測ジッターやスナップ後のセーフティ偽装回転（`ROC-AUC = 0.811 / 0.794`）のように絶対的なフィールド深度変化が手掛かりとなる課題では，`Original SA-TDGFormer (Direct D=512)` が最も高い識別力と頑健性を発揮する．一方，単一隊形（`3×1 Trips`）や特定ルート概念への絞り込みによって標本数が中〜小規模となる場合や，座標平行移動への完全不変性および「どの役割・どの時間帯のどの関係指標が効いたか」という高い説明純度が求められる場合には，`Semantic SA-TDGFormer (32d)` が最適である．特に非対称隊形において `Trips-Left` 鏡像正準化を併用することで，モデルと TULCA の双方から左右反転の交絡が取り除かれ，戦術役割ごとの寄与解釈が飛躍的に明瞭化されることを確認した．

第三に，アメリカンフットボール戦術分析の観点からは，非線形クラスタリングを一切介さずとも，単一の線形 TULCA 判別軸（`Q1〜Q4`）と厳密逆投影のみから実戦的示唆に富む知見が導出された．具体的には，高パス成功率ながら負の EPA に陥る「罠捕球」の単調勾配（`Q1: 39.9% → Q4: 6.3%`），双子ルートペアにおける投球前縦レバレッジ `VLev < 0`（縦スタック）の決定的役割，ならびに `3×1 Trips` において守備の注意が強側 3 レシーバーへ偏る裏を突く弱側単独 `Solo-X` の高い得点効率（特に `2-High Off` に対する優位性）と `T10〜T12` における `RB_Back`・ボックス守備の駆け引きは，現代 NFL のパス戦術理論とも高い整合性を持つ．これらの要因を数理的な保存則（式 (9)）のもとでフィールド上の `0.4` 秒単位の選手軌跡へ直接帰属できる点は，従来のブラックボックス予測モデルやクラスタ平均比較にはない本研究固有の利点である．

---

## 5 結論

本研究では，アメリカンフットボールのトラッキングデータを対象に，自己教師あり時空間表現学習（`Original` および `Semantic SA-TDGFormer`）の出力を平坦化せずに 4 次元テンソルとして保持し，正則化付き `4D TULCA` と厳密な多重線形時空間逆投影に統合する視覚的戦術要因分析手法および対話的分析システムを提案した．

2018 年 NFL 公式トラッキングデータの非ブリッツ展開パス `2,492` プレーおよび `3×1 Trips` 隊形 `1,143` プレーを用いた検証の結果，提案手法は生座標の次元削減で生じる左右鏡像バイアスを解消し，平坦化手法や手設計の幾何ルールを上回る識別性能・位置ノイズ耐性・戦術過程相関を達成した．また，非線形クラスタリングを用いない純線形判別軸と保存則誤差 $< 10^{-13}$ の厳密逆投影マップにより，同一ルート概念内の成否要因，カバレッジ偽装との相性，および勝敗を分けた選手役割と時間帯をフィールド上の実軌跡と結び付けて直感的に解明できることを確認した．

今後の課題として，以下の 3 点が挙げられる．

第一に，分析対象プレーと複数シーズンへの拡張である．本研究ではパスカバー構造の交絡を排除するため単一シーズンの非ブリッツ展開パスに統制したが，今後はブリッツを含むラッシュ局面やプレイアクション，さらには複数シーズンのトラッキングデータを統合することで，パスラッシュの圧力とカバレッジ回転の連動を含めた包括的な戦術分析へと発展させることが期待される．

第二に，細分化された戦術セルにおける統計的検出力と確率較正の向上である．ルート概念とカバレッジ偽装を掛け合わせた 24 区分など小標本領域では，ランキング識別力（`ROC-AUC`）が維持されても確率較正や単セル検定の検出力に限界が生じるため，複数シーズン統合や温度スケーリング等の事後較正手法の導入が有効であると考えられる．

第三に，視覚的分析システムにおける専門家評価の実施である．今後は実際のアメリカンフットボール指導者やアナリストによるユーザスタディを通じて，提示される `13×16` 寄与マップおよびフィールドハイライトの実務的な意思決定支援効果を検証していく予定である．

---

## 参考文献

[1] Stephanie A. Kovalchik. Player tracking data in sports. *Annual Review of Statistics and Its Application*, Vol. 10, pp. 677–697, 2023.  
[2] Joachim Gudmundsson and Michael Horton. Spatio-temporal analysis of team sports. *ACM Computing Surveys*, Vol. 50, No. 2, pp. 1–34, 2017.  
[3] Michael Lopez, Thompson Bliss, Ally Blake, Andrew Patton, and Jonathan McWilliams. NFL Big Data Bowl 2021. Kaggle Competition Dataset, 2020.  
[4] Patrick Lucey, Alina Bialkowski, Mathew Monfort, Peter Carr, and Iain Matthews. Quality vs quantity: Improved shot prediction in soccer using strategic features from spatiotemporal data. In *Proceedings of the MIT Sloan Sports Analytics Conference*, pp. 1–9, 2014.  
[5] Tamara G. Kolda and Brett W. Bader. Tensor decompositions and applications. *SIAM Review*, Vol. 51, No. 3, pp. 455–500, 2009.  
[6] Andrzej Cichocki, Danilo Mandic, Lieven De Lathauwer, Guoxu Zhou, Qibin Zhao, Cesar Caiafa, and Huy Anh Phan. Tensor decompositions for signal processing applications: From two-way to multiway component analysis. *IEEE Signal Processing Magazine*, Vol. 32, No. 2, pp. 145–163, 2015.  
[7] Yisong Yue, Patrick Lucey, Peter Carr, Alina Bialkowski, and Iain Matthews. Learning fine-grained spatial models for dynamic sports play prediction. In *Proceedings of the 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 1771–1780, 2014.  
[8] Hoang M. Le, Peter Carr, Yisong Yue, and Patrick Lucey. Data-driven ghosting using deep imitation learning. In *Proceedings of the MIT Sloan Sports Analytics Conference*, 2017.  
[9] Ronald Yurko, Francesca Matano, Lee F. Richardson, Nicholas Granered, Taylor Pospisil, Konstantinos Pelechrinis, and Samuel L. Ventura. Going deep: Models for continuous-time within-play valuation of game outcomes in American football with tracking data. *Journal of Quantitative Analysis in Sports*, Vol. 16, No. 2, pp. 163–182, 2020.  
[10] Sijie Yan, Yuanjun Xiong, and Dahua Lin. Spatial temporal graph convolutional networks for skeleton-based action recognition. In *Proceedings of the AAAI Conference on Artificial Intelligence*, Vol. 32, No. 1, pp. 7444–7452, 2018.  
[11] Evangelos E. Papalexakis and Konstantinos Pelechrinis. tHoops: A multi-aspect analytical framework for spatio-temporal basketball data. In *Proceedings of the 27th ACM International Conference on Information and Knowledge Management (CIKM)*, pp. 2223–2232, 2018.  
[12] J. Douglas Carroll and Jih-Jie Chang. Analysis of individual differences in multidimensional scaling via an N-way generalization of “Eckart-Young” decomposition. *Psychometrika*, Vol. 35, No. 3, pp. 283–319, 1970.  
[13] Takanori Fujiwara, Xinhai Wei, Jian Zhao, and Kwan-Liu Ma. Interactive dimensionality reduction for comparative analysis. *IEEE Transactions on Visualization and Computer Graphics*, Vol. 28, No. 1, pp. 758–768, 2021.  
[14] Naoki Okami, Kazuki Miyake, Naohisa Sakamoto, Jorji Nonaka, and Takanori Fujiwara. Visual analytics using tensor unified linear comparative analysis. *IEEE Transactions on Visualization and Computer Graphics*, Vol. 32, No. 1, pp. 79–89, 2026.  
[15] Yu Fu and John Stasko. HoopInSight: Analyzing and comparing basketball shooting performance through visualization. *IEEE Transactions on Visualization and Computer Graphics*, Vol. 30, No. 1, pp. 858–868, 2024.  
[16] Leland McInnes, John Healy, Nathaniel Saul, and Lukas Großberger. UMAP: Uniform manifold approximation and projection. *Journal of Open Source Software*, Vol. 3, No. 29, p. 861, 2018.  

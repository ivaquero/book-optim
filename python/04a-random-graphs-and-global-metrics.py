import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import networkx as nx

    return (nx,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 随机图与全网分析

    由《随机图》与《全网分析》两章整合。前者建立随机图模型（ER、WS、BA）与最短路径，后者把视角升到整张图的组件、密度、路径与互惠性。
    网络科学的多数结论都是概率结论：在一个由随机规则生成的图上，某个量（连通性、度、路径长度）以多大概率落在什么范围。本章把前面几章的分布工具用到图上，并给出三类经典随机图模型。
    # 图与网络
    !!! note "定义"
        图$G = (V, E)$由顶点集$V$（$|V| = n$）与边集$E \subseteq \binom{V}{2}$构成——$E$的每个元素是$V$的一个二元子集，故$|E| \le \binom{n}{2}$（记$|E| = m$）。若边有方向则为有向图（digraph），此时$E \subseteq V \times V$，允许$(v, v)$为自环。若同一对顶点间可有多条边，则称为多重图（multigraph）。
    顶点的度（degree）记作$\text{deg}(v)$，等于与$v$关联的边数；有向图区分入度与出度$d_{\text{in}}(v)$、$d_{\text{out}}(v)$，恒有
    $\sum_v d_{\text{in}}(v) = \sum_v d_{\text{out}}(v) = m, \quad \sum_v \text{deg}(v) = 2 m.$
    握手引理说明奇度顶点的个数必为偶数。图也可写成邻接矩阵$\boldsymbol{A}$为$0$-$1$矩阵，尺寸$n \times n$，其中$A_{i j} = 1$当且仅当$(i, j) \in E$；无向图的$\boldsymbol{A}$对称，且$\boldsymbol{A}$的元素平方和等于$2 m$。
    """)
    return


@app.cell
def _(nx):


    _g = nx.krackhardt_kite_graph()        # 10 节点、18 边的示例图
    _g.number_of_nodes(), _g.number_of_edges()
    dict(_g.degree())                      # 各顶点度数
    nx.to_numpy_array(_g)                  # 邻接矩阵
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Erdős–Rényi 随机图
    !!! note "定义：ER 模型 $G(n, p)$"
        固定$n$与$p \in [0, 1]$，对$\binom{n}{2}$个顶点对各自独立地以概率$p$连边，所得随机图记作$G(n, p)$。
    边数$|E|$是$\binom{n}{2}$个独立 Bernoulli 试验之和，故由二项分布
    $$
    |E| \sim \text{Bin}(\binom{n}{2}, p), \quad \mathbb{E}[|E|] = p \binom{n}{2}.
    $$
    另一种等价的写法是先固定边数：从所有$\binom{n}{2}$条可能边中随机取$M$条，记作$G(n, M)$。两者在$p = 2 M / [n (n - 1)]$附近可以互换：$G(n, p)$在给定边数的条件下恰好就是均匀模型$G(n, M)$，而边数$|E|$集中在均值$p \binom{n}{2}$附近，靠的是大数定律。
    !!! example "例"
        取$n = 100$、$p = 0.02$，估计$G(n, p)$的平均边数与平均孤立顶点数；并与连通阈值$p^* = \ln n / n$比较。
        **解**：$\mathbb{E}[|E|] = p \binom{100}{2} = 0.02 \times 4950 = 99$；孤立概率为$(1 - p)^{99}$，故$\mathbb{E}[N_0] = 100 \times 0.98^{99} \approx 13.5$。而$p^* = \ln 100 / 100 \approx 0.046 > 0.02$，因此典型的此类图仍有十余个孤点，远未连通。
    ![$G(n, p)$示例（$n = 10$、$p = 0.3$）：本例中顶点 4 仍是孤点，多数顶点对尚未相连。](../images/graphs/graphs_random_graph.png)
    ![$G(n, M)$示例（$n = 10$、$M = 15$，顶点按圆形布局摆放）：边数固定，形态与$G(n, p)$同类。](../images/graphs/graphs_random_nm.png)
    ## 度分布与 Poisson 极限
    固定顶点$v$，它的度是其余$n - 1$个顶点各自连边与否之和，因此精确服从二项分布，而非 Poisson 分布：
    $P(\text{deg}(v) = k) = \binom{n - 1}{k} p^k (1 - p)^{n - 1 - k}, \quad \mathbb{E}[\text{deg}(v)] = (n - 1) p.$
    当$n \to \infty$且平均度$(n - 1) p \to \lambda$保持有限时，由 Poisson 极限定理
    $\text{deg}(v) \to ^{\text{d}} \text{Pois}(\lambda ).$
    需要强调，Poisson 形态是「每对顶点独立连边」这一假设的产物，它说明 ER 图不可能自发产生少数高度数的枢纽节点；而多数真实网络恰恰不服从 Poisson 分布——社交、生物与技术网络的度分布常呈重尾乃至幂律（见本章末节与【中心度】）。Poisson 因此更适合充当「无结构、无反馈」的对照组，而不是真实网络的默认形状。
    ![G(n, p)的经验度分布与 Poisson 极限：$n = 2000$、$\lambda = 4$。](../images/network/network_er_degree.png)
    读图提示：柱为$n = 2000$的经验度分布，曲线为均值$\lambda = 4$的 Poisson 极限；两者在峰位与衰减上几乎重合——度是大量独立 Bernoulli 试验之和。
    ## 连通性与阈值
    令$N_0$为孤立顶点数。每个顶点孤立当且仅当它与其余$n-1$个点均无边，故
    $\mathbb{E}[N_0] = n (1 - p)^{n - 1} \approx n e^{-n p}.$
    取$p = (\ln n + c) / n$，则$\mathbb{E}[N_0] \to e^{-c}$。更精细的结果给出连通概率的极限分布
    $P[G(n, p)\text{ 连通}] \longrightarrow e^{-e^{-c}}, \quad p = (\ln n + c) / n,$
    即$n \to \infty$时存在宽度仅$\sim 1/n$的锐利相变窗口，中心在$p^* = (\ln n)/n$。经验曲线与理论阈值吻合：
    ![连通频率随$p$的S形曲线，虚线为$p^* = \ln n / n$。](../images/graphs/graphs_connectivity.png)
    同一个窗口里，最大连通块（巨连通团，giant component）从零膨胀到吞并全图。用深度优先搜索（遍历思路见最短路径）统计各连通块的规模可得：
    ![连通块规模分布：$p$略高于阈值时出现单一巨连通块。](../images/graphs/graphs_cluster_size.png)
    # 最短路径
    无向图中两顶点的测地距离$d(u,v)$是最短路径的边数，不可达时记为$\infty$。BFS 逐层扩展即可在$O(n + m)$内求出单源全部距离：
    ![从一个源点出发按跳数分层的可达集。](../images/graphs/graphs_bfs_reach.png)
    ![全源最短路径距离矩阵：行、列同为顶点，颜色表示跳数。](../images/graphs/graphs_path_matrix.png)
    带权图（社交强度、路网里程）需要 Dijkstra 算法：维护已定标集合，每次取当前距离最小的顶点松弛其邻边，复杂度$O((n + m) \log n)$，比逐跳 BFS 慢但可处理正权边。
    ![Dijkstra 的分层结果：颜色表示从源点累计的最短距离。](../images/graphs/graphs_dijkstra.png)
    """)
    return


@app.cell
def _():
    from heapq import heappush as _heappush, heappop as _heappop

    def _dijkstra(g, source):
        _dist = {source: 0}
        _heap = [(0, source)]
        while _heap:
            _d, _u = _heappop(_heap)
            if _d > _dist.get(_u, float("inf")):
                continue
            for _v, _attrs in g[_u].items():
                _alt = _d + _attrs.get("weight", 1)
                if _alt < _dist.get(_v, float("inf")):
                    _dist[_v] = _alt
                    _heappush(_heap, (_alt, _v))
        return _dist

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Watts–Strogatz 小世界网络
    完全随机图虽然路径短，却无法解释真实网络的高聚类。Watts 与 Strogatz 提出介于「完全规则」与「完全随机」之间的构造。
    !!! note "定义：环形格 $G(n, k)$"
        $n$个顶点排成环，取偶数$k$，每个顶点与两侧各$k/2$个近邻相连，得到$k$-正则图。
    环格的聚类系数很高（局部近邻彼此相连），但路径长度$\approx n / (2 k)$随$n$线性增长，是「大」世界。
    ![$n = 12$、$k = 4$的环形格：重连概率$p = 0$的起点。](../images/graphs/graphs_ring_lattice.png)
    ![$k$-正则图：每点度相同，与环格同样高度规则。](../images/graphs/graphs_regular.png)
    !!! note "定义：WS 重连"
        以概率$p$把环格中每条边的一端改接到随机选取的非近邻顶点，保留顶点数与边数不变。
    重连$p = 0$回到环格，$p = 1$近似随机图，中间存在一小段$p$使平均聚类仍高而路径长度已塌缩。Milgram（1967）的「小世界实验」先给出「六度分隔」的经验数字，WS 模型解释的则是这种短路径为何能与高聚类共存——现象在前，机制在后。
    ![同一环格在重连概率$p = 0, 0.2, 1$下的形态演变。](../images/graphs/graphs_ws_lattice.png)
    形式化地，用两个全网指标刻画：聚类系数
    $C_i = 2 T_i / [k_i (k_i - 1)], \quad C = (1 / n) \sum_{i \in V} C_i,$
    其中$T_i$是经过$i$的三角形数；特征路径长度
    $L = (1 / [n (n - 1)]) \sum_{i \neq j} d(i, j),$
    $d(i,j)$为最短路径的边数（跳数）。重连后
    $C(p) \approx C(0) (1 - p)^3, \quad L(p) \sim \ln n,$
    前者三次方衰减、后者对数下降。小世界窗口落在「$L$已塌缩到$\ln n$量级而$(1 - p)^3$仍接近$1$」的那段$p$上：只要出现少量捷径即可把远距离压到对数级，而绝大多数近邻关系原封不动，聚类几乎无损。以$n = 1000$、$k = 10$实测：$p \approx 1.4 \times 10^{-2}$（约$20 \ln n / (n k)$）处$L \approx 7.9 \approx \ln n$，$C$仍是$C(0)$的九成六；到$p = 6.9 \times 10^{-2}$，$L$继续缩短，$C$却只剩$C(0)$的八成，窗口已过。阈值的常数依赖于$k$与$L$、$C$的具体定义，只具有$\ln n / (n k)$的量级。下图用更小的$n = 100$、$k = 10$重复实验，曲线形态一致。
    ![$n = 100$、$k = 10$、每个$p$重复 3 次取均值：$C(p)$缓降而$L(p)$陡降，交叠区即小世界。](../images/graphs/graphs_ws_experiment.png)
    读图提示：两条曲线横轴同为重连概率$p$，纵轴分别为$C(p)$与$L(p)$（相对$p = 0$归一）；$C(p)$平缓下降，$L(p)$在很小的$p$处就已骤降，两曲线之间的落差正是小世界窗口。
    ![用随机点对采样估计$L(p)$：与全源计算的形状一致，代价远低于$O(n^2)$。](../images/graphs/graphs_ws_sampled.png)
    """)
    return


@app.cell
def _(nx):


    _g = nx.watts_strogatz_graph(n=1000, k=10, p=0.01, seed=42)
    nx.average_clustering(_g), nx.average_shortest_path_length(_g)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 无标度与优先连接
    Barabási 与 Albert 指出真实网络的两条共性：新顶点不断加入（生长），且更倾向连到已经高度连接的顶点（优先连接，preferential attachment）。
    !!! note "定义：BA 模型"
        从$m$个全连通顶点开始，每一步加入一个新顶点并向现有图中$m$个互不相同的顶点连边，选择概率正比于当前度：$P(v) = d_v / \sum_u d_u$。
    该机制在渐近意义下（$n \to \infty$）使度分布收敛到幂律
    $P(\text{deg}(v) = k) \sim k^{-\gamma}, \quad \gamma = 3,$
    与 ER 图的指数尾截然不同：无标度网络中存在少数枢纽节点，因此对随机故障鲁棒、对定向攻击脆弱。
    !!! example "例"
        若$P(\text{deg}(v) = k) \propto k^{-3}$，求$P(\text{deg}(v) = 10) / P(\text{deg}(v) = 5)$。
        **解**：比值为$(10 / 5)^{-3} = 1 / 8$。度翻一番，出现概率变为八分之一；同样的比较在指数尾下会小得多——这就是「重尾」的直观含义。
    ![BA 模型：左图取$n = 300$、$m = 2$，枢纽节点清晰可辨；右图取$n = 1000$的度分布，对$\text{CCDF}$在$k \ge 3$且$\text{CCDF} \ge 0.01$的窗口拟合得斜率$-2.0$，即指数$\gamma \approx 3$。](../images/network/network_ba_model.png)
    ## 重尾分布与 CCDF
    幂律尾部样本稀少，直方图噪声极大。实践中改用互补累积分布函数
    $\text{CCDF}(k) = P(\text{deg}(v) \ge k) = 1 - \text{CDF}(k - 1) = \sum_{j \ge k} P(\text{deg}(v) = j),$
    它累加了所有不小于$k$的取值，故点更多、曲线更平滑，在双对数坐标下仍是直线；若$P(\text{deg}(v) = k) \sim k^{-\gamma}$，则$\text{CCDF}(k) \sim k^{-(\gamma - 1)}$，斜率恰比 PMF 平缓$1$。这一处理与【生存函数】的用法一致。尾部拟合对样本量与窗口都极敏感：同一个 BA 模型，直接对 PMF 散点作最小二乘可在$-1.4$到$-7$之间任意漂移，而按 CCDF 在固定窗口内拟合则稳定落在$-2$附近。
    ![散点为 PMF、实线为 CCDF：BA 呈直线状幂律尾，ER 呈下弯的指数尾。](../images/network/network_ccdf.png)
    读图提示：双对数坐标下，BA 的 CCDF 近似直线（幂律尾），ER 的曲线向下弯（指数尾）；散点为 PMF，其斜率比同一分布的 CCDF 陡$1$。
    真实网络常需同时刻画「分布主体」与「尾部极端」，单一指标不足以区分小世界与无标度两类结构。
    ---
    本章把指标升到整张图：网络由几个部分构成、连得有多紧、信息绕一圈要多远，以及当节点带有属性或分属两类时，结构会呈现什么形态。
    # 组件与孤点
    !!! note "定义：组件与孤点"
        组件（component）是一组内部相连而与其他顶点断开的顶点；孤点（isolated vertex）是度为$0$的顶点，自成一个大小为$1$的组件。
    无向图的连通分量由顶点间可达关系导出，是$V$的一个划分；有向图则分弱连通（忽略方向后连通）与强连通（任意两点互相可达）。随机图中的巨连通团正是稀疏随机图中最大的那个组件。
    ![稀疏$G(n, p)$的组件分解：着色部分为巨连通团，灰色是其余组件与孤点。](../images/network/network_components.png)
    读图提示：着色的大块是巨连通团，灰色小块与孤点是未被巨块吸收的部分；稀疏随机图在阈值附近往往呈现「一个大块加若干孤点」的格局。
    !!! note "定义：核心与周边"
        核心（core）是嵌入在连贯子图中的顶点集，周边（periphery）是松散连接的顶点集；取$k$-core 时可令核心为属于$k$-core 的顶点，其余为周边。
    按核度（coreness）重排邻接矩阵，可以直观地看到这种分层：左上角稠密、右下角稀疏。
    ![按核度排序的邻接矩阵（左）与核度分布（右）：分界线以上是核心。](../images/network/network_core_periphery.png)
    # 全网度量
    ## 密度
    !!! note "定义：密度"
        $D(G) = m / (\text{可能的最大边数})$。无向图的最大边数为$\binom{n}{2}$，故
        $D(G) = 2 m / [n (n - 1)] \in [0, 1];$
        有向图（允许反向边）则为$D(G) = m / [n (n - 1)]$。
    $D(G) = 1$即完全图，每一对不同顶点都有边相连；$D(G) = 0$表示所有顶点孤立。任何连通图至少要有$n - 1$条边，故连通图的密度下界为$2 / n$。
    !!! example "例"
        6 个顶点的完全图$K_6$与一棵 6 顶点的树，密度各是多少？
        **解**：$K_6$有$\binom{6}{2} = 15$条边，$D = 1$。树有$n - 1 = 5$条边，$D = 2 \times 5 / (6 \times 5) = 1 / 3$，恰为连通图的下界$2 / n = 2 / 6$。同一顶点数下，密度的全部变化都来自边数$m$在$[n - 1, \binom{n}{2}]$内的取值。
    ![同一顶点数下$p = 0.1, 0.35, 1.0$的三个图：$m$与$D$同步上升，右端为完全图。](../images/network/network_density.png)
    完全有向图给出了密度与互惠计算的分母基准：$n$个顶点共有$n (n - 1)$条可能的弧。
    ![$n = 5$的完全有向图：每对顶点双向都有弧，密度与互惠性同时取到$1$。](../images/graphs/graphs_complete_digraph.png)
    ## 最短路径与平均路径长度
    有向图中$(u, v)$的测地距离是路径上的边数，最短路径取边数最少者；无向图中$d(u, v) = d(v, u)$，相邻顶点距离为$1$，不可达时记$\infty$。计算通常用 BFS（无权）或 Dijkstra（带权）。
    $L = (1 / [n (n - 1)]) \sum_{u \neq v} d(u, v)$
    称特征路径长度或平均最短路径，它刻画「这个网络所代表的世界有多大」：$L$小意味着全局连通良好。
    """)
    return


@app.cell
def _(nx):
    _g = nx.karate_club_graph()
    nx.shortest_path(_g, 0, 8)               # [0, 8]
    nx.shortest_path_length(_g, 0, 8)        # 1
    nx.average_shortest_path_length(_g)      # ≈ 2.41
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 直径与半径
    !!! note "定义：直径与半径"
        直径$\text{diam}(G) = \max_u e(u)$是全部最短路径中最长者，即最大离心度；半径$\text{rad}(G) = \min_u e(u)$是最小离心度，二者满足$\text{rad}(G) \le \text{diam}(G) \le 2 \text{rad}(G)$。
    直径度量网络的广延性（最远两点有多远），也决定信息传播的最坏情形。相比稠密网络，稀疏网络通常直径更大。若只看跳数，信息从源点按层扩散，距源点相同跳数的边同时有机会被传到；若边带权，权表示单个联系的频率，则可用它估计流动的快慢。
    !!! example "例"
        5 个顶点的路径$P_5$与星$K_{1,4}$（一中心连四叶），直径与半径分别是多少？
        **解**：$P_5$两端的离心度为$4$，中间顶点的离心度为$2$，故$\text{diam} = 4$、$\text{rad} = 2$。星的中心到任一叶距离为$1$、叶到叶为$2$，故$\text{diam} = 2$、$\text{rad} = 1$。两者顶点数相同，直径却差一倍：度分布越集中，最长最短路越短，这也是$\text{diam} \ge \text{rad}$且至多为其两倍的直观来源。
    ## 互惠性
    !!! note "定义：互惠性"
        有向图的互惠性$R = P[(v, u) \in E | (u, v) \in E]$，即双向成对的弧占全部弧的比例；单点$u$的互惠性可类似定义为附着于$u$的双向弧占其全部弧之比。
    该指标只有有向图才能计算。它度量关系是否对等：$R$接近$1$说明合作或引用是相互的，接近$0$则是单方面的追随或引用。
    ![红色为互惠弧对、灰色为单向弧：13 条弧中$8$条成对，故$R \approx 0.615$。](../images/network/network_reciprocity.png)
    # 隶属结构与同嗜性
    ## 隶属网络与双模网络
    隶属网络（affiliation network）由至少两组不同顶点（行动者与事件）构成，边表示隶属关系。一个人可属于多个群体，这种共同成员关系（co-membership）本身即社会联系的指标：共同参与使社会联系得以发展，进而促进创新、信息与新闻在网络中流动。
    !!! note "定义：双模网络"
        由二分图$B = (V_1, V_2, E)$表示的网络，其中$V_1$、$V_2$为两个不相交顶点集，$E$只连接分属两集的顶点（二分图即$E \subseteq V_1 \times V_2$）。
    双模网络的完备性与密度必须按其自身口径计算：$V_1$内顶点只能与$V_2$相连，故最大可能边数为$|V_1| \times |V_2|$。以本章算例为例，6 个行动者对 4 个事件最多有$6 \times 4 = 24$条隶属边，实有$11$条，二分密度为$0.458$；把关系投影到行动者一侧得 9 条边，密度为$9 / \binom{6}{2} = 0.60$；而若不区分口径、直接用全部$10$个顶点的单模分母$\binom{10}{2} = 45$，同一批边只剩$11 / 45 = 0.244$。三个数字并不互相矛盾，它们只是除以了不同的分母——因此双模密度与单模密度不能放在同一把尺上比较。分析单模网络的技术也不能直接用于双模网络，常用解法正是先投影为单模网络。
    ![左：6 个行动者对 4 个事件的隶属网络；右：投影到行动者集的单模网络，边权为共同参加的事件数。](../images/network/network_bipartite.png)
    读图提示：左图两类顶点分列两侧，边只跨两侧；右图投影掉事件一侧，行动者之间的边权等于共同参加的事件数——边的粗细差别正是线倍数。
    """)
    return


@app.cell
def _(nx):
    import itertools as _itertools

    def _project(B, top):
        _nbr = {_v: set(B[_v]) for _v in top}
        _g = nx.Graph()
        _g.add_nodes_from(top)
        for _u, _v in _itertools.combinations(sorted(top), 2):
            _w = len(_nbr[_u] & _nbr[_v])
            if _w:
                _g.add_edge(_u, _v, weight=_w)     # 权重 = 线倍数
        return _g

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    投影得到的单模网络通常更稠密、含更多团体，块模型、层次聚类、$k$-core、$m$-slice 等检测内聚子群的技术便可施用——因为诱导网络本质上是由相似性构成的网络。派生网络未必简单：可能出现重边，可用一条带权边代替，权重即这对顶点之间的线数，称为线倍数；线倍数越大，联系越强、越内聚。从双模到单模的推导还有助于发现角色之间的社会关系。
    ## 同嗜性
    !!! note "定义：同嗜性"
        顶点更可能与特征相似者相连的现象。定量地，用类别属性相关系数
        $\rho = \text{Corr}(a_u, a_v), \quad (u, v) \in E,$
        （Newman 的度相关系数同理），取值范围为$[-1, 1]$。
    Lazarsfeld 与 Merton（1954）提出这一概念，它超出只看结构的指标：社会网络中的个体倾向于与态度、信仰相近者结伴。在企业网络中，同嗜性体现为专业或学历的相似性。从双模网络推导出单模网络的一项收益正是能识别这种「相似者互动更频繁」的模式。
    ![两群顶点，群内连边概率大于群间：颜色构成明显板块，$\rho$为正。](../images/network/network_homophily.png)
    """)
    return


@app.cell
def _(nx):
    _g = nx.Graph()
    _g.add_nodes_from(range(10), color=0)
    _g.add_nodes_from(range(10, 20), color=1)
    _g.add_edges_from([(_i, _j) for _i in range(10) for _j in range(_i + 1, 10)])
    _g.add_edges_from([(_i, _j) for _i in range(10, 20) for _j in range(_i + 1, 20)])
    nx.attribute_assortativity_coefficient(_g, "color")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    同嗜性与结构洞是一枚硬币的两面：同质群体内部联系紧密，群体之间若只靠少数边相连，那些边上的顶点便获得了中介位置。
    """)
    return


if __name__ == "__main__":
    app.run()

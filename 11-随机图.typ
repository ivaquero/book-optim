#import "lib/lib.typ": *
#show: chapter-style.with(title: "随机图", info: info)

网络科学的多数结论都是概率结论：在一个由随机规则生成的图上，某个量（连通性、度、路径长度）以多大概率落在什么范围。本章把前面几章的分布工具用到图上，并给出三类经典随机图模型。

= 图与网络

#definition[
  图$G = (V, E)$由顶点集$V$（$|V| = n$）与边集$E ⊆ binom(V, 2)$构成——$E$的每个元素是$V$的一个二元子集，故$|E| ≤ binom(n, 2)$（记$|E| = m$）。若边有方向则为有向图（digraph），此时$E ⊆ V × V$，允许$(v, v)$为自环。若同一对顶点间可有多条边，则称为多重图（multigraph）。
]

顶点的度（degree）记作$"deg"(v)$，等于与$v$关联的边数；有向图区分入度与出度$d_"in"(v)$、$d_"out"(v)$，恒有

$ sum_v d_"in"(v) = sum_v d_"out"(v) = m, quad sum_v "deg"(v) = 2 m. $

握手引理说明奇度顶点的个数必为偶数。图也可写成邻接矩阵$𝑨$为$0$-$1$矩阵，尺寸$n × n$，其中$A_(i j) = 1$当且仅当$(i, j) ∈ E$；无向图的$𝑨$对称，且$𝑨$的元素平方和等于$2 m$。

#code(
  "import networkx as nx

g = nx.krackhardt_kite_graph()        # 10 节点、18 边的示例图
g.number_of_nodes(), g.number_of_edges()
dict(g.degree())                      # 各顶点度数
nx.to_numpy_array(g)                  # 邻接矩阵",
)


= Erdős–Rényi 随机图

#definition(title: [ER 模型 $G(n, p)$])[
  固定$n$与$p ∈ [0, 1]$，对$binom(n, 2)$个顶点对各自独立地以概率$p$连边，所得随机图记作$G(n, p)$。
]

边数$|E|$是$binom(n, 2)$个独立 Bernoulli 试验之和，故由二项分布

$
  |E| ∼ "Bin"(binom(n, 2), p), quad 𝔼[|E|] = p binom(n, 2).
$

另一种等价的写法是先固定边数：从所有$binom(n, 2)$条可能边中随机取$M$条，记作$G(n, M)$。两者在$p = 2 M / [n (n - 1)]$附近可以互换：$G(n, p)$在给定边数的条件下恰好就是均匀模型$G(n, M)$，而边数$|E|$集中在均值$p binom(n, 2)$附近，靠的是大数定律。

#example[
  取$n = 100$、$p = 0.02$，估计$G(n, p)$的平均边数与平均孤立顶点数；并与连通阈值$p^* = ln n / n$比较。

  *解*：$𝔼[|E|] = p binom(100, 2) = 0.02 × 4950 = 99$；孤立概率为$(1 - p)^(99)$，故$𝔼[N_0] = 100 × 0.98^(99) ≈ 13.5$。而$p^* = ln 100 / 100 ≈ 0.046 > 0.02$，因此典型的此类图仍有十余个孤点，远未连通。
]

#figure(
  image("images/graphs/graphs_random_graph.png", width: 70%),
  caption: [$G(n, p)$示例（$n = 10$、$p = 0.3$）：本例中顶点 4 仍是孤点，多数顶点对尚未相连。],
)

#figure(
  image("images/graphs/graphs_random_nm.png", width: 70%),
  caption: [$G(n, M)$示例（$n = 10$、$M = 15$，顶点按圆形布局摆放）：边数固定，形态与$G(n, p)$同类。],
)

== 度分布与 Poisson 极限

固定顶点$v$，它的度是其余$n - 1$个顶点各自连边与否之和，因此精确服从二项分布，而非 Poisson 分布：

$ P("deg"(v) = k) = binom(n - 1, k) p^k (1 - p)^(n - 1 - k), quad 𝔼["deg"(v)] = (n - 1) p. $

当$n → ∞$且平均度$(n - 1) p → λ$保持有限时，由 Poisson 极限定理

$ "deg"(v) →^("d") "Pois"(λ). $

需要强调，Poisson 形态是「每对顶点独立连边」这一假设的产物，它说明 ER 图不可能自发产生少数高度数的枢纽节点；而多数真实网络恰恰不服从 Poisson 分布——社交、生物与技术网络的度分布常呈重尾乃至幂律（见本章末节与【中心度】）。Poisson 因此更适合充当「无结构、无反馈」的对照组，而不是真实网络的默认形状。

#figure(
  image("images/network/network_er_degree.png", width: 70%),
  caption: [G(n, p)的经验度分布与 Poisson 极限：$n = 2000$、$λ = 4$。],
)

读图提示：柱为$n = 2000$的经验度分布，曲线为均值$λ = 4$的 Poisson 极限；两者在峰位与衰减上几乎重合——度是大量独立 Bernoulli 试验之和。

== 连通性与阈值
<连通性与阈值>

令$N_0$为孤立顶点数。每个顶点孤立当且仅当它与其余$n-1$个点均无边，故

$ 𝔼[N_0] = n (1 - p)^(n - 1) ≈ n e^(-n p). $

取$p = (ln n + c) / n$，则$𝔼[N_0] → e^(-c)$。更精细的结果给出连通概率的极限分布

$ P[G(n, p)" 连通"] ⟶ e^(-e^(-c)), quad p = (ln n + c) / n, $

即$n → ∞$时存在宽度仅$∼ 1/n$的锐利相变窗口，中心在$p^* = (ln n)/n$。经验曲线与理论阈值吻合：

#figure(
  image("images/graphs/graphs_connectivity.png", width: 70%),
  caption: [连通频率随$p$的S形曲线，虚线为$p^* = ln n / n$。],
)

同一个窗口里，最大连通块（巨连通团，giant component）从零膨胀到吞并全图。用深度优先搜索（遍历思路见@最短路径）统计各连通块的规模可得：

#figure(
  image("images/graphs/graphs_cluster_size.png", width: 70%),
  caption: [连通块规模分布：$p$略高于阈值时出现单一巨连通块。],
)

= 最短路径
<最短路径>

无向图中两顶点的测地距离$d(u,v)$是最短路径的边数，不可达时记为$∞$。BFS 逐层扩展即可在$O(n + m)$内求出单源全部距离：

#figure(
  image("images/graphs/graphs_bfs_reach.png", width: 70%),
  caption: "从一个源点出发按跳数分层的可达集。",
)

#figure(
  image("images/graphs/graphs_path_matrix.png", width: 70%),
  caption: "全源最短路径距离矩阵：行、列同为顶点，颜色表示跳数。",
)

带权图（社交强度、路网里程）需要 Dijkstra 算法：维护已定标集合，每次取当前距离最小的顶点松弛其邻边，复杂度$O((n + m) log n)$，比逐跳 BFS 慢但可处理正权边。

#figure(
  image("images/graphs/graphs_dijkstra.png", width: 70%),
  caption: "Dijkstra 的分层结果：颜色表示从源点累计的最短距离。",
)

#code(
  "from heapq import heappush, heappop

def dijkstra(g, source):
    dist = {source: 0}
    heap = [(0, source)]
    while heap:
        d, u = heappop(heap)
        if d > dist.get(u, float(\"inf\")):
            continue
        for v, attrs in g[u].items():
            alt = d + attrs.get(\"weight\", 1)
            if alt < dist.get(v, float(\"inf\")):
                dist[v] = alt
                heappush(heap, (alt, v))
    return dist",
)

= Watts–Strogatz 小世界网络
<WS-小世界>

完全随机图虽然路径短，却无法解释真实网络的高聚类。Watts 与 Strogatz 提出介于「完全规则」与「完全随机」之间的构造。

#definition(title: [环形格 $G(n, k)$])[
  $n$个顶点排成环，取偶数$k$，每个顶点与两侧各$k/2$个近邻相连，得到$k$-正则图。
]

环格的聚类系数很高（局部近邻彼此相连），但路径长度$≈ n / (2 k)$随$n$线性增长，是「大」世界。

#figure(
  image("images/graphs/graphs_ring_lattice.png", width: 64%),
  caption: [$n = 12$、$k = 4$的环形格：重连概率$p = 0$的起点。],
)

#figure(
  image("images/graphs/graphs_regular.png", width: 64%),
  caption: [$k$-正则图：每点度相同，与环格同样高度规则。],
)

#definition(ctext("WS 重连"))[
  以概率$p$把环格中每条边的一端改接到随机选取的非近邻顶点，保留顶点数与边数不变。
]

重连$p = 0$回到环格，$p = 1$近似随机图，中间存在一小段$p$使平均聚类仍高而路径长度已塌缩。Milgram（1967）的「小世界实验」先给出「六度分隔」的经验数字，WS 模型解释的则是这种短路径为何能与高聚类共存——现象在前，机制在后。

#figure(
  image("images/graphs/graphs_ws_lattice.png", width: 70%),
  caption: [同一环格在重连概率$p = 0, 0.2, 1$下的形态演变。],
)

形式化地，用两个全网指标刻画：聚类系数

$ C_i = 2 T_i / [k_i (k_i - 1)], quad C = (1 / n) sum_(i ∈ V) C_i, $

其中$T_i$是经过$i$的三角形数；特征路径长度

$ L = (1 / [n (n - 1)]) sum_(i ≠ j) d(i, j), $

$d(i,j)$为最短路径的边数（跳数）。重连后

$ C(p) ≈ C(0) (1 - p)^3, quad L(p) ∼ ln n, $

前者三次方衰减、后者对数下降。小世界窗口落在「$L$已塌缩到$ln n$量级而$(1 - p)^3$仍接近$1$」的那段$p$上：只要出现少量捷径即可把远距离压到对数级，而绝大多数近邻关系原封不动，聚类几乎无损。以$n = 1000$、$k = 10$实测：$p ≈ 1.4 × 10^(-2)$（约$20 ln n / (n k)$）处$L ≈ 7.9 ≈ ln n$，$C$仍是$C(0)$的九成六；到$p = 6.9 × 10^(-2)$，$L$继续缩短，$C$却只剩$C(0)$的八成，窗口已过。阈值的常数依赖于$k$与$L$、$C$的具体定义，只具有$ln n / (n k)$的量级。下图用更小的$n = 100$、$k = 10$重复实验，曲线形态一致。

#figure(
  image("images/graphs/graphs_ws_experiment.png", width: 70%),
  caption: [$n = 100$、$k = 10$、每个$p$重复 3 次取均值：$C(p)$缓降而$L(p)$陡降，交叠区即小世界。],
)

读图提示：两条曲线横轴同为重连概率$p$，纵轴分别为$C(p)$与$L(p)$（相对$p = 0$归一）；$C(p)$平缓下降，$L(p)$在很小的$p$处就已骤降，两曲线之间的落差正是小世界窗口。

#figure(
  image("images/graphs/graphs_ws_sampled.png", width: 70%),
  caption: [用随机点对采样估计$L(p)$：与全源计算的形状一致，代价远低于$O(n^2)$。],
)

#code(
  "import networkx as nx

g = nx.watts_strogatz_graph(n=1000, k=10, p=0.01, seed=42)
nx.average_clustering(g), nx.average_shortest_path_length(g)",
)


= 无标度与优先连接
<BA-模型>

Barabási 与 Albert 指出真实网络的两条共性：新顶点不断加入（生长），且更倾向连到已经高度连接的顶点（优先连接，preferential attachment）。

#definition(ctext("BA 模型"))[
  从$m$个全连通顶点开始，每一步加入一个新顶点并向现有图中$m$个互不相同的顶点连边，选择概率正比于当前度：$P(v) = d_v / sum_u d_u$。
]

该机制在渐近意义下（$n → ∞$）使度分布收敛到幂律

$ P("deg"(v) = k) ∼ k^(-γ), quad γ = 3, $

与 ER 图的指数尾截然不同：无标度网络中存在少数枢纽节点，因此对随机故障鲁棒、对定向攻击脆弱。

#example[
  若$P("deg"(v) = k) ∝ k^(-3)$，求$P("deg"(v) = 10) / P("deg"(v) = 5)$。

  *解*：比值为$(10 / 5)^(-3) = 1 / 8$。度翻一番，出现概率变为八分之一；同样的比较在指数尾下会小得多——这就是「重尾」的直观含义。
]

#figure(
  image("images/network/network_ba_model.png", width: 84%),
  caption: [BA 模型：左图取$n = 300$、$m = 2$，枢纽节点清晰可辨；右图取$n = 1000$的度分布，对$"CCDF"$在$k ≥ 3$且$"CCDF" ≥ 0.01$的窗口拟合得斜率$-2.0$，即指数$γ ≈ 3$。],
)

== 重尾分布与 CCDF

幂律尾部样本稀少，直方图噪声极大。实践中改用互补累积分布函数

$ "CCDF"(k) = P("deg"(v) ≥ k) = 1 - "CDF"(k - 1) = sum_(j ≥ k) P("deg"(v) = j), $

它累加了所有不小于$k$的取值，故点更多、曲线更平滑，在双对数坐标下仍是直线；若$P("deg"(v) = k) ∼ k^(-γ)$，则$"CCDF"(k) ∼ k^{-(γ - 1)}$，斜率恰比 PMF 平缓$1$。这一处理与【生存函数】的用法一致。尾部拟合对样本量与窗口都极敏感：同一个 BA 模型，直接对 PMF 散点作最小二乘可在$-1.4$到$-7$之间任意漂移，而按 CCDF 在固定窗口内拟合则稳定落在$-2$附近。

#figure(
  image("images/network/network_ccdf.png", width: 70%),
  caption: "散点为 PMF、实线为 CCDF：BA 呈直线状幂律尾，ER 呈下弯的指数尾。",
)

读图提示：双对数坐标下，BA 的 CCDF 近似直线（幂律尾），ER 的曲线向下弯（指数尾）；散点为 PMF，其斜率比同一分布的 CCDF 陡$1$。

真实网络常需同时刻画「分布主体」与「尾部极端」，单一指标不足以区分小世界与无标度两类结构。

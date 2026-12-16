# ----------------------------------------------------------------------------
# 网络分析算法 —— 移植自 python/network.py
#
# 标准图（Krackhardt kite / Zachary karate / 八节点 / PageRank 引用图 / bridge /
# reciprocity 图）的边表来自 networkx 3.7 原样导出，保证确定图的数值与正文一致。
# 节点内部统一 1-based；需要显示标签的图由绘图脚本提供 label 向量。
# ----------------------------------------------------------------------------

# ------------------------------------------------------------------ 标准图 --

"""Krackhardt kite 图的 0-based 边表（networkx.krackhardt_kite_graph 原样）。"""
const KITE_EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 5), (1, 3), (1, 4), (1, 6),
    (2, 3), (2, 5), (3, 4), (3, 5), (3, 6), (4, 6), (5, 6),
    (5, 7), (6, 7), (7, 8), (8, 9),
]

const KITE_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]

"""构造 Krackhardt kite 图（10 节点）；返回 `(g, labels)`。"""
function kite_graph()
    g = SimpleGraph(10)
    for (u, v) in KITE_EDGES
        add_edge!(g, u + 1, v + 1)
    end
    return g, KITE_LABELS
end

"""八节点示例图（直径 4、ecc(D)=2）；返回 `(g, labels)`。"""
function eight_node_graph()
    labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
    idx = Dict(l => i for (i, l) in enumerate(labels))
    g = SimpleGraph(8)
    for (a, b) in [("A","B"),("B","D"),("D","C"),("C","E"),("B","F"),("C","G"),("D","H"),("C","H")]
        add_edge!(g, idx[a], idx[b])
    end
    return g, labels
end

"""PageRank 示例有向图（14 弧）；返回 `(g, labels)`。"""
function pagerank_graph()
    labels = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    idx = Dict(l => i for (i, l) in enumerate(labels))
    g = SimpleDiGraph(10)
    arcs = [("B","A"),("C","A"),("C","B"),("D","B"),("D","C"),("E","D"),("E","F"),
            ("F","A"),("F","E"),("G","D"),("H","G"),("I","J"),("J","H"),("J","I")]
    for (a, b) in arcs
        add_edge!(g, idx[a], idx[b])
    end
    return g, labels
end

"""Bridge 示例图（两个 K6 由 C—J 相连）；返回 `(g, labels)`。"""
function bridge_graph()
    labels = [string(c) for c in "ABCDEFGHIJKL"]
    idx = Dict(l => i for (i, l) in enumerate(labels))
    g = SimpleGraph(12)
    for grp in ("ABCDEF", "GHIJKL"), a in grp, b in grp
        if a < b
            add_edge!(g, idx[string(a)], idx[string(b)])
        end
    end
    add_edge!(g, idx["C"], idx["J"])
    return g, labels
end

"""Reciprocity 示例有向图（13 弧、8 条互惠）；返回 `(g, labels)`。"""
function reciprocity_graph()
    labels = ["A", "B", "C", "D", "E", "F"]
    idx = Dict(l => i for (i, l) in enumerate(labels))
    g = SimpleDiGraph(6)
    arcs = [("A","B"),("B","A"),("A","C"),("C","A"),("B","D"),("D","B"),("B","C"),
            ("C","E"),("E","B"),("D","E"),("E","D"),("F","A"),("F","C")]
    for (a, b) in arcs
        add_edge!(g, idx[a], idx[b])
    end
    return g, labels
end

"""Zachary 空手道俱乐部图的 0-based 边表（networkx.karate_club_graph 原样）。"""
const KARATE_EDGES = [
    (0,1),(0,2),(0,3),(0,4),(0,5),(0,6),(0,7),(0,8),(0,10),(0,11),(0,12),(0,13),
    (0,17),(0,19),(0,21),(0,31),(1,2),(1,3),(1,7),(1,13),(1,17),(1,19),(1,21),
    (1,30),(2,3),(2,7),(2,8),(2,9),(2,13),(2,27),(2,28),(2,32),(3,7),(3,12),
    (3,13),(4,6),(4,10),(5,6),(5,10),(5,16),(6,16),(8,30),(8,32),(8,33),(9,33),
    (13,33),(14,32),(14,33),(15,32),(15,33),(18,32),(18,33),(19,33),(20,32),
    (20,33),(22,32),(22,33),(23,25),(23,27),(23,29),(23,32),(23,33),(24,25),
    (24,27),(24,31),(25,31),(26,29),(26,33),(27,33),(28,31),(28,33),(29,32),
    (29,33),(30,32),(30,33),(31,32),(31,33),(32,33),
]

"""构造 Zachary 空手道俱乐部图（34 节点）。"""
function karate_graph()
    g = SimpleGraph(34)
    for (u, v) in KARATE_EDGES
        add_edge!(g, u + 1, v + 1)
    end
    return g
end

"""路径图 `path_graph(n)`：0—1—2—…—(n-1)。"""
function path_graph_n(n::Integer)
    g = SimpleGraph(Int(n))
    for i in 1:(n - 1)
        add_edge!(g, i, i + 1)
    end
    return g
end

# -------------------------------------------------------------- 度与 PMF --

"""每个节点的度（整数向量，按节点编号顺序）。"""
degree_sequence(g::AbstractGraph) = [degree(g, v) for v in vertices(g)]

"""
    pmf_ccdf(degs)

整数度序列的 `(support, pmf, ccdf)`：支持集从 0 起，pmf 归一化，ccdf 为反向累积。
"""
function pmf_ccdf(degs::AbstractVector{<:Integer})
    maxd = maximum(degs)
    counts = zeros(Float64, maxd + 1)
    for d in degs
        counts[d + 1] += 1
    end
    total = sum(counts)
    pmf = counts ./ total
    ccdf = reverse(cumsum(reverse(pmf)))
    support = collect(0:maxd)
    return support, pmf, ccdf
end

"""
    diameter_pair(g)

实现图直径的节点对（最远最短路径），返回 1-based `(u, v)`。
"""
function diameter_pair(g::AbstractGraph)
    best, pair = -1, (1, 1)
    for s in vertices(g)
        dist = shortest_path_dijkstra(g, s)
        for (v, d) in dist
            if d > best
                best, pair = d, (s, v)
            end
        end
    end
    return pair
end

# -------------------------------------------------------------- 二部投影 --

"""
    bipartite_projection(B, top)

二部图 `B` 在 `top` 一侧的单模投影：共享邻居数作边权。返回 `(g, idx)`
其中 `g` 为投影图，`idx` 把 `top` 中的标签映射到投影图节点（1-based）。
"""
function bipartite_projection(B::AbstractGraph, top::AbstractVector)
    nbr = Dict(v => Set(neighbors(B, v)) for v in top)
    idx = Dict(v => i for (i, v) in enumerate(top))
    g = SimpleGraph(length(top))
    sorted_top = sort(top)
    for i in eachindex(sorted_top), j in eachindex(sorted_top)
        if i < j
            u, v = sorted_top[i], sorted_top[j]
            w = length(intersect(nbr[u], nbr[v]))
            if w > 0
                add_edge!(g, idx[u], idx[v])
            end
        end
    end
    return g, idx
end

"""
    reciprocity_directed(g)

有向图互惠性 R = 互惠弧数 / 总弧数。
"""
function reciprocity_directed(g::AbstractGraph)
    arcs = collect(edges(g))
    total = length(arcs)
    total == 0 && return NaN
    mutual = count(e -> has_edge(g, dst(e), src(e)), arcs)
    return mutual / total
end

"""
    attribute_assortativity(g, values)

networkx `attribute_assortativity_coefficient` 的对应：节点属性 `values`
（长度 = nv）在边两端取值混合矩阵上的 Pearson 相关系数 ρ。
"""
function attribute_assortativity(g::AbstractGraph, values::AbstractVector)
    e = collect(edges(g))
    isempty(e) && return NaN
    a = [values[src(ed)] for ed in e]
    b = [values[dst(ed)] for ed in e]
    ma, mb = mean(a), mean(b)
    num = sum((a[i] - ma) * (b[i] - mb) for i in eachindex(a))
    da = sum((x - ma)^2 for x in a)
    db = sum((x - mb)^2 for x in b)
    den = sqrt(da * db)
    den == 0 && return NaN
    return num / den
end

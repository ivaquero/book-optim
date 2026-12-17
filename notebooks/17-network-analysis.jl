### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ c17a0000-0000-4000-8000-000000000001
md"""
## 依赖导入

本笔记本对应《节点分析》《群分析》《全网分析》三章：从单个顶点的重要性出发，依次讨论中心度、PageRank、离心度与桥节点，再转向团体、\$k\$-core、聚类与传递性、三元体、块模型与模块性，最后回到整张网络的组件、密度、互惠性、双模投影与同嗜性。所有图为交互式内联渲染，随机种子固定，数值与书稿插图一致。

- `Graphs`：图结构、中心度、PageRank、极大团、\$k\$-core、模块性等算法；
- `CairoMakie` + `GraphMakie`：网络与统计图绘制；
- `Random`、`Statistics`、`LinearAlgebra`：随机数、统计量与距离计算；
- 标准示例图（风筝图、八节点图、PageRank 图、桥图、互惠图、Zachary 空手道俱乐部、路径图）与绘图辅助函数内联于下方单元，使本笔记本可独立运行。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000002
begin
    using CairoMakie
    using GraphMakie
    using GraphMakie.NetworkLayout
    using Graphs
    using Random
    using Statistics
    using LinearAlgebra
end

# ╔═╡ c17a0000-0000-4000-8000-000000000003
md"""
## 全局绘图配置

调用书稿统一的 `book_theme!()`（白底、字号 13、隐藏上／右脊线并打开浅灰网格），只需运行一次。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000004
let
    book_theme!()
    nothing
end

# ╔═╡ c17a0000-0000-4000-8000-000000000005
md"""
## 算法与绘图辅助（一）：主题、布局与绘图封装

包含配色板 `PALETTE`、节点面积换算 `ns`、圆形布局、Kamada–Kawai 近似布局、弹簧布局、二部图布局与 `draw_graph!` 封装。`kamada_kawai_pos` 对连通图使用 GraphMakie 的 `stress` 布局，对不连通图逐分量排布后沿横向拼接。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000006
begin
    const PALETTE = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]

    function book_theme!()
        set_theme!(;
            fontsize = 13,
            figure_padding = 8,
            backgroundcolor = :white,
            Axis = (
                backgroundcolor = :white,
                topspinevisible = false,
                rightspinevisible = false,
                xgridvisible = true,
                ygridvisible = true,
                xgridcolor = (0.85, 0.85, 0.85),
                ygridcolor = (0.85, 0.85, 0.85),
            ),
        )
    end

    ns(s) = sqrt.(s) .* 1.3

    function circular_layout(g::AbstractGraph; radius::Real = 1.0)
        n = nv(g)
        return [Point2f(radius * cos(2π * (i - 1) / n), radius * sin(2π * (i - 1) / n))
                for i in 1:n]
    end

    function kamada_kawai_pos(g::AbstractGraph; seed::Integer = 1)
        n = nv(g)
        pos = Vector{Point2f}(undef, n)
        comps = connected_components(g)
        if length(comps) <= 1
            return Vector{Point2f}(stress(g))
        end
        xoff = 0.0
        for comp in sort(comps; by = length, rev = true)
            sg, vmap = induced_subgraph(g, comp)
            raw = nv(sg) > 1 ? Vector{Point2f}(stress(sg)) : [Point2f(0.0, 0.0)]
            for (k, v) in enumerate(comp)
                pt = raw[vmap[k]]
                pos[v] = Point2f(xoff + pt[1], pt[2])
            end
            xs = [pos[v][1] for v in comp]
            xoff += maximum(xs) - minimum(xs) + 4.0
        end
        return pos
    end

    function spring_pos(g::AbstractGraph; seed::Integer = 42)
        return Vector{Point2f}(spring(g; seed = seed))
    end

    function bipartite_pos(g::AbstractGraph, top; radius::Real = 1.0)
        top_set = Set(top)
        left = [v for v in vertices(g) if v in top_set]
        right = [v for v in vertices(g) if !(v in top_set)]
        pos = Vector{Point2f}(undef, nv(g))
        for (k, v) in enumerate(left)
            pos[v] = Point2f(-radius, radius * (1 - 2 * (k - 1) / max(length(left) - 1, 1)))
        end
        for (k, v) in enumerate(right)
            pos[v] = Point2f(radius, radius * (1 - 2 * (k - 1) / max(length(right) - 1, 1)))
        end
        return pos
    end

    function draw_graph!(ax, g::AbstractGraph, pos;
        node_color = "#ff7f0e", node_size = 180, labels = true, label_vec = nothing,
        arrows = false, cmap = nothing, node_strokewidth = 0.0, nlabels_color = :white,
        nlabels_fontsize = 8, edge_color = (0.3, 0.3, 0.3, 0.5), edge_width = 0.8,
        arrowsize = 12,
    )
        kw = Dict{Symbol,Any}(
            :pos => pos,
            :node_color => node_color,
            :node_size => node_size,
            :node_strokewidth => node_strokewidth,
            :edge_color => edge_color,
            :edge_width => edge_width,
            :arrowshow => arrows,
            :arrowsize => arrowsize,
        )
        cmap !== nothing && (kw[:colormap] = cmap)
        if labels
            kw[:nlabels] = label_vec === nothing ? [string(v) for v in vertices(g)] : label_vec
            kw[:nlabels_align] = (:center, :center)
            kw[:nlabels_color] = nlabels_color
            kw[:nlabels_fontsize] = nlabels_fontsize
            kw[:nlabels_fontweight] = :bold
        end
        graphplot!(ax, g; kw...)
        ax.autolimitaspect = 1
        hidespines!(ax)
        hidexdecorations!(ax; grid = true)
        hideydecorations!(ax; grid = true)
        return nothing
    end
end

# ╔═╡ c17a0000-0000-4000-8000-000000000007
md"""
## 算法与绘图辅助（二）：标准示例图与图生成

标准图（Krackhardt 风筝图、八节点图、PageRank 有向图、桥图、互惠性有向图、Zachary 空手道俱乐部、路径图）的边表来自 networkx 的原始导出，节点内部统一 1-based，保证数值与正文一致。同时包含环格、WS 小世界图、随机图、完全有向图的构造，供聚类系数柱状图、密度与完全有向图等小节使用。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000008
begin
    const KITE_EDGES = [
        (0, 1), (0, 2), (0, 3), (0, 5), (1, 3), (1, 4), (1, 6),
        (2, 3), (2, 5), (3, 4), (3, 5), (3, 6), (4, 6), (5, 6),
        (5, 7), (6, 7), (7, 8), (8, 9),
    ]
    const KITE_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]

    function kite_graph()
        g = SimpleGraph(10)
        for (u, v) in KITE_EDGES
            add_edge!(g, u + 1, v + 1)
        end
        return g, KITE_LABELS
    end

    function eight_node_graph()
        labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
        idx = Dict(l => i for (i, l) in enumerate(labels))
        g = SimpleGraph(8)
        for (a, b) in [("A","B"),("B","D"),("D","C"),("C","E"),("B","F"),("C","G"),("D","H"),("C","H")]
            add_edge!(g, idx[a], idx[b])
        end
        return g, labels
    end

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

    function karate_graph()
        g = SimpleGraph(34)
        for (u, v) in KARATE_EDGES
            add_edge!(g, u + 1, v + 1)
        end
        return g
    end

    function path_graph_n(n::Integer)
        g = SimpleGraph(Int(n))
        for i in 1:(n - 1)
            add_edge!(g, i, i + 1)
        end
        return g
    end

    function adjacent_edges(n::Integer, halfk::Integer)
        out = Tuple{Int,Int}[]
        for i in 0:(n - 1)
            for j in (i + 1):(i + halfk)
                push!(out, (i, j % n))
            end
        end
        return out
    end

    function make_ring_lattice(n::Integer, k::Integer)
        g = SimpleGraph(Int(n))
        for (u, v) in adjacent_edges(n, k ÷ 2)
            add_edge!(g, u + 1, v + 1)
        end
        return g
    end

    function make_watts_strogatz(n::Integer, k::Integer, p::Real, rng::AbstractRNG)
        g = make_ring_lattice(n, k)
        for e in collect(edges(g))
            u, v = src(e), dst(e)
            if rand(rng) < p
                candidates = [w for w in 0:(n - 1) if w != (u - 1) && !has_edge(g, u, w + 1)]
                if !isempty(candidates)
                    w = candidates[rand(rng, eachindex(candidates))]
                    rem_edge!(g, u, v)
                    add_edge!(g, u, w + 1)
                end
            end
        end
        return g
    end

    function all_pairs_undirected(n::Integer)
        out = Tuple{Int,Int}[]
        for i in 0:(n - 1), j in 0:(n - 1)
            i < j && push!(out, (i, j))
        end
        return out
    end

    function make_random_graph(n::Integer, p::Real, rng::AbstractRNG)
        g = SimpleGraph(Int(n))
        for (u, v) in all_pairs_undirected(n)
            if rand(rng) < p
                add_edge!(g, u + 1, v + 1)
            end
        end
        return g
    end

    function all_pairs_directed(n::Integer)
        out = Tuple{Int,Int}[]
        for i in 0:(n - 1), j in 0:(n - 1)
            i != j && push!(out, (i, j))
        end
        return out
    end

    function make_complete_digraph(n::Integer)
        g = SimpleDiGraph(Int(n))
        for (u, v) in all_pairs_directed(n)
            add_edge!(g, u + 1, v + 1)
        end
        return g
    end
end

# ╔═╡ c17a0000-0000-4000-8000-000000000009
md"""
## 算法与绘图辅助（三）：遍历、聚类、互惠性与三元体类型

- `reachable_nodes_bfs`：从焦点出发的可达集，用于自我网络；
- `node_clustering` / `clustering_coefficient`：局部与全网平均聚类系数；
- `degree_sequence`、`diameter_pair`、`bipartite_projection`、`reciprocity_directed`、`attribute_assortativity`：全网度量；
- `BLUES` / `blues_color`：中心度面板的深浅蓝配色；`radius_` / `diameter_`：离心度极值；`TRIAD_TYPES`：16 种有向三元体的弧集。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000010
begin
    function reachable_nodes_bfs(g::AbstractGraph, start::Integer)
        seen = Set{Int}()
        nextlevel = Set{Int}([start])
        while !isempty(nextlevel)
            thislevel = nextlevel
            nextlevel = Set{Int}()
            for v in thislevel
                if !(v in seen)
                    push!(seen, v)
                    union!(nextlevel, neighbors(g, v))
                end
            end
        end
        return seen
    end

    function node_clustering(g::AbstractGraph, u::Integer)
        nbrs = collect(neighbors(g, u))
        k = length(nbrs)
        k < 2 && return NaN
        possible = binomial(k, 2)
        exist = 0
        for i in eachindex(nbrs), j in eachindex(nbrs)
            if i < j && has_edge(g, nbrs[i], nbrs[j])
                exist += 1
            end
        end
        return exist / possible
    end

    function clustering_coefficient(g::AbstractGraph)
        vals = [node_clustering(g, u) for u in vertices(g)]
        good = filter(!isnan, vals)
        return isempty(good) ? NaN : sum(good) / length(good)
    end

    degree_sequence(g::AbstractGraph) = [degree(g, v) for v in vertices(g)]

    function diameter_pair(g::AbstractGraph)
        best, pair = -1, (1, 1)
        for s in vertices(g)
            for (v, d) in shortest_path_dijkstra(g, s)
                if d > best
                    best, pair = d, (s, v)
                end
            end
        end
        return pair
    end

    function shortest_path_dijkstra(g::AbstractGraph, source::Integer)
        new_dist = 0
        dist = Dict{Int,Int}()
        nextlevel = Set{Int}([source])
        while !isempty(nextlevel)
            thislevel = nextlevel
            nextlevel = Set{Int}()
            for v in thislevel
                if !haskey(dist, v)
                    dist[v] = new_dist
                    union!(nextlevel, neighbors(g, v))
                end
            end
            new_dist += 1
        end
        return dist
    end

    function bipartite_projection(B::AbstractGraph, top::AbstractVector)
        nbr = Dict(v => Set(neighbors(B, v)) for v in top)
        idx = Dict(v => i for (i, v) in enumerate(top))
        g = SimpleGraph(length(top))
        sorted_top = sort(top)
        for i in eachindex(sorted_top), j in eachindex(sorted_top)
            if i < j
                u, v = sorted_top[i], sorted_top[j]
                w = length(intersect(nbr[u], nbr[v]))
                w > 0 && add_edge!(g, idx[u], idx[v])
            end
        end
        return g, idx
    end

    function reciprocity_directed(g::AbstractGraph)
        arcs = collect(edges(g))
        total = length(arcs)
        total == 0 && return NaN
        mutual = count(e -> has_edge(g, dst(e), src(e)), arcs)
        return mutual / total
    end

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

    const BLUES = ["#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6",
                   "#2171b5", "#08519c", "#08306b"]

    function blues_color(v::Real, vmax::Real)
        vmax <= 0 && return BLUES[1]
        idx = clamp(1 + floor(Int, (v / vmax) * (length(BLUES) - 1) + 1e-9), 1, length(BLUES))
        return BLUES[idx]
    end

    radius_(ecc) = minimum(ecc)
    diameter_(ecc) = maximum(ecc)

    const TRIAD_TYPES = [
        ("003", Tuple{Int,Int}[]),
        ("012", [(1,2)]),
        ("102", [(1,2),(2,1)]),
        ("021D", [(1,2),(1,3)]),
        ("021U", [(2,1),(3,1)]),
        ("021C", [(2,1),(1,3)]),
        ("111D", [(1,2),(2,1),(3,1)]),
        ("111U", [(1,2),(2,1),(1,3)]),
        ("030T", [(1,2),(1,3),(2,3)]),
        ("030C", [(1,2),(3,1),(2,3)]),
        ("201", [(1,2),(2,1),(1,3),(3,1)]),
        ("120D", [(2,1),(1,3),(3,1),(2,3)]),
        ("120U", [(1,2),(2,1),(1,3),(2,3)]),
        ("120C", [(1,2),(2,1),(3,1),(2,3)]),
        ("210", [(1,2),(2,1),(1,3),(3,1),(2,3)]),
        ("300", [(1,2),(2,1),(2,3),(3,2),(1,3),(3,1)]),
    ]
end

# ╔═╡ c17a0000-0000-4000-8000-000000000011
md"""
## 12.1  自我网络

以焦点顶点 \$u\$ 为中心、由 \$u\$ 及其全部邻点（分身，alters）以及这些邻点之间的边构成诱导子图 \$G_u\$。下图左为由 5 个事件、12 名成员的隶属数据投影出的 12 人网络，右为焦点 4 的自我网络：分身 5 人，内部密度 0.60，高于全图密度 0.33。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000012
let
    ego = 4
    events = [[1, 2, 3, 4], [4, 5, 6], [6, 7, 8, 9], [1, 9, 10, 11], [11, 12]]
    g = SimpleGraph(12)
    for members in events, i in eachindex(members), j in eachindex(members)
        if i < j
            add_edge!(g, members[i], members[j])
        end
    end
    deg = [degree(g, v) for v in vertices(g)]
    ego_set = reachable_nodes_bfs(g, ego)
    density_all = Graphs.density(g)
    ego_g, _ = induced_subgraph(g, collect(ego_set))
    density_ego = Graphs.density(ego_g)
    alters = sort(collect(setdiff(ego_set, Set([ego]))))

    fig = Figure(size = (1000, 460))
    ax0 = Axis(fig[1, 1]; title = "projection (n = 12, D = $(round(density_all; digits = 2)))")
    pos0 = spring_pos(g; seed = 4)
    colors0 = [v == ego ? :red : PALETTE[2] for v in vertices(g)]
    graphplot!(ax0, g; pos = pos0, node_color = colors0, node_size = ns([90 + 90 * d for d in deg]),
               nlabels = [string(v) for v in vertices(g)], nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    ax0.autolimitaspect = 1; hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)

    ax1 = Axis(fig[1, 2]; title = "ego $ego: $(length(alters)) alters $alters, D = $(round(density_ego; digits = 2))")
    colors1 = [v == ego ? :red : PALETTE[3] for v in vertices(ego_g)]
    graphplot!(ax1, ego_g; pos = circular_layout(ego_g), node_color = colors1, node_size = ns(380),
               nlabels = [string(v) for v in vertices(ego_g)], nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    ax1.autolimitaspect = 1; hidespines!(ax1); hidexdecorations!(ax1); hideydecorations!(ax1)
    fig[0, :] = Label(fig, "Ego Network of an Affiliation Projection"; fontsize = 15)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000013
md"""
## 12.2  三种中心度：度、近、间

在 10 个顶点、18 条边的 Krackhardt 风筝图上并列展示三种中心度：

- 度中心度 \$d(i)\$ 衡量邻点数量（人气）；
- 近中心度 \$c(i) = (n - 1) / \sum_j d(i, j)\$ 衡量到达能力；
- 间中心度 \$b(i)\$ 统计通过 \$i\$ 的最短路径比例，衡量中介作用。

三块面板顶点位置相同，节点颜色越深表示该指标越大。读图可见三种「重要」并非同一批顶点：D 的度中心度最高（0.667），F 与 G 的近中心度并列最高（0.643），而链上枢纽 H 的间中心度最高（0.389）。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000014
let
    g, labels = kite_graph()
    metrics = [
        ("degree", degree_centrality(g)),
        ("closeness", closeness_centrality(g)),
        ("betweenness", betweenness_centrality(g)),
    ]
    pos = kamada_kawai_pos(g; seed = 1)
    fig = Figure(size = (1100, 400))
    for (idx, (name, values)) in enumerate(metrics)
        ax = Axis(fig[1, idx]; title = "$name centrality")
        vs = collect(values)
        vmax = maximum(vs)
        sizes = [200 + 900 * v for v in vs]
        colors = [blues_color(v, vmax) for v in vs]
        graphplot!(ax, g; pos = pos, node_color = colors, node_size = ns(sizes),
                   nlabels = labels, nlabels_align = (:center, :center),
                   nlabels_color = :white, nlabels_fontsize = 8, nlabels_fontweight = :bold,
                   edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
        ax.autolimitaspect = 1
        hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    end
    fig[0, :] = Label(fig, "Three Centralities on the Kite Graph"; fontsize = 15)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000015
md"""
## 12.3  特征向量中心度与 PageRank

PageRank 度量有向图上的「相关重要性」：节点得分由指向它的节点按出度分摊而来，阻尼系数 \$\alpha = 0.85\$：

\$\$\mathrm{PR}(u) = \frac{1 - \alpha}{n} + \alpha \sum_{v: (v, u) \in E} \frac{\mathrm{PR}(v)}{d_{\mathrm{out}}(v)}.\$\$

下图在 10 顶点、14 弧的示例引用图（A–J）上求解：左图节点大小正比于 PageRank，右图为排序条形图。被 B、C、F 三方指向的 A 居首（0.203）。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000016
let
    alpha = 0.85
    g, labels = pagerank_graph()
    pr = pagerank(g, alpha)
    order = sort(collect(keys(pr)); by = k -> pr[k], rev = true)
    top_label = labels[order[1]]
    fig = Figure(size = (1000, 420))
    ax0 = Axis(fig[1, 1]; title = "node size ∝ PR (α = $alpha)")
    sizes = [300 + 2600 * pr[v] for v in vertices(g)]
    graphplot!(ax0, g; pos = kamada_kawai_pos(g; seed = 2), node_color = PALETTE[2],
               node_size = ns(sizes), nlabels = labels, nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), arrowshow = true, arrowsize = 10)
    ax0.autolimitaspect = 1
    hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)

    rev_order = reverse(order)
    rev_labels = [labels[k] for k in rev_order]
    ax1 = Axis(fig[1, 2]; title = "ranking: top = $top_label ($(round(pr[order[1]]; digits = 3)))",
               xlabel = "PageRank", yticks = (eachindex(rev_order), rev_labels))
    barplot!(ax1, eachindex(rev_order), [pr[k] for k in rev_order];
             color = PALETTE[2], direction = :x)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000017
md"""
## 12.4  离心度、直径与半径

离心度 \$e(u) = \max_{v \in V} d(u, v)\$ 是 \$u\$ 到最远顶点的跳数；全网直径 \$\mathrm{diam}(G) = \max_u e(u)\$，半径 \$\mathrm{rad}(G) = \min_u e(u)\$，达到半径的顶点称为中心。下图 8 顶点 8 边示例图的直径为 4（端点 A、E），D 的离心度为 2，即半径。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000018
let
    g, labels = eight_node_graph()
    ecc = [eccentricity(g, v) for v in vertices(g)]
    radius = radius_(ecc)
    diameter = diameter_(ecc)
    centre = argmin(ecc)
    ends = diameter_pair(g)
    pos = kamada_kawai_pos(g; seed = 3)
    fig = Figure(size = (650, 500))
    ax = Axis(fig[1, 1];
              title = "Eccentricity, Radius and Diameter: radius = $radius, diameter = $diameter (pair $(labels[ends[1]]), $(labels[ends[2]]))")
    sizes = [300 + 200 * e for e in ecc]
    graphplot!(ax, g; pos = pos, node_color = ecc, node_size = ns(sizes), colormap = :viridis,
               nlabels = labels, nlabels_align = (:center, :center), nlabels_color = :white,
               nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    for v in ends
        text!(ax, pos[v]; text = "ecc = $(ecc[v])", offset = (0, 14),
              align = (:center, :bottom), fontsize = 8, color = :red)
    end
    text!(ax, pos[centre]; text = "centre, ecc = $(ecc[centre])", offset = (0, -20),
          align = (:center, :top), fontsize = 8, color = :blue)
    ax.autolimitaspect = 1
    hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000019
md"""
## 12.5  桥节点与弱连带

若删去边 \$(i, j)\$ 后图不再连通，则该边为桥；删去顶点 \$v\$ 后组件数增加，则 \$v\$ 为割点。下图两个六顶点稠密团仅由边 C—J 相连：该边是桥，C 与 J 的间中心度并列最高（0.545），其余顶点为 0。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000020
let
    g, labels = bridge_graph()
    bet = betweenness_centrality(g)
    bv = collect(bet)
    vmax = maximum(bv)
    pos = spring_pos(g; seed = 7)
    ci = findfirst(==("C"), labels)
    ji = findfirst(==("J"), labels)
    fig = Figure(size = (650, 500))
    ax = Axis(fig[1, 1];
              title = "Bridge Nodes and Weak Ties: cut edge C—J, betweenness C = J = $(round(bet[ci]; digits = 3))")
    sizes = [150 + 1800 * v for v in bv]
    colors = [blues_color(v, vmax) for v in bv]
    graphplot!(ax, g; pos = pos, node_color = colors, node_size = ns(sizes), colormap = :Blues,
               nlabels = labels, nlabels_align = (:center, :center), nlabels_color = :white,
               nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    lines!(ax, [pos[ci][1], pos[ji][1]], [pos[ci][2], pos[ji][2]]; color = :red, linewidth = 3)
    ax.autolimitaspect = 1
    hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000021
md"""
## 13.1  团体：极大团与团数

团是完全子图，极大团指不再被其他团包含的团，团数 \$\omega(G)\$ 是最大团的阶。判定是否存在大小不小于 \$k\$ 的团是 NP 完全问题，但枚举全部极大团可按多项式延迟逐个输出。下图在风筝图上枚举所有大小不少于 3 的极大团，颜色给出各极大团的首次归属（重叠顶点属于先出现的团），\$\omega = 4\$。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000022
let
    g, labels = kite_graph()
    cliques = [collect(c) for c in maximal_cliques(g) if length(c) >= 3]
    omega = maximum(length(c) for c in cliques)
    palette = [PALETTE[k] for k in 1:6]
    color_map = Dict{Int,String}()
    for (k, members) in enumerate(cliques)
        for v in members
            get!(color_map, v, palette[((k - 1) % length(palette)) + 1])
        end
    end
    colors = [get(color_map, v, "lightgray") for v in vertices(g)]
    fig = Figure(size = (620, 500))
    ax = Axis(fig[1, 1];
              title = "Maximal Cliques and Clique Number: $(length(cliques)) cliques of size ≥ 3, ω = $omega")
    graphplot!(ax, g; pos = kamada_kawai_pos(g; seed = 1), node_color = colors,
               node_size = ns(420), nlabels = labels, nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000023
md"""
## 13.2  \$k\$-core 与核度

无向图的 \$k\$-core 是极大子图，其中每个顶点度都不小于 \$k\$，可通过反复删除度小于 \$k\$ 的顶点得到；顶点的核度是它所属的最大 \$k\$。下图给出 Zachary 空手道俱乐部（34 顶点、78 边）的 \$k\$-core 分解：核度 1–4 各成一色（依次 1、11、12、10 个顶点），逐层收缩出稠密内核。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000024
let
    g = karate_graph()
    cn = core_number(g)
    levels = sort(unique(cn))
    shades = ["lightgray", PALETTE[1], PALETTE[2], PALETTE[3], PALETTE[4], PALETTE[5]]
    palette = Dict(k => shades[i] for (i, k) in enumerate(levels))
    fig = Figure(size = (660, 540))
    ax = Axis(fig[1, 1]; title = "k-Core Decomposition and Coreness: max coreness = $(maximum(cn))")
    pos = spring_pos(g; seed = 3)
    graphplot!(ax, g; pos = pos, node_color = [palette[cn[v]] for v in vertices(g)],
               node_size = ns(120), edge_color = (0.3, 0.3, 0.3, 0.5),
               node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    elements = [MarkerElement(marker = :circle, color = palette[k], markersize = 8) for k in levels]
    Legend(fig[1, 2], elements, ["$(k)-core" for k in levels]; fontsize = 8, framevisible = false)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000025
md"""
## 13.3  聚类系数

节点聚类系数 \$C_i = 2 T_i / [k_i(k_i - 1)]\$ 是「\$i\$ 的两个邻居彼此也是邻居」的概率；全网平均 \$C = \frac{1}{n}\sum_i C_i\$。下图在 \$n = 15\$、\$k = 4\$、\$p = 0.2\$ 的 WS 图上画出各顶点 \$C_i\$（柱）与全网均值 \$C\$（红色虚线），可见局部聚集并不均匀。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000026
let
    n = 15
    k = 4
    p = 0.2
    rng = MersenneTwister(42)
    g = make_watts_strogatz(n, k, p, rng)
    vals = [node_clustering(g, u) for u in vertices(g)]
    mean_c = clustering_coefficient(g)
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = "Per-Node Clustering Coefficient",
              xlabel = "node index", ylabel = "clustering coefficient")
    ylims!(ax, 0, 1)
    barplot!(ax, 1:n, vals; color = PALETTE[2], alpha = 0.75, label = "per-node")
    hlines!(ax, mean_c; color = :red, linestyle = :dash, label = "C̄ = $(round(mean_c; digits = 3))")
    axislegend(ax; position = :rt)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000027
md"""
## 13.4  传递性

传递性 \$\mathrm{Trans} = 3 \times (\text{三角形数}) / (\text{连通三元组数})\$，即全网闭合三元组所占比例。下图对比两个极端：左图 4 顶点开放三元组（3 个连通三元组、0 个三角形，传递性为 0），右图三角形 \$K_3\$（3 个三元组、1 个三角形，传递性为 1）。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000028
let
    open_g = SimpleGraph(4)
    oidx = Dict("A" => 1, "B" => 2, "C" => 3, "D" => 4)
    for (a, b) in [("A","B"),("A","C"),("B","D")]
        add_edge!(open_g, oidx[a], oidx[b])
    end
    closed_g = SimpleGraph(3)
    for i in 1:3, j in 1:3
        i < j && add_edge!(closed_g, i, j)
    end
    n_tri = div(sum(triangles(open_g)), 3)
    n_triples = sum(degree(open_g, v) * (degree(open_g, v) - 1) ÷ 2 for v in vertices(open_g))
    c_tri = div(sum(triangles(closed_g)), 3)
    c_triples = sum(degree(closed_g, v) * (degree(closed_g, v) - 1) ÷ 2 for v in vertices(closed_g))

    fig = Figure(size = (900, 400))
    ax0 = Axis(fig[1, 1]; title = "$n_triples open triples, $n_tri triangles\ntransitivity = 0")
    pos0 = Point2f[(0, 1), (-1, 0), (1, 0), (-1, -1)]
    graphplot!(ax0, open_g; pos = pos0, node_color = PALETTE[2], node_size = ns(420),
               nlabels = ["A","B","C","D"], nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), arrowshow = false)
    ax0.autolimitaspect = 1; hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)

    ax1 = Axis(fig[1, 2]; title = "$c_triples triples, $c_tri triangle\ntransitivity = 1")
    graphplot!(ax1, closed_g; pos = circular_layout(closed_g), node_color = PALETTE[3],
               node_size = ns(420), edge_color = (0.3, 0.3, 0.3, 0.6), arrowshow = false)
    ax1.autolimitaspect = 1; hidespines!(ax1); hidexdecorations!(ax1); hideydecorations!(ax1)
    fig[0, :] = Label(fig, "Transitivity: Closed versus Open Triples"; fontsize = 15)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000029
md"""
## 13.5  三元分析：16 种有向三元体

从有向图任取三个顶点并保留其间全部弧，得完整三元体。三个顶点间每对有序点对可有「无、正、反」三种状态，理论上 27 种，按同构归并为 16 类（Davis–Newman 编码）。编码三位数字依次为互惠二元体数 \$M\$、非对称二元体数 \$A\$、空二元体数 \$N\$，且 \$M + A + N = 3\$；方向变体以 D、U、C、T 区分。下图画出全部 16 类的弧结构。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000030
let
    fig = Figure(size = (950, 950))
    for (idx, (name, arcs)) in enumerate(TRIAD_TYPES)
        r = div(idx - 1, 4) + 1
        c = mod(idx - 1, 4) + 1
        ax = Axis(fig[r, c])
        dg = SimpleDiGraph(3)
        for (u, v) in arcs
            add_edge!(dg, u, v)
        end
        pos = Point2f[(0, 1), (-0.87, -0.5), (0.87, -0.5)]
        graphplot!(ax, dg; pos = pos, node_color = PALETTE[2], node_size = ns(170),
                   edge_color = (0.3, 0.3, 0.3, 0.8), arrowshow = true, arrowsize = 8)
        ax.title = name
        ax.titlesize = 10
        ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    end
    fig[0, :] = Label(fig, "The 16 Directed Triad Types (M-A-N Code)"; fontsize = 15)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000031
md"""
## 13.6  层次聚类与块模型

给定顶点划分 \$\pi\$，把每个块缩成一个顶点、按块间连边聚合，得到的像矩阵与聚合图称为块模型。下图把 10 顶点路径图按相邻两点一块分为 5 块：左图为按块重排的邻接矩阵（红实线标出块边界），右图为商图（像矩阵的图形式），即一条 5 顶点路径。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000032
let
    g = path_graph_n(10)
    partition = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    order = [v for block in partition for v in block]
    a = zeros(Int, 10, 10)
    for e in edges(g)
        a[src(e), dst(e)] = 1
        a[dst(e), src(e)] = 1
    end
    a = a[order, order]
    q = SimpleGraph(5)
    for i in 1:5, j in 1:5
        if i < j && any(a[x, y] == 1 for x in partition[i] for y in partition[j])
            add_edge!(q, i, j)
        end
    end
    fig = Figure(size = (950, 420))
    ax0 = Axis(fig[1, 1]; title = "Blockmodel: Image Matrix and Quotient Graph: blocks on the diagonal",
               xlabel = "node", ylabel = "node")
    heatmap!(ax0, a; colormap = :Blues)
    for k in 1:4
        vlines!(ax0, 2 * k - 0.5; color = :red, linewidth = 1)
        hlines!(ax0, 2 * k - 0.5; color = :red, linewidth = 1)
    end
    ax1 = Axis(fig[1, 2]; title = "quotient (image) graph")
    graphplot!(ax1, q; pos = circular_layout(q), node_color = PALETTE[2],
               node_size = ns(380), nlabels = [string(i) for i in 1:5],
               nlabels_align = (:center, :center), nlabels_color = :white,
               nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), arrowshow = false)
    ax1.autolimitaspect = 1; hidespines!(ax1); hidexdecorations!(ax1); hideydecorations!(ax1)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000033
md"""
## 13.7  模块性

对划分 \$\pi\$，模块性 \$Q = (|E_{\mathrm{in}}| - |E_{\mathrm{in\text{-}R}}|) / |E|\$，即社区内部边数超出随机重连期望的部分。\$Q\$ 介于 \$-0.5\$ 与 \$1\$ 之间，高分表示良好的群落划分。下图构造 4 块 planted partition（\$n = 160\$，块内连边概率 0.12、块间 0.012）：按真实块划分的 \$Q\$ 明显高于随机打乱标签后的 \$Q\$。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000034
let
    blocks = 4
    n = 160
    p_in = 0.12
    p_out = 0.012
    seed = 42
    size = n ÷ blocks
    probs = [[i == j ? p_in : p_out for j in 1:blocks] for i in 1:blocks]
    rng = MersenneTwister(seed)
    g = SimpleGraph(n)
    membership = [div(i - 1, size) + 1 for i in 1:n]
    for i in 1:n, j in 1:n
        if i < j && rand(rng) < probs[membership[i]][membership[j]]
            add_edge!(g, i, j)
        end
    end
    perm = randperm(rng, n)
    random_membership = zeros(Int, n)
    for b in 0:(blocks - 1)
        for idx in (b * size + 1):((b + 1) * size)
            random_membership[perm[idx]] = b + 1
        end
    end
    q_true = modularity(g, membership)
    q_rand = modularity(g, random_membership)
    fig = Figure(size = (660, 540))
    ax = Axis(fig[1, 1];
              title = "Modularity of a Planted Partition: Q = $(round(q_true; digits = 3)) (planted) vs $(round(q_rand; digits = 3)) (random)")
    pos = spring_pos(g; seed = seed)
    graphplot!(ax, g; pos = pos, node_color = membership, node_size = ns(28),
               colormap = :viridis, edge_color = (0.5, 0.5, 0.5, 0.3),
               node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000035
md"""
## 14.1  组件与孤点

组件是内部相连而与其他顶点断开的顶点集，孤点是度为 0、自成一个大小为 1 的组件的顶点。下图取 \$n = 120\$、\$p = 0.035\$ 的稀疏 \$G(n, p)\$：着色部分为巨连通团，灰色为其余组件与孤点，标题给出组件数与孤点个数。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000036
let
    n = 120
    p = 0.035
    seed = 42
    rng = MersenneTwister(seed)
    g = make_random_graph(n, p, rng)
    comps = sort(connected_components(g); by = length, rev = true)
    giant = Set(comps[1])
    isolates = [v for v in vertices(g) if degree(g, v) == 0]
    fig = Figure(size = (680, 540))
    ax = Axis(fig[1, 1])
    pos = spring_pos(g; seed = seed)
    colors = [v in giant ? PALETTE[2] : "lightgray" for v in vertices(g)]
    graphplot!(ax, g; pos = pos, node_color = colors, node_size = ns(36),
               edge_color = (0.5, 0.5, 0.5, 0.3), node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    sizes = [length(c) for c in comps[1:min(8, end)] if length(c) > 1]
    size_str = join(sizes, ", ")
    ax.title = "Components, Isolates and the Giant Component\n$(length(comps)) components [$size_str], $(length(isolates)) isolates"
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000037
md"""
## 14.2  核心与周边

核心是嵌入在连贯子图中的顶点集，周边是松散连接的顶点集；取 \$k\$-core 时可令核心为属于最高层 \$k\$-core 的顶点，其余为周边。下图在空手道俱乐部上按核度重排邻接矩阵（左，红实线分出核心）并给出按核度排序的柱状分布（右）。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000038
let
    g = karate_graph()
    cn = core_number(g)
    order = sort(vertices(g); by = v -> (-cn[v], v))
    a = zeros(Int, 34, 34)
    for e in edges(g)
        a[src(e), dst(e)] = 1
        a[dst(e), src(e)] = 1
    end
    a = a[order, order]
    split = count(v -> cn[v] == maximum(cn), vertices(g))

    fig = Figure(size = (950, 440))
    ax0 = Axis(fig[1, 1]; title = "Core / Periphery Structure: sorted by coreness",
               xticksvisible = false, yticksvisible = false,
               xticklabelsvisible = false, yticklabelsvisible = false)
    heatmap!(ax0, a; colormap = :Blues)
    hlines!(ax0, split - 0.5; color = :red, linewidth = 1)
    vlines!(ax0, split - 0.5; color = :red, linewidth = 1)
    ax1 = Axis(fig[1, 2]; title = "core = $split nodes of $(length(order))",
               xlabel = "node (coreness order)", ylabel = "coreness",
               xticksvisible = false, xticklabelsvisible = false)
    barplot!(ax1, eachindex(order), [cn[v] for v in order]; color = PALETTE[2])
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000039
md"""
## 14.3  密度

无向图密度 \$D(G) = 2m / [n(n - 1)] \in [0, 1]\$，\$D = 1\$ 即完全图。下图固定 \$n = 14\$，比较 \$p = 0.1, 0.35, 1.0\$ 的三个 \$G(n, p)\$：边数 \$m\$ 与密度 \$D\$ 同步上升，右端为完全图。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000040
let
    n = 14
    ps = (0.1, 0.35, 1.0)
    seed = 42
    fig = Figure(size = (1100, 380))
    for (idx, p) in enumerate(ps)
        g = make_random_graph(n, p, MersenneTwister(seed))
        ax = Axis(fig[1, idx];
                  title = "p = $p: D = $(round(Graphs.density(g); digits = 2)), m = $(ne(g))")
        graphplot!(ax, g; pos = spring_pos(g; seed = seed), node_color = PALETTE[2],
                   node_size = ns(110), edge_color = (0.3, 0.3, 0.3, 0.6),
                   node_strokewidth = 0.0, arrowshow = false)
        ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    end
    fig[0, :] = Label(fig, "Graph Density D = 2m / n(n-1)"; fontsize = 15)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000041
md"""
## 14.4  完全有向图

\$n\$ 个顶点的完全有向图每对顶点双向都有弧，共 \$n(n - 1)\$ 条弧；密度与互惠性同时取到 1，是密度与互惠计算的分母基准。下图取 \$n = 5\$，箭头表示弧的方向。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000042
let
    n = 5
    g = make_complete_digraph(n)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = "Complete Directed Graph")
    draw_graph!(ax, g, circular_layout(g); node_color = PALETTE[3], node_size = ns(1000),
                label_vec = [string(v - 1) for v in vertices(g)], arrows = true)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000043
md"""
## 14.5  互惠性

有向图的互惠性 \$R\$ 是双向成对的弧占全部弧的比例，度量关系是否对等。下图 6 顶点示例有向图共 13 条弧、8 条成对，\$R = 8/13 \approx 0.615\$；红线标出互惠弧对（每条无向对只画一次），灰色为单向弧。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000044
let
    g, labels = reciprocity_graph()
    mutual = [(src(e), dst(e)) for e in edges(g) if has_edge(g, dst(e), src(e))]
    r = reciprocity_directed(g)
    pos = kamada_kawai_pos(g; seed = 4)
    fig = Figure(size = (620, 500))
    ax = Axis(fig[1, 1];
              title = "Reciprocity of a Directed Graph: R = $(round(r; digits = 3)) ($(length(mutual)) of $(ne(g)) arcs mutual)")
    graphplot!(ax, g; pos = pos, node_color = PALETTE[2], node_size = ns(430),
               nlabels = labels, nlabels_align = (:center, :center), nlabels_color = :white,
               nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.5, 0.5, 0.5, 0.5), arrowshow = true, arrowsize = 10)
    seen_pairs = Set{Tuple{Int,Int}}()
    for (u, v) in mutual
        pair = (min(u, v), max(u, v))
        pair in seen_pairs && continue
        push!(seen_pairs, pair)
        lines!(ax, [pos[u][1], pos[v][1]], [pos[u][2], pos[v][2]]; color = :red, linewidth = 2.2)
    end
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000045
md"""
## 14.6  隶属网络与双模网络

双模网络由二分图 \$B = (V_1, V_2, E)\$ 表示，边只连接分属两集的顶点。下图左为 6 个行动者对 4 个事件的隶属网络（11 条隶属边，二分密度 0.458），右为投影到行动者一侧的单模网络（9 条边，密度 0.60）：行动者之间的边权等于共同参加的事件数，红字标出线倍数不小于 2 的边。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000046
let
    b = SimpleGraph(10)
    people = collect(1:6)
    for (a, ev) in [(1,7),(1,8),(2,8),(2,9),(3,9),(3,10),
                    (4,7),(4,10),(5,8),(5,9),(6,10)]
        add_edge!(b, a, ev)
    end
    p, _ = bipartite_projection(b, people)
    pos0 = bipartite_pos(b, people)
    pos1 = circular_layout(p)
    weights = Dict{Tuple{Int,Int},Int}()
    for e in edges(p)
        u, v = src(e), dst(e)
        w = length(intersect(neighbors(b, u), neighbors(b, v)))
        weights[(min(u, v), max(u, v))] = w
    end
    fig = Figure(size = (1000, 440))
    ax0 = Axis(fig[1, 1]; title = "two-mode: $(length(people)) actors × 4 events")
    colors0 = [v in people ? PALETTE[2] : PALETTE[4] for v in vertices(b)]
    graphplot!(ax0, b; pos = pos0, node_color = colors0, node_size = ns(340),
               nlabels = [string(v) for v in vertices(b)], nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    ax0.autolimitaspect = 1; hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)

    ax1 = Axis(fig[1, 2]; title = "projection: labels = shared events (1 omitted)")
    graphplot!(ax1, p; pos = pos1, node_color = PALETTE[2],
               node_size = ns([150 + 320 * degree(p, v) for v in vertices(p)]),
               nlabels = [string(v) for v in vertices(p)], nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    for (uv, w) in weights
        w < 2 && continue
        u, v = uv
        mid = Point2f((pos1[u][1] + pos1[v][1]) / 2, (pos1[u][2] + pos1[v][2]) / 2)
        text!(ax1, mid; text = string(w), align = (:center, :center), fontsize = 8, color = :red)
    end
    ax1.autolimitaspect = 1; hidespines!(ax1); hidexdecorations!(ax1); hideydecorations!(ax1)
    fig[0, :] = Label(fig, "Bipartite Graph and One-Mode Projection"; fontsize = 15)
    fig
end

# ╔═╡ c17a0000-0000-4000-8000-000000000047
md"""
## 14.7  同嗜性

同嗜性指顶点更可能与特征相似者相连；用类别属性相关系数 \$\rho = \mathrm{Corr}(a_u, a_v)\$ 在边两端度量，取值范围 \$[-1, 1]\$。下图构造 \$n = 60\$ 的两群顶点：群内连边概率 0.14、群间 0.01，颜色表示所属群体，同群连边明显多于跨群连边，\$\rho\$ 为正。
"""

# ╔═╡ c17a0000-0000-4000-8000-000000000048
let
    n = 60
    p_same = 0.14
    p_diff = 0.01
    seed = 42
    half = n ÷ 2
    rng = MersenneTwister(seed)
    g = SimpleGraph(n)
    for i in 1:n, j in 1:n
        if i < j
            same = (i <= half) == (j <= half)
            if rand(rng) < (same ? p_same : p_diff)
                add_edge!(g, i, j)
            end
        end
    end
    rho = attribute_assortativity(g, [i <= half ? 0 : 1 for i in 1:n])
    m_same = count(e -> (src(e) <= half) == (dst(e) <= half), edges(g))
    cross = ne(g) - m_same
    fig = Figure(size = (660, 540))
    ax = Axis(fig[1, 1];
              title = "Homophily and Assortativity: ρ = $(round(rho; digits = 3)) ($m_same within / $cross across)")
    pos = spring_pos(g; seed = seed)
    colors = [v <= half ? PALETTE[4] : PALETTE[1] for v in vertices(g)]
    graphplot!(ax, g; pos = pos, node_color = colors, node_size = ns(90),
               edge_color = (0.5, 0.5, 0.5, 0.3), node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    fig
end

# ╔═╡ Cell order:
# ╟─c17a0000-0000-4000-8000-000000000001
# ╠═c17a0000-0000-4000-8000-000000000002
# ╟─c17a0000-0000-4000-8000-000000000003
# ╠═c17a0000-0000-4000-8000-000000000004
# ╟─c17a0000-0000-4000-8000-000000000005
# ╠═c17a0000-0000-4000-8000-000000000006
# ╟─c17a0000-0000-4000-8000-000000000007
# ╠═c17a0000-0000-4000-8000-000000000008
# ╟─c17a0000-0000-4000-8000-000000000009
# ╠═c17a0000-0000-4000-8000-000000000010
# ╟─c17a0000-0000-4000-8000-000000000011
# ╠═c17a0000-0000-4000-8000-000000000012
# ╟─c17a0000-0000-4000-8000-000000000013
# ╠═c17a0000-0000-4000-8000-000000000014
# ╟─c17a0000-0000-4000-8000-000000000015
# ╠═c17a0000-0000-4000-8000-000000000016
# ╟─c17a0000-0000-4000-8000-000000000017
# ╠═c17a0000-0000-4000-8000-000000000018
# ╟─c17a0000-0000-4000-8000-000000000019
# ╠═c17a0000-0000-4000-8000-000000000020
# ╟─c17a0000-0000-4000-8000-000000000021
# ╠═c17a0000-0000-4000-8000-000000000022
# ╟─c17a0000-0000-4000-8000-000000000023
# ╠═c17a0000-0000-4000-8000-000000000024
# ╟─c17a0000-0000-4000-8000-000000000025
# ╠═c17a0000-0000-4000-8000-000000000026
# ╟─c17a0000-0000-4000-8000-000000000027
# ╠═c17a0000-0000-4000-8000-000000000028
# ╟─c17a0000-0000-4000-8000-000000000029
# ╠═c17a0000-0000-4000-8000-000000000030
# ╟─c17a0000-0000-4000-8000-000000000031
# ╠═c17a0000-0000-4000-8000-000000000032
# ╟─c17a0000-0000-4000-8000-000000000033
# ╠═c17a0000-0000-4000-8000-000000000034
# ╟─c17a0000-0000-4000-8000-000000000035
# ╠═c17a0000-0000-4000-8000-000000000036
# ╟─c17a0000-0000-4000-8000-000000000037
# ╠═c17a0000-0000-4000-8000-000000000038
# ╟─c17a0000-0000-4000-8000-000000000039
# ╠═c17a0000-0000-4000-8000-000000000040
# ╟─c17a0000-0000-4000-8000-000000000041
# ╠═c17a0000-0000-4000-8000-000000000042
# ╟─c17a0000-0000-4000-8000-000000000043
# ╠═c17a0000-0000-4000-8000-000000000044
# ╟─c17a0000-0000-4000-8000-000000000045
# ╠═c17a0000-0000-4000-8000-000000000046
# ╟─c17a0000-0000-4000-8000-000000000047
# ╠═c17a0000-0000-4000-8000-000000000048

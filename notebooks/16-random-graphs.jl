### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ c16a0000-0000-4000-8000-000000000001
md"""
## 依赖导入

本章对应《随机图》一章：从 Erdős–Rényi 随机图出发，讨论度分布、连通性阈值与最短路径，再介绍 Watts–Strogatz 小世界网络与 Barabási–Albert 无标度网络。全部图示均为交互式内联渲染，固定随机种子以保证与书稿插图一致。

- `Graphs`：图结构与 `erdos_renyi`、`barabasi_albert` 等生成器；
- `CairoMakie` + `GraphMakie`：图形与网络可视化；
- `Random`、`Statistics`、`Distributions`：抽样、统计量与 Poisson 分布；
- 辅助函数（随机图构造、BFS/Dijkstra、聚类系数、布局与绘图封装）内联于下方「算法与绘图辅助」单元，使本笔记本可独立运行。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000002
begin
    using CairoMakie
    using GraphMakie
    using GraphMakie.NetworkLayout
    using Graphs
    using Random
    using Statistics
    using LinearAlgebra
    using Distributions
end

# ╔═╡ c16a0000-0000-4000-8000-000000000003
md"""
## 全局绘图配置

调用书稿统一的 `book_theme!()`：白底、字号 13、隐藏上／右坐标轴脊线并打开浅灰网格。该单元只需运行一次。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000004
let
    book_theme!()
    nothing
end

# ╔═╡ c16a0000-0000-4000-8000-000000000005
md"""
## 算法与绘图辅助（一）：主题、布局与图构造

包含绘图主题、配色板 `PALETTE`、节点尺寸换算 `ns`、圆形／弹簧布局、`draw_graph!` 封装，以及环格、WS 小世界、正则图、随机图等基础图构造。随机数一律由调用方显式传入 `rng`，避免依赖全局随机状态。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000006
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

    function spring_pos(g::AbstractGraph; seed::Integer = 42)
        return Vector{Point2f}(spring(g; seed = seed))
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

    function adjacent_edges(n::Integer, halfk::Integer)
        edges = Tuple{Int,Int}[]
        for i in 0:(n - 1)
            for j in (i + 1):(i + halfk)
                push!(edges, (i, j % n))
            end
        end
        return edges
    end

    function all_pairs_undirected(n::Integer)
        edges = Tuple{Int,Int}[]
        for i in 0:(n - 1), j in 0:(n - 1)
            if i < j
                push!(edges, (i, j))
            end
        end
        return edges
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

    function make_random_graph(n::Integer, p::Real, rng::AbstractRNG)
        g = SimpleGraph(Int(n))
        for (u, v) in all_pairs_undirected(n)
            if rand(rng) < p
                add_edge!(g, u + 1, v + 1)
            end
        end
        return g
    end

    function make_m_graph(n::Integer, m::Integer, rng::AbstractRNG)
        pairs = all_pairs_undirected(n)
        idx = randperm(rng, length(pairs))[1:Int(m)]
        g = SimpleGraph(Int(n))
        for i in idx
            u, v = pairs[i]
            add_edge!(g, u + 1, v + 1)
        end
        return g
    end

    function opposite_edges(n::Integer)
        out = Tuple{Int,Int}[]
        for i in 0:(n - 1)
            push!(out, (i, (i + n ÷ 2) % n))
        end
        return out
    end

    function make_regular_graph(n::Integer, k::Integer)
        a, b = divrem(k, 2)
        g = SimpleGraph(Int(n))
        for (u, v) in adjacent_edges(n, a)
            add_edge!(g, u + 1, v + 1)
        end
        if b != 0
            isodd(n) && throw(ArgumentError("Can not make a regular graph"))
            for (u, v) in opposite_edges(n)
                add_edge!(g, u + 1, v + 1)
            end
        end
        return g
    end

    # ER G(n, p)：大 n 时用 Graphs 内置实现，比逐对循环快
    make_random_graph_gnp(n::Integer, p::Real, rng::AbstractRNG) = erdos_renyi(n, p; rng = rng)

    function polyfit(x, y)
        X = [ones(length(x)) x]
        β = X \ y
        return β[2], β[1]
    end
end

# ╔═╡ c16a0000-0000-4000-8000-000000000007
md"""
## 算法与绘图辅助（二）：遍历、路径、聚类与度分布

`reachable_nodes_bfs` 与 `reachable_nodes_precheck` 分别用于分层可达集与连通块规模；`shortest_path_dijkstra` 在单位权图上按层扫给出跳数；`prob_connected` 估计连通频率；`estimate_path_length` 用随机点对采样估计特征路径长度；`node_clustering` 与 `clustering_coefficient` 给出局部与全网平均聚类系数。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000008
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

    function reachable_nodes_precheck(g::AbstractGraph, start::Integer)
        seen = Set{Int}()
        stack = [start]
        while !isempty(stack)
            node = pop!(stack)
            if !(node in seen)
                push!(seen, node)
                nbrs = setdiff(Set(neighbors(g, node)), seen)
                append!(stack, collect(nbrs))
            end
        end
        return seen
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

    is_connected(g::AbstractGraph) = length(reachable_nodes_bfs(g, first(vertices(g)))) == nv(g)

    function prob_connected(n::Integer, p::Real, iters::Integer, rng::AbstractRNG)
        hits = 0
        for _ in 1:iters
            g = make_random_graph(n, p, rng)
            is_connected(g) && (hits += 1)
        end
        return hits / iters
    end

    function characteristic_path_length(g::AbstractGraph)
        total = 0
        count = 0
        for s in vertices(g)
            dist = shortest_path_dijkstra(g, s)
            for d in values(dist)
                total += d
                count += 1
            end
        end
        return count == 0 ? NaN : total / count
    end

    function sample_path_lengths(g::AbstractGraph, rng::AbstractRNG; trials::Integer = 1000)
        nodes = collect(vertices(g))
        length(nodes) < 2 && return Int[]
        dist = Dict(s => shortest_path_dijkstra(g, s) for s in nodes)
        lengths = Int[]
        for _ in 1:trials
            u = nodes[rand(rng, eachindex(nodes))]
            v = nodes[rand(rng, eachindex(nodes))]
            if u != v && haskey(dist[u], v)
                push!(lengths, dist[u][v])
            end
        end
        return lengths
    end

    function estimate_path_length(g::AbstractGraph, rng::AbstractRNG; trials::Integer = 1000)
        ls = sample_path_lengths(g, rng; trials = trials)
        return isempty(ls) ? NaN : mean(ls)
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
end

# ╔═╡ c16a0000-0000-4000-8000-000000000009
md"""
## 11.1  图与网络：Erdős–Rényi 随机图

图由顶点集与边集构成。Erdős–Rényi 模型有两种等价写法：\$G(n, p)\$ 对每个顶点对独立地以概率 \$p\$ 连边；\$G(n, M)\$ 从所有可能边中均匀抽取固定条数 \$M\$。下方两图分别取 \$n = 10\$、\$p = 0.3\$ 与 \$n = 10\$、\$M = 15\$，顶点按圆形布局摆放，标签为 0 起始编号。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000010
let
    rng = MersenneTwister(42)
    g = make_random_graph(10, 0.3, rng)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = "Erdős–Rényi G(n, p)")
    draw_graph!(ax, g, circular_layout(g); node_color = PALETTE[4], node_size = ns(1000),
                label_vec = [string(v - 1) for v in vertices(g)])
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000011
let
    rng = MersenneTwister(42)
    g = make_m_graph(10, 15, rng)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = "Erdős–Rényi G(n, m)")
    draw_graph!(ax, g, circular_layout(g); node_color = PALETTE[5], node_size = ns(1000),
                label_vec = [string(v - 1) for v in vertices(g)])
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000012
md"""
## 11.2  度分布与 Poisson 极限

固定顶点 \$v\$ 的度是其余 \$n - 1\$ 个顶点各自连边与否之和，精确服从二项分布 \$\mathrm{Bin}(n - 1, p)\$。当 \$n \to \infty\$ 且平均度 \$(n - 1)p \to \lambda\$ 保持有限时，由 Poisson 极限定理 \$\deg(v) \xrightarrow{d} \mathrm{Pois}(\lambda)\$。下图取 \$n = 2000\$、\$\lambda = 4\$：柱为经验度分布，曲线为均值 4 的 Poisson 概率质量函数，两者几乎重合。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000013
let
    n = 2000
    mean_degree = 4
    rng = MersenneTwister(42)
    p = mean_degree / (n - 1)
    g = make_random_graph_gnp(n, p, rng)
    degs = [degree(g, v) for v in vertices(g)]
    maxdeg = max(maximum(degs), floor(Int, mean_degree * 3))
    ks = collect(0:Int(maxdeg))
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = "ER Degree: Binomial → Poisson",
              xlabel = "degree k", ylabel = "relative frequency")
    hist!(ax, degs; bins = -0.5:(ks[end] + 1.5), normalization = :pdf,
          color = (0.6, 0.7, 0.9), label = "empirical")
    pois = [pdf(Poisson((n - 1) * p), k) for k in ks]
    scatterlines!(ax, ks, pois; marker = :circle, markersize = 4,
                 color = PALETTE[1], label = "Poisson((n-1)p)")
    vlines!(ax, mean(degs); color = :red, linestyle = :dash,
            label = "E[D]=$(round(mean(degs); digits = 2))")
    axislegend(ax; position = :rt)
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000014
md"""
## 11.3  连通性与阈值

孤立顶点数 \$N_0\$ 的期望为 \$n(1 - p)^{n - 1}\$；在阈值 \$p^* = \ln n / n\$ 附近，连通概率呈锐利的 S 形相变。下图对 \$n = 15\$ 的 \$G(n, p)\$ 在每个 \$p\$ 上独立抽样 200 次，统计连通频率，红色虚线标出 \$p^* = \ln n / n \approx 0.181\$。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000015
let
    n = 15
    iters = 200
    rng = MersenneTwister(42)
    ps = (0.02, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
    probs = [prob_connected(n, p, iters, rng) for p in ps]
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = "P(connected) for G(n, p)",
              xlabel = "edge probability p", ylabel = "fraction connected")
    ylims!(ax, -0.05, 1.05)
    scatterlines!(ax, collect(ps), probs; marker = :circle, color = PALETTE[1],
                 label = "empirical (n=$n, iters=$iters)")
    threshold = log(n) / n
    vlines!(ax, threshold; color = :red, linestyle = :dash, linewidth = 1,
            label = "p=ln n/n≈$(round(threshold; digits = 3))")
    axislegend(ax; position = :lb)
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000016
md"""
## 11.4  连通块规模

同一相变窗口里，最大连通块从零膨胀到吞并全图。取 \$n = 60\$、\$p = 0.04\$ 的稀疏随机图，从每个顶点出发做 DFS 可达集统计，直方图给出各连通块（按顶点视角计权）的规模分布：绝大多数顶点落在一个巨连通块内，其余是零星小团。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000017
let
    n = 60
    p = 0.04
    rng = MersenneTwister(42)
    g = make_random_graph(n, p, rng)
    sizes = [length(reachable_nodes_precheck(g, s)) for s in vertices(g)]
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = "Component Size via DFS Reachability",
              xlabel = "reachable-set size (nodes)", ylabel = "count")
    xlims!(ax, 0, n + 1)
    hist!(ax, sizes; bins = 0.5:(n + 0.5), color = PALETTE[1],
          strokewidth = 1, strokecolor = :black)
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000018
md"""
## 11.5  最短路径：BFS 可达集

无向图中两顶点的测地距离 \$d(u, v)\$ 是最短路径的边数。从源点出发按 BFS 逐层扩展，可在 \$O(n + m)\$ 内求出全部可达顶点。下图取 \$n = 30\$、\$p = 0.05\$，红色为从 0 号顶点可达的分量，灰色为不可达部分。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000019
let
    n = 30
    p = 0.05
    rng = MersenneTwister(7)
    start = 0
    g = make_random_graph(n, p, rng)
    seen = reachable_nodes_bfs(g, start + 1)
    colors = [v in seen ? :red : (0.75, 0.75, 0.75) for v in vertices(g)]
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = "BFS Reachable Component — |reach(start=$start)| = $(length(seen))")
    draw_graph!(ax, g, circular_layout(g); node_color = colors, node_size = ns(900),
                label_vec = [string(v - 1) for v in vertices(g)])
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000020
md"""
## 11.6  全源最短路径距离矩阵

对 \$n = 12\$、\$k = 4\$ 的环形格，逐源点计算最短跳数，得到 \$12 \times 12\$ 的距离矩阵，以热图显示；标题同时给出全图平均特征路径长度 \$L\$。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000021
let
    n = 12
    k = 4
    g = make_ring_lattice(n, k)
    matrix = zeros(Int, n, n)
    for u in vertices(g)
        dist = shortest_path_dijkstra(g, u)
        for v in vertices(g)
            matrix[u, v] = get(dist, v, -1)
        end
    end
    meanlen = characteristic_path_length(g)
    fig = Figure(size = (600, 500))
    ax = Axis(fig[1, 1];
              title = "All-Pairs Shortest-Path Distances\nring lattice G($n,$k) · mean L = $(round(meanlen; digits = 2))",
              xlabel = "target v", ylabel = "source u",
              xticks = (1:n, string.(0:(n - 1))), yticks = (1:n, string.(0:(n - 1))))
    hm = heatmap!(ax, matrix; colormap = :magma)
    Colorbar(fig[1, 2], hm; label = "hops")
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000022
md"""
## 11.7  Dijkstra 分层

带权图（社交强度、路网里程）用 Dijkstra 算法：每次取当前距离最小的顶点松弛其邻边，复杂度 \$O((n + m)\log n)\$。下图在 \$n = 15\$、\$k = 4\$ 的环形格上以 0 号顶点为源，节点颜色表示从源点累计的最短跳数。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000023
let
    n = 15
    k = 4
    source = 0
    g = make_ring_lattice(n, k)
    dist = shortest_path_dijkstra(g, source + 1)
    colors = Float64[get(dist, v, -1) for v in vertices(g)]
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = "Shortest-Path Levels (Dijkstra)")
    pos = circular_layout(g)
    gp = graphplot!(ax, g; pos = pos, node_color = colors, node_size = ns(900),
                    colormap = :viridis, edge_color = (0.3, 0.3, 0.3, 0.4), arrowshow = false)
    graphplot!(ax, g; pos = pos, node_color = :transparent, node_size = ns(900),
               nlabels = [string(v - 1) for v in vertices(g)],
               nlabels_align = (:center, :center), nlabels_color = :white,
               nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = :transparent, arrowshow = false)
    Colorbar(fig[1, 2], gp; label = "hops from source")
    ax.autolimitaspect = 1
    hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000024
md"""
## 11.8  环形格与正则图

环形格 \$G(n, k)\$ 把 \$n\$ 个顶点排成环，每个顶点与两侧各 \$k/2\$ 个近邻相连，是 \$k\$-正则图，也是 Watts–Strogatz 模型重连概率 \$p = 0\$ 的起点。正则图每点度相同，结构高度规则。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000025
let
    n = 12
    k = 4
    g = make_ring_lattice(n, k)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = "Ring Lattice G(n, k)")
    draw_graph!(ax, g, circular_layout(g); node_color = PALETTE[1], node_size = ns(900),
                label_vec = [string(v - 1) for v in vertices(g)],
                edge_color = (0.3, 0.3, 0.3, 0.6))
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000026
let
    n = 10
    k = 3
    g = make_regular_graph(n, k)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = "Regular Graph")
    draw_graph!(ax, g, circular_layout(g); node_color = PALETTE[5], node_size = ns(1000),
                label_vec = [string(v - 1) for v in vertices(g)])
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000027
md"""
## 11.9  Watts–Strogatz 重连

以概率 \$p\$ 把环格中每条边的一端改接到随机选取的非近邻顶点，顶点数与边数保持不变：\$p = 0\$ 回到环格，\$p = 1\$ 近似随机图。同一 \$n = 10\$、\$k = 4\$ 环格在 \$p = 0, 0.2, 1.0\$ 下的形态演变如下。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000028
let
    n = 10
    k = 4
    rng = MersenneTwister(42)
    ps = collect((0.0, 0.2, 1.0))
    fig = Figure(size = (400 * length(ps), 400))
    for (idx, p) in enumerate(ps)
        g = make_watts_strogatz(n, k, p, rng)
        ax = Axis(fig[1, idx]; title = "p = $p")
        draw_graph!(ax, g, circular_layout(g); node_color = "red", node_size = ns(200),
                    label_vec = [string(v - 1) for v in vertices(g)],
                    nlabels_color = :white, nlabels_fontsize = 9)
    end
    fig[0, :] = Label(fig, "Watts-Strogatz Rewiring"; fontsize = 15)
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000029
md"""
## 11.10  小世界实验：\$C(p)\$ 与 \$L(p)\$

用两个全网指标刻画小世界效应：平均聚类系数 \$C\$ 与特征路径长度 \$L\$。重连后 \$C(p) \approx C(0)(1 - p)^3\$ 缓慢衰减，而 \$L(p)\$ 很快塌缩到 \$\ln n\$ 量级；两者之间的落差即小世界窗口。下图取 \$n = 100\$、\$k = 10\$，每个 \$p\$ 重复 3 次取均值，纵轴为相对 \$p = 0\$ 的归一化值，横轴为对数刻度。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000030
let
    n = 100
    k = 10
    iters = 3
    rng = MersenneTwister(42)
    ps = collect((0.0001, 0.001, 0.01, 0.1, 1.0))
    res = zeros(Float64, length(ps), 2)
    for (i, p) in enumerate(ps)
        cs = Float64[]; ls = Float64[]
        for _ in 1:iters
            g = make_watts_strogatz(n, k, p, rng)
            push!(cs, clustering_coefficient(g))
            push!(ls, characteristic_path_length(g))
        end
        res[i, 1] = mean(ls)
        res[i, 2] = mean(cs)
    end
    length_res = res[:, 1] ./ res[1, 1]
    coeff_res = res[:, 2] ./ res[1, 2]
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = "Normalized clustering coefficient and path length",
              xlabel = "Rewiring probability (p)", xscale = log10)
    xlims!(ax, 0.00009, 1.1)
    ylims!(ax, -0.01, 1.01)
    scatterlines!(ax, ps, coeff_res; marker = :rect, color = PALETTE[1], label = "C(p) / C(0)")
    scatterlines!(ax, ps, length_res; marker = :circle, color = PALETTE[2], label = "L(p) / L(0)")
    axislegend(ax; position = :lb)
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000031
md"""
## 11.11  采样估计特征路径长度

全源计算特征路径长度代价为 \$O(n^2)\$。改用随机点对采样：随机抽取节点对并求其最短跳数，取均值作为 \$L\$ 的估计。下图取 \$n = 80\$、\$k = 10\$，每个 \$p\$ 重复 3 次、每次采样 400 对，曲线形态与全源计算一致。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000032
let
    n = 80
    k = 10
    iters = 3
    trials = 400
    rng = MersenneTwister(42)
    ps = collect((0.001, 0.01, 0.1, 1.0))
    ls = Float64[]
    for p in ps
        vals = Float64[]
        for _ in 1:iters
            g = make_watts_strogatz(n, k, p, rng)
            push!(vals, estimate_path_length(g, rng; trials = trials))
        end
        push!(ls, mean(vals))
    end
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = "Sampled Characteristic Path Length L(p)",
              xlabel = "rewiring probability p", ylabel = "mean path length", xscale = log10)
    scatterlines!(ax, ps, ls; marker = :circle, color = PALETTE[1],
                 label = "sampled (trials=$trials, iters=$iters)")
    axislegend(ax; position = :lb)
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000033
md"""
## 11.12  无标度与优先连接：BA 模型

Barabási–Albert 模型从 \$m\$ 个全连通顶点开始，每一步加入一个新顶点并向现有图中 \$m\$ 个顶点连边，选择概率正比于当前度 \$P(v) = d_v / \sum_u d_u\$。渐近度分布服从幂律 \$P(\deg = k) \sim k^{-\gamma}\$，\$\gamma = 3\$。左图为 \$n = 300\$、\$m = 2\$ 的生成图，节点大小与颜色随度增大，枢纽清晰可辨；右图为 \$n = 1000\$ 的 PMF 与 CCDF，并在 \$k \ge 3\$ 且 \$\mathrm{CCDF} \ge 0.01\$ 的窗口对 CCDF 做双对数最小二乘拟合。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000034
let
    n = 1000
    n_draw = 300
    m = 2
    kmin = 3
    ccdf_cut = 0.01
    seed = 42
    show_g = barabasi_albert(n_draw, m; seed = seed + 1)
    g = barabasi_albert(n, m; seed = seed)
    support, pmf, ccdf = pmf_ccdf([degree(g, v) for v in vertices(g)])
    tail = support .>= kmin
    fit = tail .& (ccdf .>= ccdf_cut)
    xf = log.(Float64.(support[fit])); yf = log.(ccdf[fit])
    slope, intercept = polyfit(xf, yf)
    degv = [degree(show_g, v) for v in vertices(show_g)]
    fig = Figure(size = (1000, 420))
    ax0 = Axis(fig[1, 1]; title = "structure: n = $n_draw, m = $m, hubs stand out")
    pos = spring_pos(show_g; seed = seed)
    sizes = [4 + 8 * degv[v] for v in vertices(show_g)]
    graphplot!(ax0, show_g; pos = pos, node_color = degv, node_size = ns(sizes),
               colormap = :viridis, edge_color = (0.5, 0.5, 0.5, 0.3),
               node_strokewidth = 0.0, arrowshow = false)
    ax0.autolimitaspect = 1; hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)
    ax1 = Axis(fig[1, 2]; title = "Barabási–Albert Scale-Free Graph",
               xscale = log10, yscale = log10,
               xlabel = "degree k (log), fit window k ≥ $kmin, CCDF ≥ $ccdf_cut",
               ylabel = "P(D = k), P(D ≥ k)")
    scatter!(ax1, support[tail], pmf[tail]; markersize = 2.5, alpha = 0.45,
             color = PALETTE[2], label = "PMF (n = $n)")
    scatter!(ax1, support[tail], ccdf[tail]; markersize = 2.5, marker = :rect,
             color = PALETTE[2], label = "CCDF")
    lines!(ax1, support[fit], exp(intercept) .* Float64.(support[fit]) .^ slope;
           color = :black, label = "CCDF fit $(round(slope; digits = 2)) ⇒ γ≈$(round(1 - slope; digits = 1))")
    axislegend(ax1; position = :lb, fontsize = 8)
    fig
end

# ╔═╡ c16a0000-0000-4000-8000-000000000035
md"""
## 11.13  重尾分布与 CCDF

幂律尾部样本稀少，直方图噪声很大，实践中改用互补累积分布函数 \$\mathrm{CCDF}(k) = P(\deg \ge k)\$：它累加所有不小于 \$k\$ 的取值，在双对数坐标下仍是直线，且斜率比 PMF 平缓 1。下图比较 \$n = 2000\$ 的 BA 图与 \$n = 2000\$、平均度 4 的 ER 图：BA 的 CCDF 近似直线（幂律尾），ER 向下弯曲（指数尾）；散点为 PMF。
"""

# ╔═╡ c16a0000-0000-4000-8000-000000000036
let
    n = 2000
    m = 2
    mean_degree = 4
    seed = 42
    ba_g = barabasi_albert(n, m; seed = seed)
    ba = [degree(ba_g, v) for v in vertices(ba_g)]
    er_g = make_random_graph_gnp(n, mean_degree / (n - 1), MersenneTwister(seed + 1))
    er = [degree(er_g, v) for v in vertices(er_g)]
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = "PMF vs CCDF on Log-Log Axes",
              xlabel = "degree k (log)", ylabel = "P(D ≥ k)", xscale = log10, yscale = log10)
    for (degs, name, color) in ((ba, "BA (preferential attachment)", PALETTE[2]),
                                (er, "ER (mean degree $mean_degree)", PALETTE[4]))
        support, pmf, ccdf = pmf_ccdf(degs)
        keep = support .> 0
        scatter!(ax, support[keep], pmf[keep]; markersize = 2.5, alpha = 0.35, color = color)
        lines!(ax, support[keep], clamp.(ccdf[keep], 1e-5, Inf);
               linewidth = 1.6, color = color, label = "$name CCDF")
    end
    axislegend(ax; position = :lb, fontsize = 8)
    fig
end

# ╔═╡ Cell order:
# ╟─c16a0000-0000-4000-8000-000000000001
# ╠═c16a0000-0000-4000-8000-000000000002
# ╟─c16a0000-0000-4000-8000-000000000003
# ╠═c16a0000-0000-4000-8000-000000000004
# ╟─c16a0000-0000-4000-8000-000000000005
# ╠═c16a0000-0000-4000-8000-000000000006
# ╟─c16a0000-0000-4000-8000-000000000007
# ╠═c16a0000-0000-4000-8000-000000000008
# ╟─c16a0000-0000-4000-8000-000000000009
# ╠═c16a0000-0000-4000-8000-000000000010
# ╠═c16a0000-0000-4000-8000-000000000011
# ╟─c16a0000-0000-4000-8000-000000000012
# ╠═c16a0000-0000-4000-8000-000000000013
# ╟─c16a0000-0000-4000-8000-000000000014
# ╠═c16a0000-0000-4000-8000-000000000015
# ╟─c16a0000-0000-4000-8000-000000000016
# ╠═c16a0000-0000-4000-8000-000000000017
# ╟─c16a0000-0000-4000-8000-000000000018
# ╠═c16a0000-0000-4000-8000-000000000019
# ╟─c16a0000-0000-4000-8000-000000000020
# ╠═c16a0000-0000-4000-8000-000000000021
# ╟─c16a0000-0000-4000-8000-000000000022
# ╠═c16a0000-0000-4000-8000-000000000023
# ╟─c16a0000-0000-4000-8000-000000000024
# ╠═c16a0000-0000-4000-8000-000000000025
# ╠═c16a0000-0000-4000-8000-000000000026
# ╟─c16a0000-0000-4000-8000-000000000027
# ╠═c16a0000-0000-4000-8000-000000000028
# ╟─c16a0000-0000-4000-8000-000000000029
# ╠═c16a0000-0000-4000-8000-000000000030
# ╟─c16a0000-0000-4000-8000-000000000031
# ╠═c16a0000-0000-4000-8000-000000000032
# ╟─c16a0000-0000-4000-8000-000000000033
# ╠═c16a0000-0000-4000-8000-000000000034
# ╟─c16a0000-0000-4000-8000-000000000035
# ╠═c16a0000-0000-4000-8000-000000000036

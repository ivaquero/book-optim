module GraphBook

using Graphs
using Random
using Statistics
using LinearAlgebra
using Combinatorics
using Distributions
using CairoMakie
using GraphMakie
using GraphMakie.NetworkLayout

# 算法层：计算核心下沉为包 API，供薄出图脚本与契约测试直接调用。
include("graphs.jl")
include("network.jl")

export
    # graphs.jl —— 图构建
    adjacent_edges, all_pairs_undirected, all_pairs_directed,
    make_ring_lattice, make_watts_strogatz, make_random_graph, make_m_graph,
    m_pairs, make_complete_digraph, opposite_edges, make_regular_graph,
    # graphs.jl —— 遍历与度量
    reachable_nodes_bfs, reachable_nodes, reachable_nodes_precheck,
    shortest_path_dijkstra, is_connected, prob_connected,
    characteristic_path_length, sample_path_lengths, estimate_path_length,
    node_clustering, clustering_coefficient,
    # network.jl —— 标准图
    KITE_EDGES, KITE_LABELS, kite_graph, eight_node_graph, pagerank_graph,
    bridge_graph, reciprocity_graph, karate_graph, path_graph_n, KARATE_EDGES,
    # network.jl —— 度量
    degree_sequence, pmf_ccdf, diameter_pair, bipartite_projection,
    reciprocity_directed, attribute_assortativity

# ---------------------------------------------------------------- 绘图主题 --

"""统一书稿绘图主题：白底、指定字号、关闭多余装饰。"""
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

# 与 matplotlib tab10 / tableau 近似的一组稳定配色。
const PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]

"""
    book_save(fig, path)

保存图形到 `path`，确保父目录存在。薄脚本统一调用，返回 `path`。
"""
function book_save(fig::Figure, path::AbstractString)
    mkpath(dirname(path))
    save(path, fig)
    return path
end

"""
    circular_layout(g; radius=1.0)

networkx 风格的圆形布局：节点按编号均匀分布在半径 `radius` 的圆上，
返回 `Vector{Point2f}`。networkx 的 circular_layout 用该顺序，便于复现。
"""
function circular_layout(g::AbstractGraph; radius::Real = 1.0)
    n = nv(g)
    return [Point2f(radius * cos(2π * (i - 1) / n), radius * sin(2π * (i - 1) / n))
            for i in 1:n]
end

"""
    kamada_kawai_pos(g; seed=1)

networkx `kamada_kawai_layout` 的近似：GraphMakie 的 `stress` 布局在
连通小图上给出等价的“力学最小化”排布；不连通图逐连通分量排布后拼回。
返回 `Vector{Point2f}`（按节点编号）。
"""
function kamada_kawai_pos(g::AbstractGraph; seed::Integer = 1)
    n = nv(g)
    pos = Vector{Point2f}(undef, n)
    comps = connected_components(g)
    if length(comps) <= 1
        return Vector{Point2f}(stress(g))
    end
    # 多分量：每个分量单独布局，沿 x 方向平移错开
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

"""
    spring_pos(g; seed=42)

networkx `spring_layout(seed=...)` 的对应：GraphMakie `spring` 布局。
返回 `Vector{Point2f}`（按节点编号）。
"""
function spring_pos(g::AbstractGraph; seed::Integer = 42)
    return Vector{Point2f}(spring(g; seed = seed))
end

"""
    bipartite_pos(g, top; radius=1.0)

networkx `bipartite_layout`：`top` 中的节点在左列，其余在右列。
"""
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

"""
    draw_graph!(ax, g, pos; node_color, node_size, labels, arrows, cmap,
                node_strokewidth, nlabels_color, nlabels_fontsize, edge_color, edge_width)

在 `ax` 上绘制图，封装 graphplot 的常用参数，统一书稿观感。
`node_color` 可为标量色、颜色向量或数值向量（配 `cmap`）。
"""
function draw_graph!(ax, g::AbstractGraph, pos;
        node_color = "#ff7f0e",
        node_size = 180,
        labels = true,
        label_vec = nothing,
        arrows = false,
        cmap = nothing,
        node_strokewidth = 0.0,
        nlabels_color = :white,
        nlabels_fontsize = 8,
        edge_color = (0.3, 0.3, 0.3, 0.5),
        edge_width = 0.8,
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
    if cmap !== nothing
        kw[:colormap] = cmap
    end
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

"""
    ns(s)

把 matplotlib/networkx 的 `node_size`（面积，points²）换算为 CairoMakie 的
`node_size`（marker 直径，像素）：`s` 为标量或向量均可。
"""
ns(s) = sqrt.(s) .* 1.3

export book_theme!, book_save, PALETTE,
       circular_layout, kamada_kawai_pos, spring_pos, bipartite_pos, draw_graph!, ns

end # module

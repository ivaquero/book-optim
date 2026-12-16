# 移植自 python/network.py 的第 13 章（群分析）图表。
# 运行：julia --project=. julia/ch13_group_analysis.jl
# 注：graphs_clustering_bars.png 已在 ch11 脚本生成（正文两章共用同一张图）。

using GraphBook
using Graphs
using CairoMakie
using GraphMakie
using Random
using Statistics
using LinearAlgebra

book_theme!()

const ND = joinpath(@__DIR__, "..", "images", "network")

const BLUES = ["#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6",
               "#2171b5", "#08519c", "#08306b"]
function blues_color(v::Real, vmax::Real)
    vmax <= 0 && return BLUES[1]
    idx = clamp(1 + floor(Int, (v / vmax) * (length(BLUES) - 1) + 1e-9), 1, length(BLUES))
    return BLUES[idx]
end

# ------------------------------------------------------------------- clique --

function make_network_clique(; title = "Maximal Cliques and Clique Number")
    g, labels = kite_graph()
    cliques = [collect(c) for c in maximal_cliques(g) if length(c) >= 3]
    omega = maximum(length(c) for c in cliques)
    palette = [GraphBook.PALETTE[k] for k in 1:6]
    color_map = Dict{Int,String}()
    for (k, members) in enumerate(cliques)
        for v in members
            get!(color_map, v, palette[((k - 1) % length(palette)) + 1])
        end
    end
    colors = [get(color_map, v, "lightgray") for v in vertices(g)]
    fig = Figure(size = (620, 500))
    ax = Axis(fig[1, 1]; title = "$title: $(length(cliques)) cliques of size ≥ 3, ω = $omega")
    graphplot!(ax, g; pos = kamada_kawai_pos(g; seed = 1), node_color = colors,
               node_size = ns(420), nlabels = labels, nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    path = book_save(fig, joinpath(ND, "network_clique.png"))
    return fig, path
end

# -------------------------------------------------------------------- k-core --

function make_network_kcore(; title = "k-Core Decomposition and Coreness")
    g = karate_graph()
    cn = core_number(g)
    levels = sort(unique(cn))
    shades = ["lightgray", GraphBook.PALETTE[1], GraphBook.PALETTE[2],
              GraphBook.PALETTE[3], GraphBook.PALETTE[4], GraphBook.PALETTE[5]]
    palette = Dict(k => shades[i] for (i, k) in enumerate(levels))
    fig = Figure(size = (660, 540))
    ax = Axis(fig[1, 1]; title = "$title: max coreness = $(maximum(cn))")
    pos = spring_pos(g; seed = 3)
    graphplot!(ax, g; pos = pos, node_color = [palette[cn[v]] for v in vertices(g)],
               node_size = ns(120), edge_color = (0.3, 0.3, 0.3, 0.5),
               node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    elements = [MarkerElement(marker = :circle, color = palette[k], markersize = 8) for k in levels]
    Legend(fig[1, 2], elements, ["$(k)-core" for k in levels]; fontsize = 8, framevisible = false)
    path = book_save(fig, joinpath(ND, "network_kcore.png"))
    return fig, path
end

# --------------------------------------------------------------- transitivity --

function make_network_transitivity(; title = "Transitivity: Closed versus Open Triples")
    open_g = SimpleGraph(4)
    oidx = Dict("A"=>1,"B"=>2,"C"=>3,"D"=>4)
    for (a,b) in [("A","B"),("A","C"),("B","D")] add_edge!(open_g, oidx[a], oidx[b]) end
    closed_g = SimpleGraph(3)
    for i in 1:3, j in 1:3; if i < j add_edge!(closed_g, i, j) end; end

    n_tri = div(sum(triangles(open_g)), 3)
    n_triples = sum(degree(open_g, v) * (degree(open_g, v) - 1) ÷ 2 for v in vertices(open_g))
    c_tri = div(sum(triangles(closed_g)), 3)
    c_triples = sum(degree(closed_g, v) * (degree(closed_g, v) - 1) ÷ 2 for v in vertices(closed_g))

    fig = Figure(size = (900, 400))
    ax0 = Axis(fig[1, 1]; title = "$n_triples open triples, $n_tri triangles\ntransitivity = 0")
    pos0 = Point2f[(0,1),(-1,0),(1,0),(-1,-1)]
    graphplot!(ax0, open_g; pos = pos0, node_color = GraphBook.PALETTE[2], node_size = ns(420),
               nlabels = ["A","B","C","D"], nlabels_align = (:center,:center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3,0.3,0.3,0.6), arrowshow = false)
    ax0.autolimitaspect = 1; hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)

    ax1 = Axis(fig[1, 2]; title = "$c_triples triples, $c_tri triangle\ntransitivity = 1")
    graphplot!(ax1, closed_g; pos = circular_layout(closed_g), node_color = GraphBook.PALETTE[3],
               node_size = ns(420), edge_color = (0.3,0.3,0.3,0.6), arrowshow = false)
    ax1.autolimitaspect = 1; hidespines!(ax1); hidexdecorations!(ax1); hideydecorations!(ax1)
    fig[0, :] = Label(fig, title; fontsize = 15)
    path = book_save(fig, joinpath(ND, "network_transitivity.png"))
    return fig, path
end

# -------------------------------------------------------------- triad census --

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

function make_network_triad_census(; title = "The 16 Directed Triad Types (M-A-N Code)")
    fig = Figure(size = (950, 950))
    for (idx, (name, arcs)) in enumerate(TRIAD_TYPES)
        r = div(idx - 1, 4) + 1; c = mod(idx - 1, 4) + 1
        ax = Axis(fig[r, c])
        dg = SimpleDiGraph(3)
        for (u, v) in arcs
            add_edge!(dg, u, v)
        end
        pos = Point2f[(0,1),(-0.87,-0.5),(0.87,-0.5)]
        graphplot!(ax, dg; pos = pos, node_color = GraphBook.PALETTE[2], node_size = ns(170),
                   edge_color = (0.3,0.3,0.3,0.8), arrowshow = true, arrowsize = 8)
        ax.title = name; ax.titlesize = 10
        ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    end
    fig[0, :] = Label(fig, title; fontsize = 15)
    path = book_save(fig, joinpath(ND, "network_triad_census.png"))
    return fig, path
end

# ---------------------------------------------------------------- blockmodel --

function make_network_blockmodel(; title = "Blockmodel: Image Matrix and Quotient Graph")
    g = path_graph_n(10)
    partition = [[1,2],[3,4],[5,6],[7,8],[9,10]]  # 1-based
    order = [v for block in partition for v in block]
    a = zeros(Int, 10, 10)
    for e in edges(g)
        a[src(e), dst(e)] = 1; a[dst(e), src(e)] = 1
    end
    a = a[order, order]
    # 商图：块间是否有边
    q = SimpleGraph(5)
    for i in 1:5, j in 1:5
        if i < j && any(a[x, y] == 1 for x in partition[i] for y in partition[j])
            add_edge!(q, i, j)
        end
    end
    fig = Figure(size = (950, 420))
    ax0 = Axis(fig[1, 1]; title = "$title: blocks on the diagonal",
               xlabel = "node", ylabel = "node")
    heatmap!(ax0, a; colormap = :Blues)
    for k in 1:4
        vlines!(ax0, 2 * k - 0.5; color = :red, linewidth = 1)
        hlines!(ax0, 2 * k - 0.5; color = :red, linewidth = 1)
    end
    ax1 = Axis(fig[1, 2]; title = "quotient (image) graph")
    graphplot!(ax1, q; pos = circular_layout(q), node_color = GraphBook.PALETTE[2],
               node_size = ns(380), nlabels = [string(i) for i in 1:5], nlabels_align = (:center,:center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3,0.3,0.3,0.6), arrowshow = false)
    ax1.autolimitaspect = 1; hidespines!(ax1); hidexdecorations!(ax1); hideydecorations!(ax1)
    path = book_save(fig, joinpath(ND, "network_blockmodel.png"))
    return fig, path
end

# ----------------------------------------------------------------- modularity --

function make_network_modularity(;
        blocks = 4, n = 160, p_in = 0.12, p_out = 0.012, seed = 42,
        title = "Modularity of a Planted Partition")
    size = n ÷ blocks
    probs = [[i == j ? p_in : p_out for j in 1:blocks] for i in 1:blocks]
    # networkx.stochastic_block_model：逐块内/块间独立伯努利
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
    ax = Axis(fig[1, 1]; title = "$title: Q = $(round(q_true; digits=3)) (planted) vs $(round(q_rand; digits=3)) (random)")
    pos = spring_pos(g; seed = seed)
    graphplot!(ax, g; pos = pos, node_color = membership, node_size = ns(28),
               colormap = :viridis, edge_color = (0.5,0.5,0.5,0.3),
               node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    path = book_save(fig, joinpath(ND, "network_modularity.png"))
    return fig, path
end

function main()
    make_network_clique()
    make_network_kcore()
    make_network_transitivity()
    make_network_triad_census()
    make_network_blockmodel()
    make_network_modularity()
    @info "ch13 done"
end

main()

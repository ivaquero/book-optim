# 移植自 python/network.py 的第 12 章（节点分析）图表。
# 运行：julia --project=. julia/ch12_node_analysis.jl
# 每个 make_* 返回 (fig, path)；main() 末尾裸调用生成全部图。

using GraphBook
using Graphs
using CairoMakie
using GraphMakie
using Random
using Statistics
using LinearAlgebra

book_theme!()

const ND = joinpath(@__DIR__, "..", "images", "network")

# Blues 配色（由浅到深），对应 matplotlib "Blues"
const BLUES = ["#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6",
               "#2171b5", "#08519c", "#08306b"]

function blues_color(v::Real, vmax::Real)
    vmax <= 0 && return BLUES[1]
    idx = clamp(1 + floor(Int, (v / vmax) * (length(BLUES) - 1) + 1e-9), 1, length(BLUES))
    return BLUES[idx]
end

# ------------------------------------------------------------------ 三种中心度 --

function make_network_centrality_panels(;
        title = "Three Centralities on the Kite Graph")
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
        ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    end
    fig[0, :] = Label(fig, title; fontsize = 15)
    path = book_save(fig, joinpath(ND, "network_centrality_panels.png"))
    return fig, path
end

# ---------------------------------------------------------------------- PageRank --

function make_network_pagerank(; alpha = 0.85, title = "PageRank on a Directed Graph")
    g, labels = pagerank_graph()
    pr = pagerank(g, alpha)
    order = sort(collect(keys(pr)); by = k -> pr[k], rev = true)
    top_label = labels[order[1]]
    fig = Figure(size = (1000, 420))
    ax0 = Axis(fig[1, 1]; title = "node size ∝ PR (α = $alpha)")
    sizes = [300 + 2600 * pr[v] for v in vertices(g)]
    graphplot!(ax0, g; pos = kamada_kawai_pos(g; seed = 2), node_color = GraphBook.PALETTE[2],
               node_size = ns(sizes), nlabels = labels, nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), arrowshow = true, arrowsize = 10)
    ax0.autolimitaspect = 1; hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)

    rev_order = reverse(order)
    rev_labels = [labels[k] for k in rev_order]
    ax1 = Axis(fig[1, 2]; title = "ranking: top = $top_label ($(round(pr[order[1]]; digits=3)))",
               xlabel = "PageRank", yticks = (eachindex(rev_order), rev_labels))
    barplot!(ax1, eachindex(rev_order), [pr[k] for k in rev_order];
             color = GraphBook.PALETTE[2], direction = :x)
    path = book_save(fig, joinpath(ND, "network_pagerank.png"))
    return fig, path
end

# ------------------------------------------------------------------- eccentricity --

function make_network_eccentricity(; title = "Eccentricity, Radius and Diameter")
    g, labels = eight_node_graph()
    ecc = [eccentricity(g, v) for v in vertices(g)]
    radius = radius_(ecc); diameter = diameter_(ecc)
    centre = argmin(ecc)
    ends = diameter_pair(g)
    pos = kamada_kawai_pos(g; seed = 3)
    fig = Figure(size = (650, 500))
    ax = Axis(fig[1, 1]; title = "$title: radius = $radius, diameter = $diameter (pair $(labels[ends[1]]), $(labels[ends[2]]))")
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
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    path = book_save(fig, joinpath(ND, "network_eccentricity.png"))
    return fig, path
end

radius_(ecc) = minimum(ecc)
diameter_(ecc) = maximum(ecc)

# -------------------------------------------------------------------------- bridge --

function make_network_bridge(; title = "Bridge Nodes and Weak Ties")
    g, labels = bridge_graph()
    bet = betweenness_centrality(g)
    bv = collect(bet)
    vmax = maximum(bv)
    pos = spring_pos(g; seed = 7)
    fig = Figure(size = (650, 500))
    ax = Axis(fig[1, 1]; title = "$title: cut edge C—J, betweenness C = J = $(round(bet[findfirst(==("C"), labels)]; digits=3))")
    sizes = [150 + 1800 * v for v in bv]
    colors = [blues_color(v, vmax) for v in bv]
    graphplot!(ax, g; pos = pos, node_color = colors, node_size = ns(sizes), colormap = :Blues,
               nlabels = labels, nlabels_align = (:center, :center), nlabels_color = :white,
               nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    ci = findfirst(==("C"), labels); ji = findfirst(==("J"), labels)
    lines!(ax, [pos[ci][1], pos[ji][1]], [pos[ci][2], pos[ji][2]]; color = :red, linewidth = 3)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    path = book_save(fig, joinpath(ND, "network_bridge.png"))
    return fig, path
end

# --------------------------------------------------------------------- ego network --

function make_network_ego_network(; ego = 4, title = "Ego Network of an Affiliation Projection")
    events = [[1,2,3,4],[4,5,6],[6,7,8,9],[1,9,10,11],[11,12]]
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
    ax0 = Axis(fig[1, 1]; title = "projection (n = 12, D = $(round(density_all; digits=2)))")
    pos0 = spring_pos(g; seed = 4)
    colors0 = [v == ego ? :red : GraphBook.PALETTE[2] for v in vertices(g)]
    graphplot!(ax0, g; pos = pos0, node_color = colors0, node_size = ns([90 + 90 * d for d in deg]),
               nlabels = [string(v) for v in vertices(g)], nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    ax0.autolimitaspect = 1; hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)

    ax1 = Axis(fig[1, 2]; title = "ego $ego: $(length(alters)) alters $alters, D = $(round(density_ego; digits=2))")
    colors1 = [v == ego ? :red : GraphBook.PALETTE[3] for v in vertices(ego_g)]
    graphplot!(ax1, ego_g; pos = circular_layout(ego_g), node_color = colors1, node_size = ns(380),
               nlabels = [string(v) for v in vertices(ego_g)], nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3, 0.3, 0.3, 0.6), node_strokewidth = 0.0, arrowshow = false)
    ax1.autolimitaspect = 1; hidespines!(ax1); hidexdecorations!(ax1); hideydecorations!(ax1)
    fig[0, :] = Label(fig, title; fontsize = 15)
    path = book_save(fig, joinpath(ND, "network_ego_network.png"))
    return fig, path
end

function main()
    make_network_centrality_panels()
    make_network_pagerank()
    make_network_eccentricity()
    make_network_bridge()
    make_network_ego_network()
    @info "ch12 done"
end

main()

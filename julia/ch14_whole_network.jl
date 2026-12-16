# 移植自 python/network.py 的第 14 章（全网分析）图表。
# 运行：julia --project=. julia/ch14_whole_network.jl
# 注：graphs_complete_digraph.png 已在 ch11 脚本生成（正文两章共用同一张图）。

using GraphBook
using Graphs
using CairoMakie
using GraphMakie
using Random
using Statistics
using LinearAlgebra

book_theme!()

const ND = joinpath(@__DIR__, "..", "images", "network")
const PALETTE = GraphBook.PALETTE

# ---------------------------------------------------------------- components --

function make_network_components(;
        n = 120, p = 0.035, seed = 42,
        title = "Components, Isolates and the Giant Component")
    rng = MersenneTwister(seed)
    g = make_random_graph(n, p, rng)
    comps = sort(connected_components(g); by = length, rev = true)
    giant = Set(comps[1])
    isolates = [v for v in vertices(g) if degree(g, v) == 0]
    fig = Figure(size = (680, 540))
    ax = Axis(fig[1, 1]; title = title)
    pos = spring_pos(g; seed = seed)
    colors = [v in giant ? PALETTE[2] : "lightgray" for v in vertices(g)]
    graphplot!(ax, g; pos = pos, node_color = colors, node_size = ns(36),
               edge_color = (0.5,0.5,0.5,0.3), node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    sizes = [length(c) for c in comps[1:min(8, end)] if length(c) > 1]
    size_str = join(sizes, ", ")
    ax.title = "$title\n$(length(comps)) components [$size_str], $(length(isolates)) isolates"
    path = book_save(fig, joinpath(ND, "network_components.png"))
    return fig, path
end

# ------------------------------------------------------------- core/periphery --

function make_network_core_periphery(; title = "Core / Periphery Structure")
    g = karate_graph()
    cn = core_number(g)
    order = sort(vertices(g); by = v -> (-cn[v], v))
    a = zeros(Int, 34, 34)
    for e in edges(g)
        a[src(e), dst(e)] = 1; a[dst(e), src(e)] = 1
    end
    a = a[order, order]
    split = count(v -> cn[v] == maximum(cn), vertices(g))

    fig = Figure(size = (950, 440))
    ax0 = Axis(fig[1, 1]; title = "$title: sorted by coreness",
               xticksvisible = false, yticksvisible = false,
               xticklabelsvisible = false, yticklabelsvisible = false)
    heatmap!(ax0, a; colormap = :Blues)
    hlines!(ax0, split - 0.5; color = :red, linewidth = 1)
    vlines!(ax0, split - 0.5; color = :red, linewidth = 1)
    ax1 = Axis(fig[1, 2]; title = "core = $split nodes of $(length(order))",
               xlabel = "node (coreness order)", ylabel = "coreness",
               xticksvisible = false, xticklabelsvisible = false)
    barplot!(ax1, eachindex(order), [cn[v] for v in order]; color = PALETTE[2])
    path = book_save(fig, joinpath(ND, "network_core_periphery.png"))
    return fig, path
end

# -------------------------------------------------------------------- density --

function make_network_density(;
        n = 14, ps = (0.1, 0.35, 1.0), seed = 42,
        title = "Graph Density D = 2m / n(n-1)")
    fig = Figure(size = (1100, 380))
    for (idx, p) in enumerate(ps)
        ax = Axis(fig[1, idx]; title = "p = $p: D = $(round(Graphs.density(make_random_graph(n,p,MersenneTwister(seed))); digits=2)), m = $(ne(make_random_graph(n,p,MersenneTwister(seed))))")
        g = make_random_graph(n, p, MersenneTwister(seed))
        graphplot!(ax, g; pos = spring_pos(g; seed = seed), node_color = PALETTE[2],
                   node_size = ns(110), edge_color = (0.3,0.3,0.3,0.6),
                   node_strokewidth = 0.0, arrowshow = false)
        ax.title = "p = $p: D = $(round(Graphs.density(g); digits=2)), m = $(ne(g))"
        ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    end
    fig[0, :] = Label(fig, title; fontsize = 15)
    path = book_save(fig, joinpath(ND, "network_density.png"))
    return fig, path
end

# ---------------------------------------------------------------- reciprocity --

function make_network_reciprocity(; title = "Reciprocity of a Directed Graph")
    g, labels = reciprocity_graph()
    mutual = [(src(e), dst(e)) for e in edges(g) if has_edge(g, dst(e), src(e))]
    one_way = [(src(e), dst(e)) for e in edges(g) if !has_edge(g, dst(e), src(e))]
    r = reciprocity_directed(g)
    pos = kamada_kawai_pos(g; seed = 4)
    fig = Figure(size = (620, 500))
    ax = Axis(fig[1, 1]; title = "$title: R = $(round(r; digits=3)) ($(length(mutual)) of $(ne(g)) arcs mutual)")
    graphplot!(ax, g; pos = pos, node_color = PALETTE[2], node_size = ns(430),
               nlabels = labels, nlabels_align = (:center,:center), nlabels_color = :white,
               nlabels_fontsize = 8, nlabels_fontweight = :bold,
               edge_color = (0.5,0.5,0.5,0.5), arrowshow = true, arrowsize = 10)
    # 互惠弧对去重后画红线（每条无向对只画一次）
    seen_pairs = Set{Tuple{Int,Int}}()
    for (u, v) in mutual
        pair = (min(u, v), max(u, v))
        pair in seen_pairs && continue
        push!(seen_pairs, pair)
        lines!(ax, [pos[u][1], pos[v][1]], [pos[u][2], pos[v][2]];
               color = :red, linewidth = 2.2)
    end
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    path = book_save(fig, joinpath(ND, "network_reciprocity.png"))
    return fig, path
end

# ------------------------------------------------------------------ bipartite --

function make_network_bipartite(; title = "Bipartite Graph and One-Mode Projection")
    b = SimpleGraph(10)
    people = collect(1:6)      # actors 1..6
    events = collect(7:10)     # events a..d
    for (a, ev) in [(1,7),(1,8),(2,8),(2,9),(3,9),(3,10),
                    (4,7),(4,10),(5,8),(5,9),(6,10)]
        add_edge!(b, a, ev)
    end
    p, bidx = bipartite_projection(b, people)
    pos0 = bipartite_pos(b, people)
    pos1 = circular_layout(p)
    weights = Dict{Tuple{Int,Int},Int}()
    for e in edges(p)
        u, v = src(e), dst(e)
        w = length(intersect(neighbors(b, u), neighbors(b, v)))
        weights[(min(u,v), max(u,v))] = w
    end
    fig = Figure(size = (1000, 440))
    ax0 = Axis(fig[1, 1]; title = "two-mode: $(length(people)) actors × 4 events")
    colors0 = [v in people ? PALETTE[2] : PALETTE[4] for v in vertices(b)]
    graphplot!(ax0, b; pos = pos0, node_color = colors0, node_size = ns(340),
               nlabels = [string(v) for v in vertices(b)], nlabels_align = (:center,:center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3,0.3,0.3,0.6), node_strokewidth = 0.0, arrowshow = false)
    ax0.autolimitaspect = 1; hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)

    ax1 = Axis(fig[1, 2]; title = "projection: labels = shared events (1 omitted)")
    graphplot!(ax1, p; pos = pos1, node_color = PALETTE[2],
               node_size = ns([150 + 320 * degree(p, v) for v in vertices(p)]),
               nlabels = [string(v) for v in vertices(p)], nlabels_align = (:center,:center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = (0.3,0.3,0.3,0.6), node_strokewidth = 0.0, arrowshow = false)
    for (uv, w) in weights
        w < 2 && continue
        u, v = uv
        mid = Point2f((pos1[u][1] + pos1[v][1]) / 2, (pos1[u][2] + pos1[v][2]) / 2)
        text!(ax1, mid; text = string(w), align = (:center,:center), fontsize = 8, color = :red)
    end
    ax1.autolimitaspect = 1; hidespines!(ax1); hidexdecorations!(ax1); hideydecorations!(ax1)
    fig[0, :] = Label(fig, title; fontsize = 15)
    path = book_save(fig, joinpath(ND, "network_bipartite.png"))
    return fig, path
end

# ------------------------------------------------------------------ homophily --

function make_network_homophily(;
        n = 60, p_same = 0.14, p_diff = 0.01, seed = 42,
        title = "Homophily and Assortativity")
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
    ax = Axis(fig[1, 1]; title = "$title: ρ = $(round(rho; digits=3)) ($m_same within / $cross across)")
    pos = spring_pos(g; seed = seed)
    colors = [v <= half ? PALETTE[4] : PALETTE[1] for v in vertices(g)]
    graphplot!(ax, g; pos = pos, node_color = colors, node_size = ns(90),
               edge_color = (0.5,0.5,0.5,0.3), node_strokewidth = 0.0, arrowshow = false)
    ax.autolimitaspect = 1; hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    path = book_save(fig, joinpath(ND, "network_homophily.png"))
    return fig, path
end

function main()
    make_network_components()
    make_network_core_periphery()
    make_network_density()
    make_network_reciprocity()
    make_network_bipartite()
    make_network_homophily()
    @info "ch14 done"
end

main()

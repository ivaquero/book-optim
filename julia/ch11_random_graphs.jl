# 移植自 python/graphs.py + python/network.py 的第 11 章（随机图）图表。
# 运行：julia --project=. julia/ch11_random_graphs.jl
# 每个 make_* 返回 (fig, path)；main() 末尾裸调用生成全部图。

using GraphBook
using Graphs
using CairoMakie
using GraphMakie
using Random
using Statistics
using Distributions

book_theme!()

const IMG = joinpath(@__DIR__, "..", "images")
const GD = joinpath(IMG, "graphs")
const ND = joinpath(IMG, "network")

# --------------------------------------------------------------- G(n,p) / G(n,m) --

function make_graph_random(; n = 10, p = 0.3, seed = 42, title = "Erdős–Rényi G(n, p)")
    rng = MersenneTwister(seed)
    g = make_random_graph(n, p, rng)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = title)
    pos = circular_layout(g)
    draw_graph!(ax, g, pos; node_color = GraphBook.PALETTE[4], node_size = ns(1000),
                label_vec = [string(v - 1) for v in vertices(g)])
    path = book_save(fig, joinpath(GD, "graphs_random_graph.png"))
    return fig, path
end

function make_graph_er(; n = 10, m = 15, seed = 42, title = "Erdős–Rényi G(n, m)")
    rng = MersenneTwister(seed)
    g = make_m_graph(n, m, rng)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = title)
    draw_graph!(ax, g, circular_layout(g); node_color = GraphBook.PALETTE[5],
                node_size = ns(1000), label_vec = [string(v - 1) for v in vertices(g)])
    path = book_save(fig, joinpath(GD, "graphs_random_nm.png"))
    return fig, path
end

# ------------------------------------------------------------------ connectivity --

function make_graph_connectivity(;
        n = 15, iters = 200, seed = 42,
        ps = (0.02, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
        title = "P(connected) for G(n, p)")
    rng = MersenneTwister(seed)
    probs = [prob_connected(n, p, iters, rng) for p in ps]
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = title, xlabel = "edge probability p",
              ylabel = "fraction connected")
    ylims!(ax, -0.05, 1.05)
    scatterlines!(ax, collect(ps), probs; marker = :circle, color = GraphBook.PALETTE[1],
           label = "empirical (n=$n, iters=$iters)")
    threshold = log(n) / n
    vlines!(ax, threshold; color = :red, linestyle = :dash, linewidth = 1,
            label = "p=ln n/n≈$(round(threshold; digits=3))")
    axislegend(ax; position = :lb)
    path = book_save(fig, joinpath(GD, "graphs_connectivity.png"))
    return fig, path
end

function make_graph_cluster_size(;
        n = 60, p = 0.04, seed = 42, title = "Component Size via DFS Reachability")
    rng = MersenneTwister(seed)
    g = make_random_graph(n, p, rng)
    sizes = [length(reachable_nodes_precheck(g, s)) for s in vertices(g)]
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = title, xlabel = "reachable-set size (nodes)",
              ylabel = "count")
    xlims!(ax, 0, n + 1)
    hist!(ax, sizes; bins = 0.5:(n + 0.5), color = GraphBook.PALETTE[1],
          strokewidth = 1, strokecolor = :black)
    path = book_save(fig, joinpath(GD, "graphs_cluster_size.png"))
    return fig, path
end

# -------------------------------------------------------------- BFS / path matrix --

function make_graph_bfs_reach(;
        n = 30, p = 0.05, seed = 7, start = 0, node_size = ns(900),
        title = "BFS Reachable Component")
    rng = MersenneTwister(seed)
    g = make_random_graph(n, p, rng)
    seen = reachable_nodes_bfs(g, start + 1)
    colors = [v in seen ? :red : (0.75, 0.75, 0.75) for v in vertices(g)]
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = "$title — |reach(start=$start)| = $(length(seen))")
    draw_graph!(ax, g, circular_layout(g); node_color = colors, node_size = node_size,
                label_vec = [string(v - 1) for v in vertices(g)])
    path = book_save(fig, joinpath(GD, "graphs_bfs_reach.png"))
    return fig, path
end

function make_graph_path_matrix(;
        n = 12, k = 4, cmap = :magma, title = "All-Pairs Shortest-Path Distances")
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
    ax = Axis(fig[1, 1]; title = "$title\nring lattice G($n,$k) · mean L = $(round(meanlen; digits=2))",
              xlabel = "target v", ylabel = "source u",
              xticks = (1:n, string.(0:(n-1))), yticks = (1:n, string.(0:(n-1))))
    hm = heatmap!(ax, matrix; colormap = cmap)
    Colorbar(fig[1, 2], hm; label = "hops")
    path = book_save(fig, joinpath(GD, "graphs_path_matrix.png"))
    return fig, path
end

function make_graph_dijkstra(;
        n = 15, k = 4, source = 0, node_size = ns(900), cmap = :viridis,
        title = "Shortest-Path Levels (Dijkstra)")
    g = make_ring_lattice(n, k)
    dist = shortest_path_dijkstra(g, source + 1)
    colors = Float64[get(dist, v, -1) for v in vertices(g)]
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = title)
    pos = circular_layout(g)
    gp = graphplot!(ax, g; pos = pos, node_color = colors, node_size = node_size,
                    colormap = cmap, edge_color = (0.3, 0.3, 0.3, 0.4), arrowshow = false)
    graphplot!(ax, g; pos = pos, node_color = :transparent, node_size = node_size,
               nlabels = [string(v - 1) for v in vertices(g)], nlabels_align = (:center, :center),
               nlabels_color = :white, nlabels_fontsize = 9, nlabels_fontweight = :bold,
               edge_color = :transparent, arrowshow = false)
    Colorbar(fig[1, 2], gp; label = "hops from source")
    ax.autolimitaspect = 1
    hidespines!(ax); hidexdecorations!(ax); hideydecorations!(ax)
    path = book_save(fig, joinpath(GD, "graphs_dijkstra.png"))
    return fig, path
end

# ------------------------------------------------------------ ring / regular / WS --

function make_graph_ring_lattice(;
        n = 12, k = 4, node_size = ns(900), node_color = GraphBook.PALETTE[1],
        title = "Ring Lattice G(n, k)")
    g = make_ring_lattice(n, k)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = title)
    draw_graph!(ax, g, circular_layout(g); node_color = node_color, node_size = node_size,
                label_vec = [string(v - 1) for v in vertices(g)], edge_color = (0.3, 0.3, 0.3, 0.6))
    path = book_save(fig, joinpath(GD, "graphs_ring_lattice.png"))
    return fig, path
end

function make_path_regular(;
        n = 10, k = 3, node_color = GraphBook.PALETTE[5], node_size = ns(1000),
        title = "Regular Graph")
    g = make_regular_graph(n, k)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = title)
    draw_graph!(ax, g, circular_layout(g); node_color = node_color, node_size = node_size,
                label_vec = [string(v - 1) for v in vertices(g)])
    path = book_save(fig, joinpath(GD, "graphs_regular.png"))
    return fig, path
end

function make_graph_ws(;
        n = 10, k = 4, ps = (0.0, 0.2, 1.0), seed = 42, node_color = "red",
        node_size = ns(200), title = "Watts-Strogatz Rewiring")
    rng = MersenneTwister(seed)
    ps = collect(ps)
    fig = Figure(size = (400 * length(ps), 400))
    for (idx, p) in enumerate(ps)
        g = make_watts_strogatz(n, k, p, rng)
        ax = Axis(fig[1, idx]; title = "p = $p")
        draw_graph!(ax, g, circular_layout(g); node_color = node_color, node_size = node_size,
                    label_vec = [string(v - 1) for v in vertices(g)],
                    nlabels_color = :white, nlabels_fontsize = 9)
    end
    fig[0, :] = Label(fig, title; fontsize = 15)
    path = book_save(fig, joinpath(GD, "graphs_ws_lattice.png"))
    return fig, path
end

function make_graph_ws_exp(;
        n = 100, k = 10, iters = 3, ps = (0.0001, 0.001, 0.01, 0.1, 1.0), seed = 42,
        title = "Normalized clustering coefficient and path length")
    rng = MersenneTwister(seed)
    ps = collect(ps)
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
    ax = Axis(fig[1, 1]; title = title, xlabel = "Rewiring probability (p)",
              xscale = log10)
    xlims!(ax, 0.00009, 1.1)
    ylims!(ax, -0.01, 1.01)
    scatterlines!(ax, ps, coeff_res; marker = :rect, color = GraphBook.PALETTE[1], label = "C(p) / C(0)")
    scatterlines!(ax, ps, length_res; marker = :circle, color = GraphBook.PALETTE[2], label = "L(p) / L(0)")
    axislegend(ax; position = :lb)
    path = book_save(fig, joinpath(GD, "graphs_ws_experiment.png"))
    return fig, path
end

function make_graph_ws_sampled(;
        n = 80, k = 10, iters = 3, trials = 400, seed = 42,
        ps = (0.001, 0.01, 0.1, 1.0), title = "Sampled Characteristic Path Length L(p)")
    rng = MersenneTwister(seed)
    ps = collect(ps)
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
    ax = Axis(fig[1, 1]; title = title, xlabel = "rewiring probability p",
              ylabel = "mean path length", xscale = log10)
    scatterlines!(ax, ps, ls; marker = :circle, color = GraphBook.PALETTE[1],
           label = "sampled (trials=$trials, iters=$iters)")
    axislegend(ax; position = :lb)
    path = book_save(fig, joinpath(GD, "graphs_ws_sampled.png"))
    return fig, path
end

function make_graph_clustering_bars(;
        n = 15, k = 4, p = 0.2, seed = 42, node_color = GraphBook.PALETTE[2],
        title = "Per-Node Clustering Coefficient")
    rng = MersenneTwister(seed)
    g = make_watts_strogatz(n, k, p, rng)
    vals = [node_clustering(g, u) for u in vertices(g)]
    mean_c = clustering_coefficient(g)
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = title, xlabel = "node index",
              ylabel = "clustering coefficient")
    ylims!(ax, 0, 1)
    barplot!(ax, 1:n, vals; color = node_color, alpha = 0.75, label = "per-node")
    hlines!(ax, mean_c; color = :red, linestyle = :dash, label = "C̄ = $(round(mean_c; digits=3))")
    axislegend(ax; position = :rt)
    path = book_save(fig, joinpath(GD, "graphs_clustering_bars.png"))
    return fig, path
end

function make_graph_random_d(;
        n = 5, node_color = GraphBook.PALETTE[3], node_size = ns(1000),
        title = "Complete Directed Graph")
    g = make_complete_digraph(n)
    fig = Figure(size = (600, 600))
    ax = Axis(fig[1, 1]; title = title)
    draw_graph!(ax, g, circular_layout(g); node_color = node_color, node_size = node_size,
                label_vec = [string(v - 1) for v in vertices(g)], arrows = true)
    path = book_save(fig, joinpath(GD, "graphs_complete_digraph.png"))
    return fig, path
end

# ---------------------------------------------------------------- ch.11 network --

function make_network_er_degree(;
        n = 2000, mean_degree = 4, seed = 42, title = "ER Degree: Binomial → Poisson")
    rng = MersenneTwister(seed)
    p = mean_degree / (n - 1)
    g = make_random_graph_gnp(n, p, rng)
    degs = degree_sequence(g)
    maxdeg = max(maximum(degs), floor(Int, mean_degree * 3))
    ks = collect(0:Int(maxdeg))
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = title, xlabel = "degree k", ylabel = "relative frequency")
    hist!(ax, degs; bins = -0.5:(ks[end] + 1.5), normalization = :pdf,
          color = (0.6, 0.7, 0.9), label = "empirical")
    pois = [pdf(Poisson((n - 1) * p), k) for k in ks]
    scatterlines!(ax, ks, pois; marker = :circle, markersize = 4, color = GraphBook.PALETTE[1], label = "Poisson((n-1)p)")
    vlines!(ax, mean(degs); color = :red, linestyle = :dash,
            label = "E[D]=$(round(mean(degs); digits=2))")
    axislegend(ax; position = :rt)
    path = book_save(fig, joinpath(ND, "network_er_degree.png"))
    return fig, path
end

function make_network_ba_model(;
        n = 1000, n_draw = 300, m = 2, kmin = 3, ccdf_cut = 0.01, seed = 42,
        title = "Barabási–Albert Scale-Free Graph")
    show_g = barabasi_albert(n_draw, m; seed = seed + 1)
    g = barabasi_albert(n, m; seed = seed)
    degs = degree_sequence(g)
    support, pmf, ccdf = pmf_ccdf(degs)
    tail = support .>= kmin
    fit = tail .& (ccdf .>= ccdf_cut)
    # log-log 最小二乘拟合 CCDF 尾部
    xf = log.(Float64.(support[fit])); yf = log.(ccdf[fit])
    slope, intercept = polyfit(xf, yf)
    degv = degree_sequence(show_g)
    fig = Figure(size = (1000, 420))
    ax0 = Axis(fig[1, 1]; title = "structure: n = $n_draw, m = $m, hubs stand out")
    pos = spring_pos(show_g; seed = seed)
    sizes = [4 + 8 * degv[v] for v in vertices(show_g)]
    graphplot!(ax0, show_g; pos = pos, node_color = degv, node_size = ns(sizes),
               colormap = :viridis, edge_color = (0.5, 0.5, 0.5, 0.3),
               node_strokewidth = 0.0, arrowshow = false)
    ax0.autolimitaspect = 1; hidespines!(ax0); hidexdecorations!(ax0); hideydecorations!(ax0)
    ax1 = Axis(fig[1, 2]; title = title, xscale = log10, yscale = log10,
               xlabel = "degree k (log), fit window k ≥ $kmin, CCDF ≥ $ccdf_cut",
               ylabel = "P(D = k), P(D ≥ k)")
    scatter!(ax1, support[tail], pmf[tail]; markersize = 2.5, alpha = 0.45,
             color = GraphBook.PALETTE[2], label = "PMF (n = $n)")
    scatter!(ax1, support[tail], ccdf[tail]; markersize = 2.5, marker = :rect,
             color = GraphBook.PALETTE[2], label = "CCDF")
    lines!(ax1, support[fit], exp(intercept) .* Float64.(support[fit]) .^ slope;
           color = :black, label = "CCDF fit $(round(slope; digits=2)) ⇒ γ≈$(round(1-slope; digits=1))")
    axislegend(ax1; position = :lb, fontsize = 8)
    path = book_save(fig, joinpath(ND, "network_ba_model.png"))
    return fig, path
end

function make_network_ccdf(;
        n = 2000, m = 2, mean_degree = 4, seed = 42, title = "PMF vs CCDF on Log-Log Axes")
    ba = degree_sequence(barabasi_albert(n, m; seed = seed))
    er = degree_sequence(make_random_graph_gnp(n, mean_degree / (n - 1), MersenneTwister(seed + 1)))
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; title = title, xlabel = "degree k (log)",
              ylabel = "P(D ≥ k)", xscale = log10, yscale = log10)
    for (degs, name, color) in ((ba, "BA (preferential attachment)", GraphBook.PALETTE[2]),
                                 (er, "ER (mean degree $mean_degree)", GraphBook.PALETTE[4]))
        support, pmf, ccdf = pmf_ccdf(degs)
        keep = support .> 0
        scatter!(ax, support[keep], pmf[keep]; markersize = 2.5, alpha = 0.35, color = color)
        lines!(ax, support[keep], clamp.(ccdf[keep], 1e-5, Inf);
               linewidth = 1.6, color = color, label = "$name CCDF")
    end
    axislegend(ax; position = :lb, fontsize = 8)
    path = book_save(fig, joinpath(ND, "network_ccdf.png"))
    return fig, path
end

# 供本脚本内使用：ER G(n,p) 用 Graphs.erdos_renyi（大 n 时比逐对循环快）
function make_random_graph_gnp(n::Integer, p::Real, rng::AbstractRNG)
    return erdos_renyi(n, p; rng = rng)
end

function polyfit(x, y)
    X = [ones(length(x)) x]
    β = X \ y
    return β[2], β[1]
end

function main()
    make_graph_random()
    make_graph_er()
    make_graph_connectivity()
    make_graph_cluster_size()
    make_graph_bfs_reach()
    make_graph_path_matrix()
    make_graph_dijkstra()
    make_graph_ring_lattice()
    make_path_regular()
    make_graph_ws()
    make_graph_ws_exp()
    make_graph_ws_sampled()
    make_graph_clustering_bars()
    make_graph_random_d()
    make_network_er_degree()
    make_network_ba_model()
    make_network_ccdf()
    @info "ch11 done"
end

main()

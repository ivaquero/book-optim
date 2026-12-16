using Test
using Random
using Graphs
using GraphBook

# 递归拍平：Real / AbstractArray / Tuple / NamedTuple 任意嵌套 -> Float64 向量
_flatten(x::Real) = Float64[x]
_flatten(x::AbstractString) = Float64[]  # 字符串标签单独比对，不参与数值拍平
_flatten(x::AbstractArray) = vcat(_flatten.(x)...)
_flatten(x::Tuple) = vcat(_flatten.(x)...)
_flatten(x::NamedTuple) = vcat(_flatten.(values(x))...)

function contract_eq(a, b; rtol = 1e-9)
    av, bv = _flatten(a), _flatten(b)
    length(av) == length(bv) || return false
    return all(isapprox.(av, bv; rtol = rtol, atol = 1e-12))
end

const BASELINE = joinpath(@__DIR__, "baselines", "repro.jl")

@testset "GraphBook" begin

    # ---------------------------------------------------------- helpers 直接调用（覆盖率） --
    @testset "graph construction helpers" begin
        @test length(adjacent_edges(12, 2)) == 24           # 每点单侧2邻居，去重后边数
        @test length(all_pairs_undirected(10)) == binomial(10, 2)
        @test length(all_pairs_directed(5)) == 5 * 4
        @test length(opposite_edges(10)) == 10
        @test length(m_pairs(10, 15, MersenneTwister(42))) == 15

        g = make_ring_lattice(12, 4)
        @test nv(g) == 12 && ne(g) == 24
        @test all(degree(g, v) == 4 for v in vertices(g))   # 4-正则

        ws = make_watts_strogatz(20, 4, 0.2, MersenneTwister(7))
        @test nv(ws) == 20

        er = make_random_graph(30, 0.1, MersenneTwister(1))
        @test nv(er) == 30

        em = make_m_graph(20, 15, MersenneTwister(2))
        @test ne(em) == 15

        cd = make_complete_digraph(5)
        @test ne(cd) == 5 * 4

        reg = make_regular_graph(10, 3)
        @test all(degree(reg, v) == 3 for v in vertices(reg))
        @test_throws ArgumentError make_regular_graph(9, 3)
    end

    @testset "traversal helpers directly called" begin
        g = make_ring_lattice(12, 4)
        @test length(reachable_nodes_bfs(g, 1)) == 12
        @test length(reachable_nodes(g, 1)) == 12
        @test length(reachable_nodes(g, 1; directed = true)) == 12
        @test length(reachable_nodes_precheck(g, 1)) == 12
        @test GraphBook.is_connected(g)
        d = shortest_path_dijkstra(g, 1)
        @test d[1] == 0
        @test maximum(values(d)) == 3
    end

    @testset "metric helpers directly called" begin
        g = make_ring_lattice(12, 4)
        @test characteristic_path_length(g) > 0
        ls = sample_path_lengths(g, MersenneTwister(3); trials = 50)
        @test !isempty(ls)
        @test estimate_path_length(g, MersenneTwister(3); trials = 50) > 0
        @test node_clustering(g, 1) == 0.5
        @test clustering_coefficient(g) == 0.5
        p = prob_connected(10, 0.5, 5, MersenneTwister(4))
        @test 0.0 <= p <= 1.0
    end

    @testset "network helpers directly called" begin
        g, _ = kite_graph()
        @test length(degree_sequence(g)) == 10
        support, pmf, ccdf = pmf_ccdf(degree_sequence(g))
        @test support[1] == 0
        @test isapprox(sum(pmf), 1.0; atol = 1e-12)
        @test ccdf[1] ≈ 1.0
        @test diameter_pair(eight_node_graph()[1]) == (1, 5)
        @test reciprocity_directed(reciprocity_graph()[1]) ≈ 8 / 13
        ag = SimpleGraph(6)
        add_edge!(ag, 1, 2); add_edge!(ag, 2, 3); add_edge!(ag, 4, 5)
        rho = attribute_assortativity(ag, [0, 0, 0, 1, 1, 1])
        @test !isnan(rho) && -1.0 <= rho <= 1.0
        @test nv(karate_graph()) == 34 && ne(karate_graph()) == 78
        @test ne(path_graph_n(10)) == 9
        # 6 actors (1..6) + 4 events (7..10)
        bb = SimpleGraph(10)
        for (a, ev) in [(1,7),(1,8),(2,8),(2,9),(3,9),(3,10),
                        (4,7),(4,10),(5,8),(5,9),(6,10)]
            add_edge!(bb, a, ev)
        end
        bproj, _ = bipartite_projection(bb, collect(1:6))
        @test nv(bproj) == 6 && ne(bproj) > 0
    end

    # -------------------------------------------------------------- 双轨契约 --
    if isfile(BASELINE)
        include(BASELINE)
        @testset "contracts/repro (Python 双轨基线)" begin
            kite, kite_labels = kite_graph()
            @test contract_eq(degree_centrality(kite), REPRO.kite_deg; rtol = 1e-12)
            @test contract_eq(closeness_centrality(kite), REPRO.kite_clo; rtol = 1e-12)
            @test contract_eq(betweenness_centrality(kite), REPRO.kite_bet; rtol = 1e-12)
            @test kite_labels == REPRO.kite_order

            e8, e8_labels = eight_node_graph()
            ecc = collect(eccentricity(e8))
            # Python 的 e8_order 为插入序 A,B,D,C,E,F,G,H；Julia 顶点序为 A..H
            e8_idx = [findfirst(==(l), e8_labels) for l in REPRO.e8_order]
            @test contract_eq(ecc[e8_idx], REPRO.e8_ecc; rtol = 1e-12)
            @test diameter(e8) == REPRO.e8_diameter
            @test radius(e8) == REPRO.e8_radius
            dp = diameter_pair(e8)
            @test e8_labels[dp[1]] == REPRO.e8_diam_pair[1]
            @test e8_labels[dp[2]] == REPRO.e8_diam_pair[2]

            prg, prlabels = pagerank_graph()
            pr = pagerank(prg, 0.85)
            pr_idx = [findfirst(==(l), prlabels) for l in REPRO.pr_order]
            @test contract_eq(pr[pr_idx], REPRO.pr_values; rtol = 1e-12)

            @test isapprox(reciprocity_directed(reciprocity_graph()[1]), REPRO.reciprocity; rtol = 1e-12)

            kar = karate_graph()
            cn = core_number(kar)
            core_dist = [count(==(k), cn) for k in 1:4]
            @test contract_eq(core_dist, REPRO.karate_core_dist; rtol = 1e-12)

            ring = make_ring_lattice(12, 4)
            @test isapprox(clustering_coefficient(ring), REPRO.ring_clustering; rtol = 1e-12)
            @test isapprox(characteristic_path_length(ring), REPRO.ring_pathlen; rtol = 1e-12)
            @test length(reachable_nodes_bfs(ring, 1)) == REPRO.ring_reach
            d0 = [get(shortest_path_dijkstra(ring, 1), v, -1) for v in vertices(ring)]
            @test contract_eq(d0, REPRO.ring_dist0; rtol = 1e-12)

            cd = make_complete_digraph(5)
            @test isapprox(density(cd), REPRO.cdig_density; rtol = 1e-12)
            @test isapprox(reciprocity_directed(cd), REPRO.cdig_recip; rtol = 1e-12)

            bb = SimpleGraph(10)
            for (a, ev) in [(1,7),(1,8),(2,8),(2,9),(3,9),(3,10),
                            (4,7),(4,10),(5,8),(5,9),(6,10)]
                add_edge!(bb, a, ev)
            end
            bproj, _ = bipartite_projection(bb, collect(1:6))
            proj_edges = sort([sort([src(e), dst(e)]) for e in edges(bproj)])
            @test proj_edges == [collect(v) for v in REPRO.proj_edges]

            eg = SimpleGraph(12)
            events = [[1,2,3,4],[4,5,6],[6,7,8,9],[1,9,10,11],[11,12]]
            for members in events, i in eachindex(members), j in eachindex(members)
                if i < j
                    add_edge!(eg, members[i], members[j])
                end
            end
            @test isapprox(density(eg), REPRO.ego_all_density; rtol = 1e-12)
            alters = setdiff(collect(neighbors(eg, 4)), [4])
            @test length(alters) == REPRO.ego_alter_count
        end
    else
        @info "跳过 contracts/repro：先运行 python tests/export_baselines.py 生成基线"
    end
end

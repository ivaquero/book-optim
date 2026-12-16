# ----------------------------------------------------------------------------
# 随机图与遍历算法 —— 移植自 python/graphs.py
#
# 数值语义逐行对齐原实现：节点在 Julia 侧统一用 1-based 整数索引；随机数一律
# 显式接受 `rng::AbstractRNG`，由调用方用 MersenneTwister(seed) 构造，不用全局态。
# ----------------------------------------------------------------------------

"""
    adjacent_edges(n, halfk)

每个节点与环上单侧 `halfk` 个邻居连边（`i < j`，去重），环格度为 `2*halfk`。
"""
function adjacent_edges(n::Integer, halfk::Integer)
    edges = Tuple{Int,Int}[]
    for i in 0:(n - 1)
        u = i
        for j in (i + 1):(i + halfk)
            v = j % n
            push!(edges, (u, v))
        end
    end
    return edges
end

"""
    all_pairs_undirected(n)

每个无序对 `(u, v)` 恰好一次（`u < v`，0-based 整数）。
"""
function all_pairs_undirected(n::Integer)
    edges = Tuple{Int,Int}[]
    for i in 0:(n - 1), j in 0:(n - 1)
        if i < j
            push!(edges, (i, j))
        end
    end
    return edges
end

"""
    all_pairs_directed(n)

每个有序对 `(u, v)`，`u != v`（0-based 整数）。
"""
function all_pairs_directed(n::Integer)
    edges = Tuple{Int,Int}[]
    for i in 0:(n - 1), j in 0:(n - 1)
        if i != j
            push!(edges, (i, j))
        end
    end
    return edges
end

"""
    make_ring_lattice(n, k)

`n` 节点、`k` 度（k 为偶数）的环形格。返回 `SimpleGraph{Int}`，0-based 节点
映射为 1-based：`u -> u+1`。
"""
function make_ring_lattice(n::Integer, k::Integer)
    g = SimpleGraph(Int(n))
    for (u, v) in adjacent_edges(n, k ÷ 2)
        add_edge!(g, u + 1, v + 1)
    end
    return g
end

"""
    make_watts_strogatz(n, k, p, rng)

Watts–Strogatz 小世界图：先建环格，再以概率 `p` 把每条边重连到随机的非邻居。
重连候选与 Python 一致（按 0-based 节点升序，排除自身与已存在的边）。
"""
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

"""
    make_random_graph(n, p, rng)

Erdős–Rényi `G(n, p)`：每个可能边以概率 `p` 独立出现。
"""
function make_random_graph(n::Integer, p::Real, rng::AbstractRNG)
    g = SimpleGraph(Int(n))
    for (u, v) in all_pairs_undirected(n)
        if rand(rng) < p
            add_edge!(g, u + 1, v + 1)
        end
    end
    return g
end

"""
    m_pairs(n, m, rng)

从所有无向对里无放回均匀抽取 `m` 个（0-based 元组）。
"""
function m_pairs(n::Integer, m::Integer, rng::AbstractRNG)
    pairs = all_pairs_undirected(n)
    idx = randperm(rng, length(pairs))[1:Int(m)]
    return [pairs[i] for i in idx]
end

"""
    make_m_graph(n, m, rng)

Erdős–Rényi `G(n, m)`：`n` 节点、恰好 `m` 条随机边。
"""
function make_m_graph(n::Integer, m::Integer, rng::AbstractRNG)
    g = SimpleGraph(Int(n))
    for (u, v) in m_pairs(n, m, rng)
        add_edge!(g, u + 1, v + 1)
    end
    return g
end

"""
    make_complete_digraph(n)

`n` 节点完全有向图（每对不同节点双向有弧）。
"""
function make_complete_digraph(n::Integer)
    g = SimpleDiGraph(Int(n))
    for (u, v) in all_pairs_directed(n)
        add_edge!(g, u + 1, v + 1)
    end
    return g
end

"""
    opposite_edges(n)

每个节点连向环上正对面的节点（0-based 元组）。
"""
function opposite_edges(n::Integer)
    edges = Tuple{Int,Int}[]
    for i in 0:(n - 1)
        j = i + n ÷ 2
        push!(edges, (i, j % n))
    end
    return edges
end

"""
    make_regular_graph(n, k)

`n` 节点 `k` 度正则图：环邻居 + （k 为奇数时）正对面边。`n` 为偶数且 k 奇数时可行。
"""
function make_regular_graph(n::Integer, k::Integer)
    a, b = divrem(k, 2)
    g = SimpleGraph(Int(n))
    for (u, v) in adjacent_edges(n, a)
        add_edge!(g, u + 1, v + 1)
    end
    if b != 0
        if isodd(n)
            throw(ArgumentError("Can not make a regular graph"))
        end
        for (u, v) in opposite_edges(n)
            add_edge!(g, u + 1, v + 1)
        end
    end
    return g
end

# -------------------------------------------------------------- traversals --

"""
    reachable_nodes_bfs(g, start)

从 `start` 出发按层序 BFS 可达的全部节点（`Set{Int}`，1-based）。
"""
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

"""
    reachable_nodes(g, start; directed=false)

DFS 可达集；`directed=true` 时沿出边（successors）。
"""
function reachable_nodes(g::AbstractGraph, start::Integer; directed::Bool = false)
    seen = Set{Int}()
    stack = [start]
    while !isempty(stack)
        node = pop!(stack)
        if !(node in seen)
            push!(seen, node)
            nbrs = directed ? outneighbors(g, node) : neighbors(g, node)
            append!(stack, nbrs)
        end
    end
    return seen
end

"""
    reachable_nodes_precheck(g, start)

DFS 可达集，扩展前先剔除已见邻居（常数级加速）。
"""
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

"""
    shortest_path_dijkstra(g, source)

单位权图从 `source` 出发的逐层最短跳数，返回 `Dict{node => hops}`。
等价于 Python 的层扫 BFS 版本（非 heap Dijkstra）。
"""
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

"""
    is_connected(g)

从首节点可达全部节点则为连通（无向图）。
"""
is_connected(g::AbstractGraph) = length(reachable_nodes(g, first(vertices(g)))) == nv(g)

"""
    prob_connected(n, p, iters, rng)

`iters` 次独立 G(n,p) 抽样中连通的比例。
"""
function prob_connected(n::Integer, p::Real, iters::Integer, rng::AbstractRNG)
    hits = 0
    for _ in 1:iters
        g = make_random_graph(n, p, rng)
        if is_connected(g)
            hits += 1
        end
    end
    return hits / iters
end

# -------------------------------------------------------------- path lengths --

"""
    characteristic_path_length(g)

所有可达点对（含自环 0）的最短路径长度均值，对应 Python 的
`np.mean(list(nx.shortest_path_length(g)))` 展开值。
"""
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

"""
    sample_path_lengths(g, rng; trials=1000)

`trials` 对随机节点的最短路径长度（0-based 节点值，与 Python `rng.choice`
语义一致），过滤自对与不可达对。返回 `Vector{Int}`。
"""
function sample_path_lengths(g::AbstractGraph, rng::AbstractRNG; trials::Integer = 1000)
    nodes = collect(vertices(g))
    if length(nodes) < 2
        return Int[]
    end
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

"""
    estimate_path_length(g, rng; trials=1000)

`sample_path_lengths` 的均值；无有效样本时返回 NaN。
"""
function estimate_path_length(g::AbstractGraph, rng::AbstractRNG; trials::Integer = 1000)
    ls = sample_path_lengths(g, rng; trials = trials)
    return isempty(ls) ? NaN : mean(ls)
end

# -------------------------------------------------------------- clustering --

"""
    node_clustering(g, u)

节点 `u` 的局部聚集系数（邻居间实际边数 / 可能边数）；度 < 2 返回 NaN。
"""
function node_clustering(g::AbstractGraph, u::Integer)
    nbrs = collect(neighbors(g, u))
    k = length(nbrs)
    if k < 2
        return NaN
    end
    possible = binomial(k, 2)
    exist = 0
    for i in eachindex(nbrs), j in eachindex(nbrs)
        if i < j && has_edge(g, nbrs[i], nbrs[j])
            exist += 1
        end
    end
    return exist / possible
end

"""
    clustering_coefficient(g)

全图平均局部聚集系数（忽略 NaN）。
"""
function clustering_coefficient(g::AbstractGraph)
    vals = [node_clustering(g, u) for u in vertices(g)]
    good = filter(!isnan, vals)
    return isempty(good) ? NaN : sum(good) / length(good)
end

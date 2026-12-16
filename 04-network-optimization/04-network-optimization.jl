### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd30bf0-f972-11f1-ac3a-abcd0cbf8a96
md"""
## 依赖导入

本案例集以 `Graphs` 建立图结构，并自写 Floyd–Warshall、Dijkstra、Prim、最大流与最小费用流算法求解各类图优化问题（最短路径、最小生成树、最大流、图着色、TSP 等）；用 `JuMP` + `HiGHS`/`SCIP` 建立整数/线性（二次）规划模型求解运筹优化实例；绘图使用 `GraphMakie` + `CairoMakie`，`XLSX`/`DelimitedFiles` 负责 Excel/文本导出，`Distributions` 提供 PERT 的正态概率计算。
"""

# ╔═╡ cbd30bf0-f972-11f1-ae24-fff94c784667
begin
    using Graphs
    using GraphMakie, NetworkLayout
    using CairoMakie
    using JuMP, HiGHS, SCIP
    using LinearAlgebra, Statistics, Random, DelimitedFiles
    using DataFrames, XLSX
    using Distributions: Normal, cdf, quantile

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    # ---------------- 图算法辅助 ----------------
    # Floyd–Warshall：W 为邻接权矩阵（无边为 Inf，对角线 0），返回全源最短路矩阵
    function floyd(W::AbstractMatrix)
        n = size(W, 1)
        d = Float64.(copy(W))
        for k in 1:n, i in 1:n, j in 1:n
            d[i, j] > d[i, k] + d[k, j] && (d[i, j] = d[i, k] + d[k, j])
        end
        return d
    end

    # Floyd–Warshall 同时记录下一跳，便于还原任意两点间路径
    function floyd_with_next(W::AbstractMatrix)
        n = size(W, 1)
        d = Float64.(copy(W))
        nxt = zeros(Int, n, n)
        for i in 1:n, j in 1:n
            (i != j && isfinite(W[i, j])) && (nxt[i, j] = j)
        end
        for k in 1:n, i in 1:n, j in 1:n
            if d[i, k] + d[k, j] < d[i, j]
                d[i, j] = d[i, k] + d[k, j]
                nxt[i, j] = nxt[i, k]
            end
        end
        return d, nxt
    end

    function floyd_path(nxt::AbstractMatrix, i::Integer, j::Integer)
        path = [i]
        while path[end] != j
            k = nxt[path[end], j]
            k == 0 && break
            push!(path, k)
        end
        return path
    end

    # Dijkstra（邻接矩阵版）：返回（最短路长度向量, 前驱向量）
    function dijkstra(W::AbstractMatrix, s::Integer)
        n = size(W, 1)
        dist = fill(Inf, n)
        prev = zeros(Int, n)
        visited = falses(n)
        dist[s] = 0.0
        for _ in 1:n
            u = 0
            best = Inf
            for i in 1:n
                if !visited[i] && dist[i] < best
                    best = dist[i]
                    u = i
                end
            end
            u == 0 && break
            visited[u] = true
            for v in 1:n
                if !visited[v] && isfinite(W[u, v]) && dist[u] + W[u, v] < dist[v]
                    dist[v] = dist[u] + W[u, v]
                    prev[v] = u
                end
            end
        end
        return dist, prev
    end

    function dijkstra_path(prev::AbstractVector, s::Integer, t::Integer)
        path = [t]
        k = t
        while k != s
            k = prev[k]
            k == 0 && break
            pushfirst!(path, k)
        end
        return path
    end

    # Prim 最小生成树（邻接矩阵版）：返回 (u, v, w) 列表
    function prim_mst(W::AbstractMatrix)
        n = size(W, 1)
        inT = falses(n)
        inT[1] = true
        res = Tuple{Int,Int,Float64}[]
        for _ in 2:n
            best = Inf
            bi = 0
            bj = 0
            for i in 1:n
                inT[i] || continue
                for j in 1:n
                    if !inT[j] && W[i, j] < best
                        best = W[i, j]
                        bi = i
                        bj = j
                    end
                end
            end
            inT[bj] = true
            push!(res, (bi, bj, best))
        end
        return res
    end

    # Edmonds–Karp 最大流：C 为容量矩阵（0 表示无弧，允许反向弧同时存在），
    # 返回（最大流量, 流量矩阵），流量矩阵只在原始弧上取值且非负
    function max_flow(C::AbstractMatrix, s::Integer, t::Integer)
        n = size(C, 1)
        F = zeros(n, n)
        total = 0.0
        while true
            par = zeros(Int, n)
            par[s] = -1
            q = [s]
            while !isempty(q) && par[t] == 0
                u = popfirst!(q)
                for v in 1:n
                    # 残量 = 正向剩余容量 + 可抵消的反向流量
                    if par[v] == 0 && v != s && (C[u, v] - F[u, v] + F[v, u]) > 0
                        par[v] = u
                        push!(q, v)
                    end
                end
            end
            par[t] == 0 && break
            aug = Inf
            v = t
            while v != s
                u = par[v]
                aug = min(aug, C[u, v] - F[u, v] + F[v, u])
                v = u
            end
            v = t
            while v != s
                u = par[v]
                a = min(aug, C[u, v] - F[u, v])
                F[u, v] += a
                b = aug - a
                if b > 0
                    F[v, u] -= b
                end
                v = u
            end
            total += aug
        end
        return total, F
    end

    # 最小费用最大流（逐次最短路 + Bellman–Ford）：返回（总流量, 流量矩阵, 最小费用）
    function max_flow_min_cost(C::AbstractMatrix, P::AbstractMatrix, s::Integer, t::Integer)
        n = size(C, 1)
        R = copy(C)
        K = copy(P)
        while true
            dist = fill(Inf, n)
            par = zeros(Int, n)
            dist[s] = 0.0
            for _ in 1:n-1
                upd = false
                for u in 1:n
                    isfinite(dist[u]) || continue
                    for v in 1:n
                        if R[u, v] > 0 && dist[u] + K[u, v] < dist[v]
                            dist[v] = dist[u] + K[u, v]
                            par[v] = u
                            upd = true
                        end
                    end
                end
                upd || break
            end
            isfinite(dist[t]) || break
            aug = Inf
            v = t
            while v != s
                u = par[v]
                aug = min(aug, R[u, v])
                v = u
            end
            v = t
            while v != s
                u = par[v]
                R[u, v] -= aug
                R[v, u] += aug
                K[v, u] = -K[u, v]
                v = u
            end
        end
        F = [C[i, j] > 0 ? max(C[i, j] - R[i, j], 0.0) : 0.0 for i in 1:n, j in 1:n]
        cost = sum(F[i, j] * P[i, j] for i in 1:n, j in 1:n if C[i, j] > 0)
        return sum(F), F, cost
    end

    # ---------------- 绘图辅助 ----------------
    circular_pos(n::Integer; radius::Real = 1.0) =
        [Point2f(radius * cos(2π * (i - 1) / n), radius * sin(2π * (i - 1) / n)) for i in 1:n]

    function clean_ax!(ax)
        hidespines!(ax)
        hidexdecorations!(ax; grid = true)
        hideydecorations!(ax; grid = true)
        ax.autolimitaspect = 1
        return ax
    end
end

# ╔═╡ cbd30bf0-f972-11f1-bd53-2397a396ea11
md"""
## 全局绘图配置

设置全局字号 16 并指定中文字体，使后续各网络图的节点与边标签文字统一放大、清晰可读。
"""

# ╔═╡ cbd30bf0-f972-11f1-b3ac-4bc0de8fda96
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize = 16, fonts = (; regular = cjk, bold = cjk))
    nothing
end

# ╔═╡ cbd30bf0-f972-11f1-9bc3-63e589dafd30
md"""
## 4.1  铁路—公路联合调运的运费矩阵与购运优化

构造 7 个产地 $S_i$、15 个公路站 $A_i$、17 个铁路站 $B_i$ 共 39 个顶点。先建铁路赋权图 `G1`，用 Floyd–Warshall 求最短距离矩阵 `d1`，再按距离分段折算为单位运价矩阵 `c1`（0 元、20…60 元及每超 100 公里加收 5 元）；建公路赋权图 `G2`，由其邻接矩阵 `c2` 得到每公里 0.1 的公路费用并与 `c1` 逐元素取小合并为综合费用图 `G3`，再次 Floyd 得到运价矩阵，截取 7×15 的产—销运费块 `c5` 写入 `data/6_1.xlsx`。随后用 `JuMP` + `SCIP` 建立购运整数规划（含二次惩罚项）：以产量上限 `s`、购价 `p`、铁路运能 `b` 组合出购运总费用 `c`，决策变量为调运量 `x`、累计量 `y/z` 与 0–1 开通变量 `t`，最小化总费用加二次惩罚，约束包含产/销平衡、铁路运量递推与容量；求解并打印最优值与最优解，再把费用矩阵、解分别写入 Excel 的 Sheet2、Sheet3（源程序 anli6_1.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-8533-63b69f9120e7
let
    s1 = ["S" * string(i) for i in 1:7]
    s2 = ["A" * string(i) for i in 1:15]
    s3 = ["B" * string(i) for i in 1:17]
    L = vcat(s1, s2, s3)
    idx = Dict(v => i for (i, v) in enumerate(L))
    n = length(L)
    L1 = [
        ("B1","B3",450), ("B2","B3",80), ("B3","B5",1150), ("B5","B8",1100),
        ("B4","B6",306), ("B6","B7",195), ("S1","B7",20), ("S1","B8",202),
        ("S2","B8",1200), ("B8","B9",720), ("S3","B9",690), ("B9","B10",520),
        ("B10","B12",170), ("S4","B12",690), ("S5","B11",462), ("B11","B12",88),
        ("B12","B14",160), ("B13","B14",70), ("B14","B15",320), ("B15","B16",160),
        ("S6","B16",70), ("B16","B17",290), ("S7","B17",30),
    ]
    W1 = fill(Inf, n, n)
    for i in 1:n
        W1[i, i] = 0.0
    end
    for (u, v, w) in L1
        W1[idx[u], idx[v]] = w
        W1[idx[v], idx[u]] = w
    end
    d1 = floyd(W1)
    c1 = fill(Inf, n, n)
    c1[d1 .== 0] .= 0
    for (lo, hi, val) in [(0, 300, 20), (300, 350, 23), (350, 400, 26), (400, 450, 29),
                          (450, 500, 32), (500, 600, 37), (600, 700, 44), (700, 800, 50),
                          (800, 900, 55), (900, 1000, 60)]
        c1[(d1 .> lo) .& (d1 .<= hi)] .= val
    end
    ind = (d1 .> 1000) .& isfinite.(d1)
    c1[ind] .= 60 .+ 5 .* ceil.(d1[ind] ./ 100 .- 10)

    L2 = [
        ("A1","A2",104), ("A2","B1",3), ("A2","A3",301), ("A3","B2",2),
        ("A3","A4",750), ("A4","B5",600), ("A4","A5",606), ("A5","B4",10),
        ("A5","A6",194), ("A6","B6",5), ("A6","A7",205), ("A7","B7",10),
        ("S1","A7",31), ("A7","A8",201), ("A8","B8",12), ("A8","A9",680),
        ("A9","B9",42), ("A9","A10",480), ("A10","B10",70), ("A10","A11",300),
        ("A11","B11",10), ("A11","A12",220), ("A12","B13",10), ("A12","A13",210),
        ("A13","B15",62), ("A13","A14",420), ("S6","A14",110), ("A14","B16",30),
        ("A14","A15",500), ("A15","B17",20), ("S7","A15",20),
    ]
    c2 = zeros(n, n)
    for (u, v, w) in L2
        c2[idx[u], idx[v]] = w
        c2[idx[v], idx[u]] = w
    end
    c2[c2 .== 0] .= Inf
    c3 = min.(c1, 0.1 .* c2)
    c4 = floyd(c3)
    c5 = c4[1:7, 8:22]

    s = [800.0, 800, 1000, 2000, 2000, 2000, 3000]
    p = [160.0, 155, 155, 160, 155, 150, 160]
    b = [104.0, 301, 750, 606, 194, 205, 201, 680, 480, 300, 220, 210, 420, 500]
    c = repeat(reshape(p, 7, 1), 1, 15) .+ c5

    model = Model(SCIP.Optimizer)
    set_silent(model)
    @variable(model, x[1:7, 1:15], Int)
    @variable(model, y[1:15] >= 0)
    @variable(model, z[1:15] >= 0)
    @variable(model, t[1:7], Int)
    @objective(model, Min, sum(c .* x) + 0.05 * (sum(y .^ 2) + sum(y) + sum(z .^ 2) + sum(z)))
    @constraint(model, 500 .* t .<= vec(sum(x, dims=2)))
    @constraint(model, vec(sum(x, dims=2)) .<= s .* t)
    @constraint(model, vec(sum(x, dims=1)) .== y .+ z)
    @constraint(model, y[2:15] .+ z[1:14] .== b)
    @constraint(model, y[1] == 0)
    @constraint(model, z[15] == 0)
    @constraint(model, t .>= 0)
    @constraint(model, t .<= 1)
    @constraint(model, x .>= 0)
    optimize!(model)
    xv = value.(x)
    println("最优值为：", objective_value(model))
    println("最优解为：\n", xv)

    # 写入 data/6_1.xlsx：Sheet1 为运费矩阵 c5，Sheet2 为费用矩阵 c，Sheet3 为最优调运方案
    XLSX.openxlsx(datapath("6_1.xlsx"), mode="w") do xf
        sh1 = xf[1]
        XLSX.rename!(sh1, "Sheet1")
        for i in 1:7, j in 1:15
            sh1[i, j] = c5[i, j]
        end
        XLSX.addsheet!(xf, "Sheet2")
        sh2 = xf["Sheet2"]
        for i in 1:7, j in 1:15
            sh2[i, j] = c[i, j]
        end
        XLSX.addsheet!(xf, "Sheet3")
        sh3 = xf["Sheet3"]
        for i in 1:7, j in 1:15
            sh3[i, j] = xv[i, j]
        end
    end
end

# ╔═╡ cbd30bf0-f972-11f1-b78d-6f3d72d2d73e
md"""
## 4.3  立方图的两种画法

生成 3-正则的立方体图 `G`（8 顶点、12 条边）并并排绘制两幅子图：左图用弹簧布局直接显示顶点标号 0~7；右图用圆形布局，把顶点 0~7 重命名为 v1~v8，并以黄色方形节点、蓝色边呈现（源程序 ex6_3.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-824b-cbb34884fc58
let
    E = [(1,2), (2,3), (3,4), (4,1), (5,6), (6,7), (7,8), (8,5), (1,5), (2,6), (3,7), (4,8)]
    g = SimpleGraph(8)
    for (u, v) in E
        add_edge!(g, u, v)
    end
    fig = Figure(size = (900, 420))
    ax1 = Axis(fig[1, 1])
    ax2 = Axis(fig[1, 2])
    # 左图：默认弹簧布局 + 顶点标号 0~7
    pos1 = spring(g; seed = 1)
    graphplot!(ax1, g; pos = pos1, nlabels = string.(0:7), node_color = :steelblue)
    clean_ax!(ax1)
    # 右图：圆形布局，v1~v8，黄色方形节点、蓝色边
    pos2 = circular_pos(8)
    graphplot!(ax2, g; pos = pos2, nlabels = ["v" * string(i) for i in 1:8],
        node_color = :yellow, node_marker = :rect, edge_color = :blue)
    clean_ax!(ax2)
    fig
end

# ╔═╡ cbd30bf0-f972-11f1-9df7-b16541ca8681
md"""
## 4.4  图的顶点、边与邻接表

演示无向图的基本操作：添加顶点、添加无权边与赋权边（其中顶点 1–2 边的权重为 0.5），边权为 0.3、0.9、0.5、1.2 的四条边批量加入，最后分别打印邻接表字典与邻接表列表（源程序 ex6_4.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-8ceb-cd7d7a8d2b21
let
    # 字典式邻接表：邻接点 => 边属性字典
    adj = Dict{Any,Dict{Any,Dict{String,Float64}}}()
    function add_node!(v)
        haskey(adj, v) || (adj[v] = Dict{Any,Dict{String,Float64}}())
    end
    function add_edge!(u, v; weight = nothing)
        add_node!(u)
        add_node!(v)
        attrs = weight === nothing ? Dict{String,Float64}() : Dict("weight" => weight)
        adj[u][v] = attrs
        adj[v][u] = attrs
    end
    add_node!(1)
    add_node!("A")
    add_node!("B")
    add_edge!("A", "B")
    add_edge!(1, 2; weight = 0.5)
    e = [("A", "B", 0.3), ("B", "C", 0.9), ("A", "C", 0.5), ("C", "D", 1.2)]
    for (u, v, w) in e
        add_edge!(u, v; weight = w)
    end
    println(adj)
    println([(k, adj[k]) for k in keys(adj)])
end

# ╔═╡ cbd30bf0-f972-11f1-af2d-efe1bf1a0ec4
md"""
## 4.5  有向图与邻接矩阵

按边表建立 6 个顶点的有向图，采用圆形布局绘制并加粗标签、黄色节点，再导出并打印邻接矩阵（源程序 ex6_5.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-b430-078c716c1124
let
    E = [(1,2), (1,3), (2,3), (3,2), (3,5), (4,2), (4,6), (5,2), (5,4), (6,5)]
    g = SimpleDiGraph(6)
    for (u, v) in E
        add_edge!(g, u, v)
    end
    pos = circular_pos(6)
    fig = Figure(size = (480, 420))
    ax = Axis(fig[1, 1])
    graphplot!(ax, g; pos = pos, nlabels = string.(1:6), arrowshow = true,
        nlabels_fontweight = :bold, node_color = :yellow)
    clean_ax!(ax)
    W = zeros(Int, 6, 6)
    for e in edges(g)
        W[src(e), dst(e)] = 1
    end
    println(W)
    fig
end

# ╔═╡ cbd30bf0-f972-11f1-af00-93258eb99985
md"""
## 4.6  赋权图的邻接矩阵与边标签

构造含 4 顶点、5 条赋权边的无向图，得权重邻接矩阵 `W1` 与边权字典 `W2`；以弹簧布局绘制节点并在边上标注权重，打印邻接矩阵、邻接表字典/列表及邻居列表字典，最后把邻接矩阵以整数格式保存到 `data/6_6.txt`（源程序 ex6_6.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-a6ff-3dec578ca045
let
    E = [(1, 3, 10), (1, 4, 60), (2, 3, 5), (2, 4, 20), (3, 4, 1)]
    g = SimpleGraph(4)
    W1 = zeros(Int, 4, 4)
    W2 = Dict{Tuple{Int,Int},Int}()
    for (u, v, w) in E
        add_edge!(g, u, v)
        W1[u, v] = w
        W1[v, u] = w
        W2[(min(u, v), max(u, v))] = w
    end
    println("邻接矩阵为：\n", W1)
    adj = Dict(v => Dict{Int,Dict{String,Int}}() for v in 1:4)
    for e in edges(g)
        u, v = src(e), dst(e)
        adj[u][v] = Dict("weight" => W1[u, v])
        adj[v][u] = Dict("weight" => W1[u, v])
    end
    println("邻接表字典为：\n", adj)
    println("邻接表列表为：\n", [(v, adj[v]) for v in 1:4])
    println("列表字典为：\n", Dict(v => sort(collect(keys(adj[v]))) for v in 1:4))
    fig = Figure(size = (480, 420))
    ax = Axis(fig[1, 1])
    pos = spring(g; seed = 1)
    elabels = [string(W2[(min(src(e), dst(e)), max(src(e), dst(e)))]) for e in edges(g)]
    graphplot!(ax, g; pos = pos, nlabels = string.(1:4), nlabels_fontweight = :bold,
        elabels = elabels, node_color = :steelblue)
    clean_ax!(ax)
    writedlm(datapath("6_6.txt"), W1)
    fig
end

# ╔═╡ cbd30bf0-f972-11f1-bfec-d5f52a9b5f8b
md"""
## 4.7  Dijkstra 最短路径

在含 9 个顶点的赋权有向图上用 Dijkstra 算法求顶点 1 到 8 的最短路径及最小费用并打印（源程序 ex6_7.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-9645-99f513f777b0
let
    E = [
        (1, 2, 6), (1, 3, 3), (1, 4, 1), (2, 5, 1), (3, 2, 2), (3, 4, 2),
        (4, 6, 10), (5, 4, 6), (5, 6, 4), (5, 7, 3), (5, 8, 6), (6, 5, 10),
        (6, 7, 2), (7, 8, 4), (9, 5, 2), (9, 8, 3),
    ]
    W = fill(Inf, 9, 9)
    for i in 1:9
        W[i, i] = 0.0
    end
    for (u, v, w) in E
        W[u, v] = w
    end
    dist, prev = dijkstra(W, 1)
    path = dijkstra_path(prev, 1, 8)
    println("最短路径为：", path)
    println("最小费用为：", dist[8])
end

# ╔═╡ cbd30bf0-f972-11f1-82d7-87f02766a0af
md"""
## 4.8  Floyd 最短距离矩阵与全部最短路径

对 4 顶点赋权图用 Floyd–Warshall 求最短距离矩阵并打印，再还原各顶点对之间的最短路径，按上三角逐对输出（源程序 ex6_8.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-955d-67e47bfe3223
let
    E = [(1, 3, 10), (1, 4, 60), (2, 3, 5), (2, 4, 20), (3, 4, 1)]
    W = fill(Inf, 4, 4)
    for i in 1:4
        W[i, i] = 0.0
    end
    for (u, v, w) in E
        W[u, v] = w
        W[v, u] = w
    end
    d, nxt = floyd_with_next(W)
    println("最短距离矩阵为：\n", d)
    for i in 1:3, j in i+1:4
        println("顶点$(i)到顶点$(j)的最短路径为：", floyd_path(nxt, i, j))
    end
end

# ╔═╡ cbd30bf0-f972-11f1-b3b0-19c759e6e015
md"""
## 4.9  由距离矩阵构造有向图并求最短路

以增量方式填出 6×6 的邻接距离矩阵 `a` 并构造赋权有向图，用 Dijkstra 求 0 到 5 的最短路径 `p` 与长度 `d`；采用圆形布局、把顶点标为 v1~v6 并显示边权，用红色加粗弧高亮最短路径，最后把结果保存为 `data/6_9.png`（源程序 ex6_9.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-b4b6-9b940249c7dd
let
    a = zeros(6, 6)
    a[1, 2:6] = [15, 20, 27, 37, 54]
    a[2, 3:6] = [15, 20, 27, 37]
    a[3, 4:6] = [16, 21, 28]
    a[4, 5:6] = [16, 21]
    a[5, 6] = 17
    W = fill(Inf, 6, 6)
    for i in 1:6
        W[i, i] = 0.0
    end
    g = SimpleDiGraph(6)
    wd = Dict{Tuple{Int,Int},Float64}()
    for i in 1:6, j in 1:6
        if a[i, j] > 0
            add_edge!(g, i, j)
            W[i, j] = a[i, j]
            wd[(i, j)] = a[i, j]
        end
    end
    dist, prev = dijkstra(W, 1)
    p = dijkstra_path(prev, 1, 6)
    println("path=", p .- 1)
    println("d=", dist[6])
    fig = Figure(size = (480, 420))
    ax = Axis(fig[1, 1])
    pos = circular_pos(6)
    elabels = [string(Int(round(wd[(src(e), dst(e))]))) for e in edges(g)]
    pedges = Set((p[k], p[k+1]) for k in firstindex(p):lastindex(p)-1)
    ecol = [((src(e), dst(e)) in pedges) ? :red : :black for e in edges(g)]
    ewid = [((src(e), dst(e)) in pedges) ? 3.0 : 1.0 for e in edges(g)]
    graphplot!(ax, g; pos = pos, nlabels = ["v" * string(i) for i in 1:6],
        nlabels_fontweight = :bold, node_color = :red, elabels = elabels,
        edge_color = ecol, edge_width = ewid, arrowshow = true)
    clean_ax!(ax)
    save(datapath("6_9.png"), fig; px_per_unit = 4)
    fig
end

# ╔═╡ cbd30bf0-f972-11f1-bffa-2d41ef1ddcc3
md"""
## 4.10  网络中心选址（最小化最大距离）

构造 6 顶点赋权图并求最短距离矩阵 `d`，逐行取最大距离得各顶点到最远点的距离，取其中最小值作为网络半径 `mmd`，其对应顶点编号 `ind` 即网络中心，打印矩阵、最小值与中心编号（源程序 ex6_10.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-8eff-c50bdcc1496d
let
    E = [(1,2,20), (1,5,15), (2,3,20), (2,4,60), (2,5,25), (3,4,30), (3,5,18), (5,6,15)]
    W = fill(Inf, 6, 6)
    for i in 1:6
        W[i, i] = 0.0
    end
    for (u, v, w) in E
        W[u, v] = w
        W[v, u] = w
    end
    d = floyd(W)
    md = [maximum(d[i, :]) for i in 1:6]
    mmd = minimum(md)
    ind = argmin(md)
    println(d)
    println("最小值为：", mmd)
    println("最小值的地址为：", ind)
end

# ╔═╡ cbd30bf0-f972-11f1-8199-f7718940e0f0
md"""
## 4.11  最短路问题的 0–1 规划模型

以边表初始化 6×6 对称代价矩阵 `a`（缺边置 10 万），用 `JuMP` + `HiGHS` 建立流量守恒型 0–1 整数规划：`x[i,j]` 表示是否选弧，目标最小化选中弧的总权，约束为源点发出 1 条、汇点收入 0 条外发的净平衡、其余点进出弧数相等且 `0≤x≤1`；求解并打印最优值、解矩阵及最短路端点下标（源程序 ex6_11.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-b1e9-e5e631f1f188
let
    E = [
        (1, 2, 18), (1, 5, 15), (2, 3, 20), (2, 4, 60), (2, 5, 12),
        (3, 4, 30), (3, 5, 18), (4, 6, 10), (5, 6, 15),
    ]
    a = fill(100000.0, 6, 6)
    for (u, v, w) in E
        a[u, v] = w
        a[v, u] = w
    end
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:6, 1:6] <= 1, Int)
    @objective(model, Min, sum(a .* x))
    @constraint(model, sum(x[2, :]) == 1)
    @constraint(model, sum(x[:, 2]) == 0)
    @constraint(model, sum(x[:, 4]) == 1)
    for i in setdiff(1:6, [2, 4])
        @constraint(model, sum(x[i, :]) == sum(x[:, i]))
    end
    optimize!(model)
    nz = findall(>(0.5), value.(x))
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(x))
    println("最短路径的起点：", [I[1] for I in nz])
    println("最短路径的终点：", [I[2] for I in nz])
end

# ╔═╡ cbd30bf0-f972-11f1-a71c-21852c3f5b92
md"""
## 4.12  最小生成树及其权重

在 9 顶点赋权图上用 Prim 算法求最小生成树 `T`，由邻接矩阵元素之和除以 2 得树权 `w` 并打印；在圆形布局下并排绘制原连通图与最小生成树，各自标注顶点与边权（源程序 ex6_12.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-9d1b-eb82c197f69d
let
    E = [
        (0, 1, 2), (0, 2, 1), (0, 3, 3), (0, 4, 4), (0, 5, 4), (0, 6, 2),
        (0, 7, 5), (0, 8, 4), (1, 2, 4), (1, 8, 1), (2, 3, 1), (3, 4, 1),
        (4, 5, 5), (5, 6, 2), (6, 7, 3), (7, 8, 5),
    ]
    W = fill(Inf, 9, 9)
    for i in 1:9
        W[i, i] = 0.0
    end
    for (u, v, w) in E
        W[u+1, v+1] = w
        W[v+1, u+1] = w
    end
    TE = prim_mst(W)
    c = zeros(Int, 9, 9)
    g = SimpleGraph(9)
    gT = SimpleGraph(9)
    for (u, v, w) in E
        add_edge!(g, u+1, v+1)
    end
    for (u, v, w) in TE
        c[u, v] = Int(round(w))
        c[v, u] = Int(round(w))
        add_edge!(gT, u, v)
    end
    println("邻接矩阵 c=\n", c)
    w = sum(c) / 2
    println("最小生成树的权重 W=", w)

    pos = circular_pos(9)
    fig = Figure(size = (900, 420))
    ax1 = Axis(fig[1, 1])
    ax2 = Axis(fig[1, 2])
    wd = Dict{Tuple{Int,Int},Int}()
    for (u, v, w) in E
        wd[(u+1, v+1)] = w
        wd[(v+1, u+1)] = w
    end
    el1 = [string(wd[(src(e), dst(e))]) for e in edges(g)]
    graphplot!(ax1, g; pos = pos, nlabels = string.(0:8), elabels = el1, node_color = :steelblue)
    clean_ax!(ax1)
    wdT = Dict((min(u, v), max(u, v)) => Int(round(w)) for (u, v, w) in TE)
    el2 = [string(wdT[(min(src(e), dst(e)), max(src(e), dst(e)))]) for e in edges(gT)]
    graphplot!(ax2, gT; pos = pos, nlabels = string.(0:8), nlabels_fontweight = :bold,
        elabels = el2, node_color = :steelblue)
    clean_ax!(ax2)
    fig
end

# ╔═╡ cbd30bf0-f972-11f1-8496-f19d209024cd
md"""
## 4.13  旅行商问题（TSP）的整数规划

以边表构造 9×9 代价矩阵 `a`，用 `JuMP` + `HiGHS` 建立 TSP 模型：`x[i,j]` 决定弧是否入选、`u` 为子序消除变量，目标最小化总行程，约束含起点发出弧数、每点恰入一次及 MTZ 圈消除不等式；求解后打印最优值、解矩阵与非零弧端点（源程序 ex6_13.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-be6f-1f28e3fd9fbe
let
    E = [
        (0, 1, 2), (0, 2, 1), (0, 3, 3), (0, 4, 4), (0, 5, 4), (0, 6, 2),
        (0, 7, 5), (0, 8, 4), (1, 2, 4), (1, 8, 1), (2, 3, 1), (3, 4, 1),
        (4, 5, 5), (5, 6, 2), (6, 7, 3), (7, 8, 5),
    ]
    a = fill(10000.0, 9, 9)
    for (u, v, w) in E
        a[u+1, v+1] = w
        a[v+1, u+1] = w
    end
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:9, 1:9] <= 1, Int)
    @variable(model, u[1:9] >= 0)
    @objective(model, Min, sum(a .* x))
    @constraint(model, sum(x[1, :]) >= 1)
    @constraint(model, u[1] == 0)
    @constraint(model, [i=2:9], u[i] >= 1)
    @constraint(model, [i=2:9], u[i] <= 8)
    for i in 2:9
        @constraint(model, sum(x[:, i]) == 1)
    end
    for i in 1:9, j in 2:9
        @constraint(model, u[i] - u[j] + 9 * x[i, j] <= 8)
    end
    optimize!(model)
    nz = findall(>(0.5), value.(x))
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(x))
    println("i=", [I[1] - 1 for I in nz])
    println("j=", [I[2] - 1 for I in nz])
end

# ╔═╡ cbd30bf0-f972-11f1-921e-4543c4a4d217
md"""
## 4.16  图顶点着色的整数规划

由 6 个代表队的成员集合构造相邻关系得上三角邻接矩阵 `w`，转置相加得完整矩阵并求各顶点度 `deg` 与最大度 `K`；用 `JuMP` + `HiGHS` 建立着色模型：`x[i,k]` 表示顶点 i 用颜色 k，目标最小化颜色总数 `y`，约束每点恰一色、相邻点不同色；求解后打印所用颜色数及顶点—颜色的对应关系（源程序 ex6_16.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-a4de-d1e5473784bb
let
    L = [
        Set(["张", "李", "王"]),
        Set(["李", "赵", "刘"]),
        Set(["张", "刘", "王"]),
        Set(["赵", "刘", "孙"]),
        Set(["张", "王", "孙"]),
        Set(["李", "刘", "王"]),
    ]
    w = zeros(Int, 6, 6)
    for i in 1:5, j in i+1:6
        if length(intersect(L[i], L[j])) >= 1
            w[i, j] = 1
        end
    end
    ii = findall(!iszero, w)
    ni = [I[1] for I in ii]
    nj = [I[2] for I in ii]
    w = w + w'
    deg = vec(sum(w, dims=2))
    K = Int(maximum(deg))
    n = size(w, 1)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:n, 1:K+1] <= 1, Int)
    @variable(model, y)
    @objective(model, Min, y)
    @constraint(model, [i=1:n], sum(x[i, :]) == 1)
    @constraint(model, [i=1:n], y >= sum(k * x[i, k] for k in 1:K+1))
    for k in 1:K+1
        for t in eachindex(ni)
            @constraint(model, x[ni[t], k] + x[nj[t], k] <= 1)
        end
    end
    optimize!(model)
    nz = findall(>(0.5), value.(x))
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(x))
    println("顶点和颜色的对应关系如下：")
    println("i=", [I[1] for I in nz])
    println("k=", [I[2] for I in nz])
end

# ╔═╡ cbd30bf0-f972-11f1-863d-8f69acd05ae2
md"""
## 4.17  网络最大流

在 8 顶点有向图上以 `capacity` 为边权，用 Edmonds–Karp 算法求源 1 到汇 8 的最大流值 `value` 与流分配 `flow_dict`；由流字典组装流量邻接矩阵并打印，再以圆形布局绘制容量，用红色高亮有流量的弧（源程序 ex6_17.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-89ae-c581b6a96d21
let
    E = [
        (1, 2, 6), (1, 3, 4), (1, 4, 5), (2, 3, 3), (2, 5, 9), (2, 6, 9),
        (3, 4, 5), (3, 5, 6), (3, 6, 7), (3, 7, 3), (4, 3, 2), (4, 7, 5),
        (5, 8, 12), (6, 5, 8), (6, 8, 10), (7, 6, 4), (7, 8, 15),
    ]
    g = SimpleDiGraph(8)
    C = zeros(8, 8)
    for (u, v, cap) in E
        add_edge!(g, u, v)
        C[u, v] = cap
    end
    value, F = max_flow(C, 1, 8)
    println("最大流的流量为：", value)
    flow_dict = Dict(i => Dict(v => Int(round(F[i, v])) for v in outneighbors(g, i)) for i in 1:8)
    println("最大流为：", flow_dict)
    adj_mat = Int.(round.(F))
    println("最大流的邻接矩阵为：\n", adj_mat)

    fig = Figure(size = (480, 420))
    ax = Axis(fig[1, 1])
    pos = circular_pos(8)
    elabels = [string(C[src(e), dst(e)]) for e in edges(g)]
    ecol = [F[src(e), dst(e)] > 0 ? :red : :black for e in edges(g)]
    ewid = [F[src(e), dst(e)] > 0 ? 3.0 : 1.0 for e in edges(g)]
    graphplot!(ax, g; pos = pos, nlabels = string.(1:8), nlabels_fontweight = :bold,
        node_color = :yellow, elabels = elabels, edge_color = ecol, edge_width = ewid,
        arrowshow = true)
    clean_ax!(ax)
    fig
end

# ╔═╡ cbd30bf0-f972-11f1-aa6d-8d564a8ff01a
md"""
## 4.18  网络最大流（图算法与规划模型）

用含转运节点的二层网络（源 s、汇 t）建立 14 个顶点的有向图，逐条设置容量，调用 Edmonds–Karp 算法求 s 到 t 的最大流值与流分配并打印，再按 `node` 顺序组装出流量的邻接矩阵 `A`（源程序 ex6_18_1.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-bb26-3d6831378860
let
    node = ["s", "A", "B", "C", "D", "E", "2b", "3b", "4b", "1", "2", "3", "4", "t"]
    n = length(node)
    idx = Dict(v => i for (i, v) in enumerate(node))
    E = [
        ("s", "A", 4), ("s", "B", 3), ("s", "C", 3), ("s", "D", 2), ("s", "E", 4),
        ("A", "2b", 1), ("A", "1", 1), ("A", "3b", 1), ("A", "4b", 1),
        ("B", "2b", 1), ("B", "1", 1), ("B", "3", 1), ("B", "4b", 1),
        ("C", "1", 1), ("C", "2", 1), ("C", "3", 1), ("C", "4b", 1),
        ("D", "1", 1), ("D", "2", 1), ("D", "3b", 1), ("D", "4b", 1),
        ("E", "2b", 1), ("E", "1", 1), ("E", "3", 1), ("E", "4", 1),
        ("2b", "2", 2), ("3b", "3", 1), ("4b", "4", 2),
        ("1", "t", 5), ("2", "t", 4), ("3", "t", 4), ("4", "t", 3),
    ]
    g = SimpleDiGraph(n)
    C = zeros(n, n)
    for (u, v, cap) in E
        add_edge!(g, idx[u], idx[v])
        C[idx[u], idx[v]] = cap
    end
    value, F = max_flow(C, idx["s"], idx["t"])
    println(value)
    flow_dict = Dict(node[i] => Dict(node[j] => Int(round(F[i, j])) for j in outneighbors(g, i)) for i in 1:n)
    println(flow_dict)
    A = zeros(Int, n, n)
    for i in 1:n, j in 1:n
        A[i, j] = Int(round(F[i, j]))
    end
    println(A)
end

# ╔═╡ cbd30bf0-f972-11f1-933c-9991b270c9a0
md"""
本单元改用 `JuMP` + `HiGHS` 整数规划建立同类的分配模型：决策变量 `x` 为 4×5 的 0–1 矩阵，列方向受容量向量 `a` 限制（各列之和 ≤ a），并对若干行施加组合上限，目标最大化分配总量；求解后打印最优值与解（源程序 ex6_18_2.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-aacf-67e35b6c4c3e
let
    a = [4, 3, 3, 2, 4]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:4, 1:5] <= 1, Int)
    @objective(model, Max, sum(x))
    @constraint(model, [j=1:5], sum(x[:, j]) <= a[j])
    @constraint(model, x[2, 1] + x[2, 2] + x[2, 5] <= 2)
    @constraint(model, x[3, 1] + x[3, 4] <= 1)
    @constraint(model, sum(x[4, 1:4]) <= 2)
    optimize!(model)
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(x))
end

# ╔═╡ cbd30bf0-f972-11f1-9904-39c9b36ef3a2
md"""
## 4.19  最大流的最小费用

在 6 顶点有向图上同时给出容量 `capacity` 与费用 `weight`，用最小费用最大流算法（逐次最短路）求 `vs` 到 `vt` 的最大流及该最大流的最小费用并打印；再把流值按节点顺序组装为邻接矩阵，输出流入汇点的总量与邻接矩阵（源程序 ex6_19.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-9b3f-ddc3cd03e0a8
let
    node = ["vs", "v2", "v3", "v4", "v5", "vt"]
    n = length(node)
    idx = Dict(v => i for (i, v) in enumerate(node))
    E = [
        ("vs", "v2", 5, 3), ("vs", "v3", 3, 6), ("v2", "v4", 2, 8),
        ("v3", "v2", 1, 2), ("v3", "v5", 4, 2), ("v4", "v3", 1, 1),
        ("v4", "v5", 3, 4), ("v4", "vt", 2, 10), ("v5", "vt", 5, 2),
    ]
    C = zeros(n, n)
    P = zeros(n, n)
    for (u, v, cap, cst) in E
        C[idx[u], idx[v]] = cap
        P[idx[u], idx[v]] = cst
    end
    total, F, cost = max_flow_min_cost(C, P, idx["vs"], idx["vt"])
    maxFlow = Dict(node[i] => Dict(node[j] => Int(round(F[i, j])) for j in 1:n if C[i, j] > 0) for i in 1:n)
    println("所求最大流为：", maxFlow)
    println("最小费用为：", Int(round(cost)))
    flow_mat = Float64.(round.(F))
    println("最大流的流量为：", sum(flow_mat[:, n]))
    println("最小费用最大流的邻接矩阵为：\n", flow_mat)
end

# ╔═╡ cbd30bf0-f972-11f1-bd6b-ef477f6f2f13
md"""
## 4.20  工程最早完工时间（CPM 线性规划）

以活动表 `L`（起点、终点、工期）建立各事件最早时间的线性规划：`x`（8 维非负变量）表示各节点时间，对每条活动约束终点时间 ≥ 起点时间加工期，目标最小化 `sum(x)`，用 `HiGHS` 求解后打印最优值与各节点时间（源程序 ex6_20.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-84d6-e3afd1f55cc2
let
    L = [
        (1, 2, 5), (1, 3, 10), (1, 4, 11), (2, 5, 4), (3, 4, 4), (3, 5, 0),
        (4, 6, 15), (5, 6, 21), (5, 7, 25), (5, 8, 35), (6, 7, 0), (6, 8, 20),
        (7, 8, 15),
    ]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:8] >= 0)
    @objective(model, Min, sum(x))
    for (u, v, dur) in L
        @constraint(model, x[v] >= x[u] + dur)
    end
    optimize!(model)
    println("最优值为", objective_value(model))
    println("最优解为：", value.(x))
end

# ╔═╡ cbd30bf0-f972-11f1-ba8f-97195f1e6743
md"""
## 4.21  活动最早与最晚开工时刻

沿用 ex6_20 的最早时间模型求出 `xx`，再从汇点反向递推各节点的最晚时间 `z`；据此对每条活动计算最早开工 `es` 与最晚开工 `ls`，打印最早与最晚开工时刻表（源程序 ex6_21.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-9a44-d3bd06a1bcc3
let
    n = 8
    L = [
        (1, 2, 5), (1, 3, 10), (1, 4, 11), (2, 5, 4), (3, 4, 4), (3, 5, 0),
        (4, 6, 15), (5, 6, 21), (5, 7, 25), (5, 8, 35), (6, 7, 0), (6, 8, 20),
        (7, 8, 15),
    ]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:n] >= 0)
    @objective(model, Min, sum(x))
    for (u, v, dur) in L
        @constraint(model, x[v] >= x[u] + dur)
    end
    optimize!(model)
    println("最优值为", objective_value(model))
    println("最优解为：", value.(x))
    xx = value.(x)
    z = zeros(n)
    z[n] = xx[n]
    for k in (n-1):-1:1
        z[k] = minimum(z[a[2]] - a[3] for a in L if a[1] == k)
    end
    println("z:", z)
    es = [[a[1], a[2], xx[a[1]]] for a in L]
    ls = [[a[1], a[2], z[a[2]] - a[3]] for a in L]
    println("作业最早开工时间如下：")
    println(es)
    println("作业最晚开工时间如下：")
    println(ls)
end

# ╔═╡ cbd30bf0-f972-11f1-b4fd-b560df1f9213
md"""
## 4.22  关键路径的 0–1 规划

以活动表 `L` 建立 8×8 的 0–1 路径矩阵 `x`，目标最大化沿路径的活动工期之和；约束起点只发一条弧、终点只入一条弧、中间点进出平衡，用 `HiGHS` 求解后打印最优值、解矩阵及关键路径端点（源程序 ex6_22.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-ae75-ff95d7befa8b
let
    L = [
        (1, 2, 5), (1, 3, 10), (1, 4, 11), (2, 5, 4), (3, 4, 4), (3, 5, 0),
        (4, 6, 15), (5, 6, 21), (5, 7, 25), (5, 8, 35), (6, 7, 0), (6, 8, 20),
        (7, 8, 15),
    ]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:8, 1:8] <= 1, Int)
    @objective(model, Max, sum(x[a[1], a[2]] * a[3] for a in L))
    out1 = [a[2] for a in L if a[1] == 1]
    @constraint(model, sum(x[1, j] for j in out1) == 1)
    in8 = [a[1] for a in L if a[2] == 8]
    @constraint(model, sum(x[i, 8] for i in in8) == 1)
    for k in 2:7
        outk = [a[2] for a in L if a[1] == k]
        ink = [a[1] for a in L if a[2] == k]
        @constraint(model, sum(x[k, j] for j in outk) == sum(x[i, k] for i in ink))
    end
    optimize!(model)
    nz = findall(>(0.5), value.(x))
    println("最优值为", objective_value(model))
    println("最优解为：\n", value.(x))
    println("关键路径的端点为:")
    println([I[1] for I in nz])
    println([I[2] for I in nz])
end

# ╔═╡ cbd30bf0-f972-11f1-8046-4118cba4776c
md"""
## 4.23  工期压缩的最小费用模型

活动表 `L` 含起点、终点、正常工期、最短工期与赶工单位费用；建立节点时间 `x` 与压缩量 `y` 的混合整数规划，目标最小化总赶工费用，约束总工期 ≤49 天、每活动终点-起点+压缩量≥正常工期、压缩量 ≤（正常-最短）工期；用 `HiGHS` 求解后打印最优值、`x`、`y` 及需压缩作业的两端（源程序 ex6_23.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-8425-6f9771beae07
let
    L = [
        (1, 2, 5, 5, 0), (1, 3, 10, 8, 700), (1, 4, 11, 8, 400), (2, 5, 4, 3, 450),
        (3, 4, 4, 4, 0), (3, 5, 0, 0, 0), (4, 6, 15, 15, 0), (5, 6, 21, 16, 600),
        (5, 7, 25, 22, 300), (5, 8, 35, 30, 500), (6, 7, 0, 0, 0), (6, 8, 20, 16, 500),
        (7, 8, 15, 12, 400),
    ]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:8] >= 0)
    @variable(model, y[1:8, 1:8] >= 0, Int)
    @objective(model, Min, sum(y[a[1], a[2]] * a[5] for a in L))
    @constraint(model, x[8] - x[1] <= 49)
    for a in L
        @constraint(model, x[a[2]] - x[a[1]] + y[a[1], a[2]] >= a[3])
        @constraint(model, y[a[1], a[2]] <= a[3] - a[4])
    end
    optimize!(model)
    nz = findall(>(0.5), value.(y))
    println("最优值为", objective_value(model))
    println("x 的取值为：\n", value.(x))
    println("y 的取值为：\n", value.(y))
    println("压缩工期的作业为:")
    println([I[1] for I in nz])
    println([I[2] for I in nz])
end

# ╔═╡ cbd30bf0-f972-11f1-8c8e-1505341ef3c6
md"""
## 4.24  工期压缩与时间参数计算

在赶工模型（同 ex6_23）目标中加入 `sum(x)` 一并最小化，求得压缩量 `yy`、节点时间 `xx` 后由汇点反推最晚时间 `z`，计算各活动的最早开工 `es` 与含压缩量的最晚开工 `ls` 并打印（源程序 ex6_24.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-9ac9-27720902cb3e
let
    L = [
        (1, 2, 5, 5, 0), (1, 3, 10, 8, 700), (1, 4, 11, 8, 400), (2, 5, 4, 3, 450),
        (3, 4, 4, 4, 0), (3, 5, 0, 0, 0), (4, 6, 15, 15, 0), (5, 6, 21, 16, 600),
        (5, 7, 25, 22, 300), (5, 8, 35, 30, 500), (6, 7, 0, 0, 0), (6, 8, 20, 16, 500),
        (7, 8, 15, 12, 400),
    ]
    n = 8
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:n] >= 0)
    @variable(model, y[1:n, 1:n] >= 0, Int)
    @objective(model, Min, sum(y[a[1], a[2]] * a[5] for a in L) + sum(x))
    @constraint(model, x[n] - x[1] <= 49)
    for a in L
        @constraint(model, x[a[2]] - x[a[1]] + y[a[1], a[2]] >= a[3])
        @constraint(model, y[a[1], a[2]] <= a[3] - a[4])
    end
    optimize!(model)
    println("最优值为", objective_value(model))
    println("x 的取值为：\n", value.(x))
    println("y 的取值为：\n", value.(y))
    xx = value.(x)
    yy = value.(y)
    z = zeros(n)
    z[n] = xx[n]
    for k in (n-1):-1:1
        z[k] = minimum(z[a[2]] - a[3] + yy[a[1], a[2]] for a in L if a[1] == k)
    end
    es = [[a[1], a[2], xx[a[1]]] for a in L]
    ls = [[a[1], a[2], z[a[2]] - a[3] + yy[a[1], a[2]]] for a in L]
    println(es)
    println(ls)
end

# ╔═╡ cbd30bf0-f972-11f1-b9fe-6d85e19134cc
md"""
## 4.25  PERT 计划评审技术

对含乐观/最可能/悲观三值的 PERT 网络，用 `et=(a+4m+b)/6`、`dt=(b-a)^2/36` 求各活动期望工期与方差；再用 0–1 规划（同关键路径模型）求期望工期最长的路径得期望完工时间 `f`，对关键活动的方差求和取平方根得标准差 `s`，用正态分布计算按期完工概率 `p` 及 95% 置信所需天数 `N`（源程序 ex6_25.py）。
"""

# ╔═╡ cbd30bf0-f972-11f1-b490-03568514c803
let
    L = Float64.([
        1 2 3 5 7
        1 3 8 9 16
        1 4 8 11 14
        2 5 3 4 5
        3 4 2 4 6
        3 5 0 0 0
        4 6 8 16 18
        5 6 18 20 28
        5 7 18 25 32
        5 8 26 33 52
        6 7 0 0 0
        6 8 11 21 25
        7 8 12 15 18
    ])
    et = (L[:, 3] + 4 .* L[:, 4] + L[:, 5]) ./ 6
    dt = (L[:, 5] .- L[:, 3]) .^ 2 ./ 36
    n = 8
    m = size(L, 1)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:n, 1:n] <= 1, Int)
    @objective(model, Max, sum(x[Int(L[i, 1]), Int(L[i, 2])] * et[i] for i in 1:m))
    out = findall(==(1), L[:, 1])
    @constraint(model, sum(x[1, j] for j in Int.(L[out, 2])) == 1)
    for k in 2:(n-1)
        out = findall(==(k), L[:, 1])
        ind = findall(==(k), L[:, 2])
        @constraint(model, sum(x[i, k] for i in Int.(L[ind, 1])) == sum(x[k, j] for j in Int.(L[out, 2])))
    end
    ind = findall(==(n), L[:, 2])
    @constraint(model, sum(x[i, n] for i in Int.(L[ind, 1])) == 1)
    optimize!(model)
    println("最优值为：", objective_value(model))
    println("最优解为:\n", value.(x))
    f = objective_value(model)
    xx = value.(x)
    s2 = sum(xx[Int(L[i, 1]), Int(L[i, 2])] * dt[i] for i in 1:m)
    s = sqrt(s2)
    p = cdf(Normal(f, s), 52)
    N = quantile(Normal(), 0.95) * s + f
    println("标准差 s:", s)
    println("概率 p:", p)
    println("需要天数 N：", N)
end

# ╔═╡ Cell order:
# ╟─cbd30bf0-f972-11f1-ac3a-abcd0cbf8a96
# ╠═cbd30bf0-f972-11f1-ae24-fff94c784667
# ╟─cbd30bf0-f972-11f1-bd53-2397a396ea11
# ╠═cbd30bf0-f972-11f1-b3ac-4bc0de8fda96
# ╟─cbd30bf0-f972-11f1-9bc3-63e589dafd30
# ╠═cbd30bf0-f972-11f1-8533-63b69f9120e7
# ╟─cbd30bf0-f972-11f1-b78d-6f3d72d2d73e
# ╠═cbd30bf0-f972-11f1-824b-cbb34884fc58
# ╟─cbd30bf0-f972-11f1-9df7-b16541ca8681
# ╠═cbd30bf0-f972-11f1-8ceb-cd7d7a8d2b21
# ╟─cbd30bf0-f972-11f1-af2d-efe1bf1a0ec4
# ╠═cbd30bf0-f972-11f1-b430-078c716c1124
# ╟─cbd30bf0-f972-11f1-af00-93258eb99985
# ╠═cbd30bf0-f972-11f1-a6ff-3dec578ca045
# ╟─cbd30bf0-f972-11f1-bfec-d5f52a9b5f8b
# ╠═cbd30bf0-f972-11f1-9645-99f513f777b0
# ╟─cbd30bf0-f972-11f1-82d7-87f02766a0af
# ╠═cbd30bf0-f972-11f1-955d-67e47bfe3223
# ╟─cbd30bf0-f972-11f1-b3b0-19c759e6e015
# ╠═cbd30bf0-f972-11f1-b4b6-9b940249c7dd
# ╟─cbd30bf0-f972-11f1-bffa-2d41ef1ddcc3
# ╠═cbd30bf0-f972-11f1-8eff-c50bdcc1496d
# ╟─cbd30bf0-f972-11f1-8199-f7718940e0f0
# ╠═cbd30bf0-f972-11f1-b1e9-e5e631f1f188
# ╟─cbd30bf0-f972-11f1-a71c-21852c3f5b92
# ╠═cbd30bf0-f972-11f1-9d1b-eb82c197f69d
# ╟─cbd30bf0-f972-11f1-8496-f19d209024cd
# ╠═cbd30bf0-f972-11f1-be6f-1f28e3fd9fbe
# ╟─cbd30bf0-f972-11f1-921e-4543c4a4d217
# ╠═cbd30bf0-f972-11f1-a4de-d1e5473784bb
# ╟─cbd30bf0-f972-11f1-863d-8f69acd05ae2
# ╠═cbd30bf0-f972-11f1-89ae-c581b6a96d21
# ╟─cbd30bf0-f972-11f1-aa6d-8d564a8ff01a
# ╠═cbd30bf0-f972-11f1-bb26-3d6831378860
# ╟─cbd30bf0-f972-11f1-933c-9991b270c9a0
# ╠═cbd30bf0-f972-11f1-aacf-67e35b6c4c3e
# ╟─cbd30bf0-f972-11f1-9904-39c9b36ef3a2
# ╠═cbd30bf0-f972-11f1-9b3f-ddc3cd03e0a8
# ╟─cbd30bf0-f972-11f1-bd6b-ef477f6f2f13
# ╠═cbd30bf0-f972-11f1-84d6-e3afd1f55cc2
# ╟─cbd30bf0-f972-11f1-ba8f-97195f1e6743
# ╠═cbd30bf0-f972-11f1-9a44-d3bd06a1bcc3
# ╟─cbd30bf0-f972-11f1-b4fd-b560df1f9213
# ╠═cbd30bf0-f972-11f1-ae75-ff95d7befa8b
# ╟─cbd30bf0-f972-11f1-8046-4118cba4776c
# ╠═cbd30bf0-f972-11f1-8425-6f9771beae07
# ╟─cbd30bf0-f972-11f1-8c8e-1505341ef3c6
# ╠═cbd30bf0-f972-11f1-9ac9-27720902cb3e
# ╟─cbd30bf0-f972-11f1-b9fe-6d85e19134cc
# ╠═cbd30bf0-f972-11f1-b490-03568514c803

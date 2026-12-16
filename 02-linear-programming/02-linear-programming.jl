### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd1ac62-f972-11f1-8946-cf470fde0807
md"""
## 依赖导入

本 notebook 聚焦线性规划建模与求解：`JuMP` + `HiGHS` 建立并求解（整数）线性规划问题，`LinearAlgebra` 提供向量/矩阵运算，`DelimitedFiles`/`XLSX`/`DataFrames` 读写数据与结果，`CairoMakie` 绘制收益-风险等曲线。
"""

# ╔═╡ cbd1ac62-f972-11f1-a6e4-316853a96d7c
begin
    using JuMP, HiGHS
    using LinearAlgebra, Statistics, DelimitedFiles
    using CairoMakie
    using DataFrames, XLSX

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end
end

# ╔═╡ cbd1ac62-f972-11f1-bd9d-5f89d41961c3
md"""
## 全局绘图配置

设置全局字号 15、中文字体 SimHei，保证 2.12 节收益随风险变化的曲线等图的中文标签正常显示。
"""

# ╔═╡ cbd1ac62-f972-11f1-be31-6b2c239ceb1e
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize = 15, fonts = (; regular = cjk, bold = cjk))
    nothing
end

# ╔═╡ cbd1ac62-f972-11f1-97e9-6bd973fa9381
md"""
## 2.2 三变量线性规划（利润最大化）

目标系数 `c=[70,50,60]`、约束矩阵 `a`、右端项 `b=[150,160,200]`。用 `JuMP` 定义 3 个非负决策变量，目标 `Max c' x`，约束 `a*x <= b`，用 `HiGHS` 求解并打印最优解与最优值。
"""

# ╔═╡ cbd1ac62-f972-11f1-9b9e-4de8cb9972de
let
    c = [70.0, 50.0, 60.0]
    a = [2.0 4 3; 3 1 5; 7 3 5]
    b = [150.0, 160.0, 200.0]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:3] >= 0)
    @objective(model, Max, c' * x)
    @constraint(model, a * x .<= b)
    optimize!(model)
    println("最优解为：", value.(x))
    println("最优值为：", objective_value(model))
end

# ╔═╡ cbd1ac62-f972-11f1-9246-618c63294829
md"""
## 2.3 多期投资线性规划

`x` 为 $5\times 4$ 非负决策矩阵，表示各期资金在不同项目间的分配；目标最大化末期复合收益 $1.15x_{3,0}+1.40x_{1,2}+1.25x_{2,1}+1.06x_{4,3}$，各期资金守恒（含 1.06、1.15 等增长率）构成等式约束，另有两个项目的额度上限约束。用 `HiGHS` 求解并打印最优值与最优解。
"""

# ╔═╡ cbd1ac62-f972-11f1-9748-358a79239077
let
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:5, 1:4] >= 0)
    @objective(model, Max,
        1.15 * x[4, 1] + 1.40 * x[2, 3] + 1.25 * x[3, 2] + 1.06 * x[5, 4])
    @constraint(model, x[1, 1] + x[1, 4] == 100000)
    @constraint(model, x[2, 1] + x[2, 3] + x[2, 4] == 1.06 * x[1, 4])
    @constraint(model, x[3, 1] + x[3, 2] + x[3, 4] == 1.15 * x[1, 1] + 1.06 * x[2, 4])
    @constraint(model, x[4, 1] + x[4, 4] == 1.15 * x[2, 1] + 1.06 * x[3, 4])
    @constraint(model, x[5, 4] == 1.15 * x[3, 1] + 1.06 * x[4, 4])
    @constraint(model, x[3, 2] <= 40000)
    @constraint(model, x[2, 3] <= 30000)
    optimize!(model)
    println("最优值为：", objective_value(model))
    println("最优解为：", value.(x))
end

# ╔═╡ cbd1ac62-f972-11f1-9b40-db77da97c68a
md"""
## 2.4 排班/采购整数规划（4×4 决策矩阵）

`x` 为 $4\times 4$ 非负决策矩阵。目标最小化各列成本加权和 $2800\sum x_{:,0}+4500\sum x_{:,1}+6000\sum x_{:,2}+7300\,x_{0,3}$；约束给出若干累计需求下限。切片求和 `sum(...)` 与全部约束按 1 基索引改写。用 `HiGHS` 求解并打印最优值与解矩阵。原 Python 第 4 条约束写作 `+ [3, 0]`，按题意应为 `x[3, 0]`，此处按 `x[4, 1]` 还原。
"""

# ╔═╡ cbd1ac62-f972-11f1-ab1c-1fbe7f0f98d5
let
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:4, 1:4] >= 0)
    @objective(model, Min,
        2800 * sum(x[:, 1]) + 4500 * sum(x[1:3, 2]) +
        6000 * sum(x[1:2, 3]) + 7300 * x[1, 4])
    @constraint(model, sum(x[1, :]) >= 15)
    @constraint(model, sum(x[1, 2:4]) + sum(x[3, 1:3]) >= 10)
    @constraint(model, sum(x[1, 3:4]) + sum(x[2, 2:3]) + sum(x[3, 1:2]) >= 20)
    @constraint(model, x[1, 4] + x[2, 3] + x[3, 2] + x[4, 1] >= 12)
    optimize!(model)
    println("最优值为：", objective_value(model))
    println("最优解为：\n", value.(x))
end

# ╔═╡ cbd1ac62-f972-11f1-9f11-4f0e3fb53653
md"""
## 2.5 运输问题的整数规划（从文本读入）

从 `data/4_5_1.txt` 分三段读入：单位成本矩阵 `c`（前 6 行、前 8 列）、供应上限向量 `e`（前 6 行末列）、需求向量 `d`（第 7 行前 8 列）。`x` 为 $6\times 8$ 非负变量，目标最小化 `sum(c .* x)`；约束为各列销量等于需求 `d`、各行发货不超过上限 `e`。用 `HiGHS` 求解，打印最优值与解矩阵，并把解写入 `data/4_5_2.xlsx`。
"""

# ╔═╡ cbd1ac62-f972-11f1-8bf5-cbbdccee10c2
let
    raw = readdlm(datapath("4_5_1.txt"))
    c = Float64.(raw[1:6, 1:8])
    e = Float64.(raw[1:6, 9])
    d = Float64.(raw[7, 1:8])
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:6, 1:8] >= 0)
    @objective(model, Min, sum(c .* x))
    @constraint(model, [j=1:8], sum(x[:, j]) == d[j])
    @constraint(model, [i=1:6], sum(x[i, :]) <= e[i])
    optimize!(model)
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(x))
    xd = DataFrame(value.(x), :auto)
    XLSX.writetable(datapath("4_5_2.xlsx"), collect(eachcol(xd)), string.(names(xd)); overwrite=true)
end

# ╔═╡ cbd1ac62-f972-11f1-8ea0-a555522e048c
md"""
## 2.5 运输问题的整数规划（从 Excel 读入）

同一运输问题的第二种数据读取方式：从 `data/4_5_3.xlsx` 读入整张表，手工切分为成本矩阵 `c`、需求向量 `d`（末行）、供应向量 `e`（末列）。目标与约束同上，用 `HiGHS` 求解后把解矩阵写入 `data/4_5_4.xlsx`。
"""

# ╔═╡ cbd1ac62-f972-11f1-87db-f566da3694ff
let
    mat = XLSX.readxlsx(datapath("4_5_3.xlsx"))[1][:]
    c = Float64.(mat[1:6, 1:8])
    d = Float64.(mat[7, 1:8])
    e = Float64.(mat[1:6, 9])
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:6, 1:8] >= 0)
    @objective(model, Min, sum(c .* x))
    @constraint(model, [j=1:8], sum(x[:, j]) == d[j])
    @constraint(model, [i=1:6], sum(x[i, :]) <= e[i])
    optimize!(model)
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(x))
    xd = DataFrame(value.(x), :auto)
    XLSX.writetable(datapath("4_5_4.xlsx"), collect(eachcol(xd)), string.(names(xd)); overwrite=true)
end

# ╔═╡ cbd1ac62-f972-11f1-8921-d55a1bd5af5e
md"""
## 2.9 分段值班人数优化（显式约束）

`x` 为 6 个非负整数变量，表示各时段安排的值班人数，目标最小化总人数 `sum(x)`。约束逐条列出相邻两个时段之和不低于该时段需求（35/40/50/45/55/30）。用 `HiGHS` 求解并打印最优值与最优解。
"""

# ╔═╡ cbd1ac62-f972-11f1-b0be-25125a2847af
let
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:6] >= 0, Int)
    @objective(model, Min, sum(x))
    @constraint(model, x[1] + x[6] >= 35)
    @constraint(model, x[1] + x[2] >= 40)
    @constraint(model, x[2] + x[3] >= 50)
    @constraint(model, x[3] + x[4] >= 45)
    @constraint(model, x[4] + x[5] >= 55)
    @constraint(model, x[5] + x[6] >= 30)
    optimize!(model)
    println("最优值为：", objective_value(model))
    println("最优解为：", value.(x))
end

# ╔═╡ cbd1ac62-f972-11f1-b91e-d5f5e75b3a11
md"""
## 2.9 循环生成约束的等价写法

与上一单元同一问题的简洁重写：把需求放入数组 `a`，用 `for i in 1:6` 配合 `x[mod1(i-1, 6)] + x[i] >= a[i]` 循环生成 6 条相邻时段覆盖约束（环形索引 `mod1(i-1, 6)` 实现首尾相接），目标与求解方式不变。
"""

# ╔═╡ cbd1ac62-f972-11f1-8b28-0b5f3c8a70cc
let
    a = [35, 40, 50, 45, 55, 30]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:6] >= 0, Int)
    @objective(model, Min, sum(x))
    for i in 1:6
        @constraint(model, x[mod1(i - 1, 6)] + x[i] >= a[i])
    end
    optimize!(model)
    println("最优值为：", objective_value(model))
    println("最优解为：", value.(x))
end

# ╔═╡ cbd1ac62-f972-11f1-abfd-bb5210e762b1
md"""
## 2.10 0-1 指派问题

读取成本矩阵 `data/4_10.txt`；`x` 为 $4\times 5$ 的 0-1 整数变量，目标最小化 `sum(c .* x)`。约束：变量在 $[0,1]$、每列恰被指派一次（列和 `==1`）、每行至多指派 2 次（行和 `<=2`）。用 `HiGHS` 求解并打印最优解矩阵与最优值。
"""

# ╔═╡ cbd1ac62-f972-11f1-876e-5b64e5b315ed
let
    c = Float64.(readdlm(datapath("4_10.txt")))
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:4, 1:5] <= 1, Int)
    @objective(model, Min, sum(c .* x))
    @constraint(model, [j=1:5], sum(x[:, j]) == 1)
    @constraint(model, [i=1:4], sum(x[i, :]) <= 2)
    optimize!(model)
    println("最优解为：\n", value.(x))
    println("最优值为：", objective_value(model))
end

# ╔═╡ cbd1ac62-f972-11f1-a47f-25b3aba85fe1
md"""
## 2.11 覆盖/选址型整数规划

读取 `data/4_11.txt`，先用两点欧氏距离 `norm` 构造 $10\times 10$ 距离矩阵 `d`。`x`（被选中的点）与 `y`（点对覆盖）均为 0-1 整数变量，目标最小化 `sum(x)`。约束含：至少覆盖一个点对 `sum(y)>=1`、每个点服务不超过 5 个邻居（行和 `<=5`）、以及 linking 约束 `x[i]==y[i,i]`、`d[i,j]*y[i,j]<=10*x[i]`（半径 10 内才可覆盖）、`x[i]>=y[i,j]`。用 `HiGHS` 求解并打印最优值、`x` 与 `y`。
"""

# ╔═╡ cbd1ac62-f972-11f1-8096-bd620b3f4bea
let
    a = Float64.(readdlm(datapath("4_11.txt")))
    d = zeros(10, 10)
    for i in 1:10, j in 1:10
        d[i, j] = norm(a[:, i] - a[:, j])
    end
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:10] <= 1, Int)
    @variable(model, 0 <= y[1:10, 1:10] <= 1, Int)
    @objective(model, Min, sum(x))
    @constraint(model, sum(y) >= 1)
    @constraint(model, [i=1:10], sum(y[i, :]) <= 5)
    for i in 1:10
        @constraint(model, x[i] == y[i, i])
        for j in 1:10
            @constraint(model, d[i, j] * y[i, j] <= 10 * x[i])
            @constraint(model, x[i] >= y[i, j])
        end
    end
    optimize!(model)
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(x))
    println("----------\n", value.(y))
end

# ╔═╡ cbd1ac62-f972-11f1-9031-ade977fea454
md"""
## 2.12 投资组合收益随风险上限的变化

资产风险系数 `b`、收益系数 `c`、到期价值系数 `aeq`。`x` 为 5 个非负投资额，目标最大化收益 `c' x`；约束为投资总额折算后等于 $M=10000$（`aeq' x == M`），且各风险资产的风险额 `b .* x[2:5]` 不超过风险上限 `a*M`。用 `while` 让风险上限 `a` 从 0 以 0.001 步长增至 0.05，逐次用 `HiGHS` 求解并记录 `(aa, Q)`，最后绘制收益 $Q$ 随 $a$ 变化的散点图。
"""

# ╔═╡ cbd1ac62-f972-11f1-8f72-b5729e510376
let
    b = [0.025, 0.015, 0.055, 0.026]
    c = [0.05, 0.27, 0.19, 0.185, 0.185]
    aeq = [1.0, 1.01, 1.02, 1.045, 1.065]
    M = 10000
    aa = Float64[]
    Q = Float64[]
    X = Vector{Vector{Float64}}()
    a = 0.0
    while a < 0.05
        model = Model(HiGHS.Optimizer)
        set_silent(model)
        @variable(model, x[1:5] >= 0)
        @objective(model, Max, c' * x)
        @constraint(model, aeq' * x == M)
        @constraint(model, [j=1:4], b[j] * x[j+1] <= a * M)
        optimize!(model)
        push!(aa, a)
        push!(Q, objective_value(model))
        push!(X, value.(x))
        a += 0.001
    end
    fig = Figure()
    ax = Axis(fig[1, 1]; xlabel="a", ylabel="Q")
    scatter!(ax, aa, Q; color=:red, marker=:star5)
    fig
end

# ╔═╡ cbd1ac62-f972-11f1-9cf1-d3d209cbf0dd
md"""
## 2.12 风险-收益双目标线性规划前沿

多目标组合模型的第二种写法。6 个非负变量中前 5 个为各资产投资额、`x[6]` 为风险变量；`LP(w)` 对每个权重 `w[i]` 求解 `Min w[i]*x[6] - (1-w[i])*净收益`，约束为投资总额=10000 与 `q .* x[2:5] <= x[6]`，收集风险 `V=max(q .* xx[1:5])`、收益 `Q`，绘制风险-收益折线。分别用等距权重 `w1` 与重点权重 `w2` 调用两次并打印结果。
"""

# ╔═╡ cbd1ac62-f972-11f1-bd82-a18c5193d89b
let
    r = [0.05, 0.28, 0.21, 0.23, 0.25]
    p = [0.0, 0.01, 0.02, 0.045, 0.065]
    q = [0.0, 0.025, 0.015, 0.055, 0.026]

    function LP(w)
        V = Float64[]
        Q = Float64[]
        X = Vector{Vector{Float64}}()
        for wi in w
            model = Model(HiGHS.Optimizer)
            set_silent(model)
            @variable(model, x[1:6] >= 0)
            @objective(model, Min, wi * x[6] - (1 - wi) * sum((r .- p) .* x[1:5]))
            @constraint(model, sum((1 .+ p) .* x[1:5]) == 10000)
            @constraint(model, [j=1:4], q[j+1] * x[j+1] <= x[6])
            optimize!(model)
            xx = value.(x)
            push!(V, maximum(q .* xx[1:5]))
            push!(Q, sum((r .- p) .* xx[1:5]))
            push!(X, xx)
        end
        println("w=", w)
        println("V=", round.(V; digits=2))
        println("Q=", round.(Q; digits=2))
        return X, V, Q
    end

    w1 = collect(0.0:0.1:1.0)
    X1, V1, Q1 = LP(w1)
    println("--------------")
    w2 = [0.766, 0.767, 0.810, 0.811, 0.824, 0.825, 0.962, 0.963, 1.0]
    X2, V2, Q2 = LP(w2)
    println(X2[end-2])
    fig = Figure()
    ax1 = Axis(fig[1, 1]; xlabel="风险（元）", ylabel="收益（元）")
    lines!(ax1, V1, Q1)
    scatter!(ax1, V1, Q1; marker=:star5)
    ax2 = Axis(fig[1, 2]; xlabel="风险（元）", ylabel="收益（元）")
    lines!(ax2, V2, Q2)
    scatter!(ax2, V2, Q2; marker=:star5)
    fig
end

# ╔═╡ cbd1ac62-f972-11f1-beaf-f93160c4499a
md"""
## 2.13 旅行商问题（TSP）整数规划

读取关联矩阵 `data/4_13_1.xlsx`，将空值置 0。按列构造加权邻接矩阵 `w`（$w_{ij}=\sum_k a_{ki}a_{kj}$，对角及虚拟点置 0），并存为 `data/4_13_2.xlsx`。以 `x`（0-1 边选择矩阵）与 `u`（MTZ 子序变量）建立 TSP：目标最小化 `sum(w .* x)`，约束为每行每列度均为 1（构成哈密顿回路）以及 MTZ 消子回路约束 `u[i]-u[j]+(n+1)*x[i,j]<=n`。用 `HiGHS` 求解后打印最优值、解矩阵及所有 `x_ij=1` 的位置。
"""

# ╔═╡ cbd1ac62-f972-11f1-a055-37a1bc3bff7b
let
    mat = XLSX.readxlsx(datapath("4_13_1.xlsx"))[1][:]
    a = Float64.(coalesce.(mat, 0))
    m, n = size(a)
    w = fill(1.0e7, n + 1, n + 1)
    for i in 1:n, j in 1:n
        if i != j
            w[i, j] = sum(a[:, i] .* a[:, j])
        end
    end
    for i in 1:n
        w[i, n+1] = 0
        w[n+1, i] = 0
    end
    wd = DataFrame(w, :auto)
    XLSX.writetable(datapath("4_13_2.xlsx"), collect(eachcol(wd)), string.(names(wd)); overwrite=true)

    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:n+1, 1:n+1] <= 1, Int)
    @variable(model, u[1:n+1], Int)
    @objective(model, Min, sum(w .* x))
    @constraint(model, [j=1:n+1], sum(x[:, j]) == 1)
    @constraint(model, [i=1:n+1], sum(x[i, :]) == 1)
    @constraint(model, u[1] == 0)
    for i in 2:n+1
        @constraint(model, u[i] >= 1)
        @constraint(model, u[i] <= n)
    end
    for i in 1:n+1, j in 2:n+1
        @constraint(model, u[i] - u[j] + (n + 1) * x[i, j] <= n)
    end
    optimize!(model)
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(x))
    xv = value.(x)
    idx = sort(findall(>(0.5), xv); by = I -> (I[1], I[2]))
    println("xij=1 对应的行列位置如下：")
    println([I[1] for I in idx])
    println([I[2] for I in idx])
end

# ╔═╡ Cell order:
# ╟─cbd1ac62-f972-11f1-8946-cf470fde0807
# ╠═cbd1ac62-f972-11f1-a6e4-316853a96d7c
# ╟─cbd1ac62-f972-11f1-bd9d-5f89d41961c3
# ╠═cbd1ac62-f972-11f1-be31-6b2c239ceb1e
# ╟─cbd1ac62-f972-11f1-97e9-6bd973fa9381
# ╠═cbd1ac62-f972-11f1-9b9e-4de8cb9972de
# ╟─cbd1ac62-f972-11f1-9246-618c63294829
# ╠═cbd1ac62-f972-11f1-9748-358a79239077
# ╟─cbd1ac62-f972-11f1-9b40-db77da97c68a
# ╠═cbd1ac62-f972-11f1-ab1c-1fbe7f0f98d5
# ╟─cbd1ac62-f972-11f1-9f11-4f0e3fb53653
# ╠═cbd1ac62-f972-11f1-8bf5-cbbdccee10c2
# ╟─cbd1ac62-f972-11f1-8ea0-a555522e048c
# ╠═cbd1ac62-f972-11f1-87db-f566da3694ff
# ╟─cbd1ac62-f972-11f1-8921-d55a1bd5af5e
# ╠═cbd1ac62-f972-11f1-b0be-25125a2847af
# ╟─cbd1ac62-f972-11f1-b91e-d5f5e75b3a11
# ╠═cbd1ac62-f972-11f1-8b28-0b5f3c8a70cc
# ╟─cbd1ac62-f972-11f1-abfd-bb5210e762b1
# ╠═cbd1ac62-f972-11f1-876e-5b64e5b315ed
# ╟─cbd1ac62-f972-11f1-a47f-25b3aba85fe1
# ╠═cbd1ac62-f972-11f1-8096-bd620b3f4bea
# ╟─cbd1ac62-f972-11f1-9031-ade977fea454
# ╠═cbd1ac62-f972-11f1-8f72-b5729e510376
# ╟─cbd1ac62-f972-11f1-9cf1-d3d209cbf0dd
# ╠═cbd1ac62-f972-11f1-bd82-a18c5193d89b
# ╟─cbd1ac62-f972-11f1-beaf-f93160c4499a
# ╠═cbd1ac62-f972-11f1-a055-37a1bc3bff7b

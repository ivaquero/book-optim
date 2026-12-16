### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd248a0-f972-11f1-bec4-bbf67baaa505
md"""
## 依赖导入

本例集合演示非线性规划（二次/凹二次规划、均值-方差模型、L1 最小化、双目标规划与选址-运输问题）的求解途径：用 `JuMP` 建模，凸二次规划/一般非线性规划调用 `Ipopt` 求解器，线性（整数）规划调用 `HiGHS` 求解器。统一导入 `JuMP`、`Ipopt`、`HiGHS`、`LinearAlgebra`、`Statistics`、`Random`、`DelimitedFiles`、`DataFrames` 与 `XLSX`。
"""

# ╔═╡ cbd248a0-f972-11f1-bd21-830a37748972
begin
    using JuMP, Ipopt, HiGHS
    using LinearAlgebra, Statistics, Random, DelimitedFiles
    using DataFrames, XLSX

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end
end

# ╔═╡ cbd248a0-f972-11f1-83d5-17a740ac56a5
md"""
## 3.1  带约束二次规划（JuMP + Ipopt）

用 `JuMP` + `Ipopt` 求解 $\min \sum_j x_j^2 - 4x_1 + 4 = \min\,(x_1-2)^2 + x_2^2$，约束 $-x_1 + x_2 \le 2$、$x_1^2 - x_2 + 1 \le 0$，且 $x \ge 0$。输出最优值与四舍五入的最优解（源程序 ex5_1.py）。
"""

# ╔═╡ cbd248a0-f972-11f1-bf6c-934888e28e48
let
    model = Model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, x[1:2] >= 0)
    @objective(model, Min, sum(x .^ 2) - 4 * x[1] + 4)
    @constraint(model, -x[1] + x[2] - 2 <= 0)
    @constraint(model, x[1]^2 - x[2] + 1 <= 0)
    optimize!(model)
    println("最优值为: ", round(objective_value(model), digits=4))
    println("最优解为：\n", round.(value.(x), digits=4))
end

# ╔═╡ cbd248a0-f972-11f1-9843-45fb98847217
md"""
## 3.3  凹二次最大化（JuMP + Ipopt）

求解 $\max\ x^T C_2 x + c_1^T x$（$C_2$ 负定，为凹二次规划），约束 $Ax \le b$、$x \ge 0$；用 `JuMP` 直接写出二次目标（`sum(c2[i,j]*x[i]*x[j] ...)`），`Ipopt` 求解，输出最优解与最优值（源程序 ex5_3.py）。
"""

# ╔═╡ cbd248a0-f972-11f1-bf9c-932f2076b6d1
let
    c2 = [-1.0 -0.15; -0.15 -2.0]
    c1 = [98.0, 277.0]
    a = [1.0 1.0; 1.0 -2.0]
    b = [100.0, 0.0]
    model = Model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, x[1:2] >= 0)
    @objective(model, Max, sum(c2[i, j] * x[i] * x[j] for i in 1:2, j in 1:2) + sum(c1 .* x))
    @constraint(model, a * x .<= b)
    optimize!(model)
    println("最优解为：", round.(value.(x), digits=4))
    println("最优值为：", round(objective_value(model), digits=4))
end

# ╔═╡ cbd248a0-f972-11f1-aef4-6f9351686d7b
md"""
## 3.4  均值-方差投资组合（JuMP + Ipopt）

读取 `data/5_4.txt` 三种资产年收益数据，逐列求平均得年平均收益 `mu`，对数据求协方差得矩阵 `F`。建立两个二次规划：① 最小化方差 $x^T F x$，约束期望收益 $\mu^T x \ge 0.15$、权重和 $\sum x = 1$；② 最大化期望收益，约束权重和为 1、方差不超过 0.09。分别用 `Ipopt` 求解并输出最优值与最优解（源程序 ex5_4.py）。
"""

# ╔═╡ cbd248a0-f972-11f1-9f60-4fcd0e6a0256
let
    a = Float64.(readdlm(datapath("5_4.txt")))
    mu = vec(sum(a, dims=1)) ./ size(a, 1)
    F = cov(a)
    model1 = Model(Ipopt.Optimizer)
    set_silent(model1)
    @variable(model1, x[1:3] >= 0)
    @objective(model1, Min, sum(F[i, j] * x[i] * x[j] for i in 1:3, j in 1:3))
    @constraint(model1, sum(mu .* x) >= 0.15)
    @constraint(model1, sum(x) == 1)
    optimize!(model1)
    println("最优值为：", round(objective_value(model1), digits=4))
    println("最优解为：", round.(value.(x), digits=4))
    model2 = Model(Ipopt.Optimizer)
    set_silent(model2)
    @variable(model2, y[1:3] >= 0)
    @objective(model2, Max, sum(mu .* y))
    @constraint(model2, sum(y) == 1)
    @constraint(model2, sum(F[i, j] * y[i] * y[j] for i in 1:3, j in 1:3) <= 0.09)
    optimize!(model2)
    println("最优值为：", round(objective_value(model2), digits=4))
    println("最优解为：", round.(value.(y), digits=4))
end

# ╔═╡ cbd248a0-f972-11f1-9f54-8d65a97f43a9
md"""
## 3.5  用 JuMP + Ipopt 求解二次规划

对与 3.3 相同的凹二次目标 $f(x)=x^T C_2 x + c_1^T x$，改用 `JuMP` + `Ipopt` 求最小值：以 $Ax \le b$ 表示不等式约束，用变量下界给定 $x \ge 0$，随机初值出发，输出求解状态、最优值与最优解（源程序 ex5_5.py）。
"""

# ╔═╡ cbd248a0-f972-11f1-93d5-21562a2ce0d7
let
    c2 = [-1.0 -0.15; -0.15 -2.0]
    c1 = [98.0, 277.0]
    a = [1.0 1.0; 1.0 -2.0]
    b = [100.0, 0.0]

    obj(x) = x' * c2 * x + c1' * x

    model = Model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, x[1:2] >= 0)
    Random.seed!(1)
    set_start_value.(x, abs.(randn(2)))
    @objective(model, Min, sum(c2[i, j] * x[i] * x[j] for i in 1:2, j in 1:2) + sum(c1 .* x))
    @constraint(model, a * x .<= b)
    optimize!(model)
    println("求解状态: ", termination_status(model))
    println("目标函数值: ", round(objective_value(model), digits=4))
    println("最优解: ", round.(value.(x), digits=4))
end

# ╔═╡ cbd248a0-f972-11f1-8580-bb9ae63d7b2d
md"""
## 3.6  含等式与不等式约束的非线性规划

目标 $\min \sum x_i^2 + 8$。不等式约束 $x_1^2 - x_2 + x_3^2 \ge 0$、$20 - x_1 - x_2^2 - x_3^2 \ge 0$；等式约束 $-x_1 - x_2^2 + 2 = 0$、$x_2 + 2x_3^2 - 3 = 0$。用 `JuMP` + `Ipopt` 求解，输出求解状态与最优解（源程序 ex5_6.py）。
"""

# ╔═╡ cbd248a0-f972-11f1-ad64-9b207ecbe736
let
    model = Model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, x[1:3] >= 0)
    Random.seed!(1)
    set_start_value.(x, abs.(randn(3)) .+ 0.1)
    @objective(model, Min, sum(x .^ 2) + 8)
    # constr1：不等式约束（>= 0）
    @constraint(model, x[1]^2 - x[2] + x[3]^2 >= 0)
    @constraint(model, 20 - x[1] - x[2]^2 - x[3]^2 >= 0)
    # constr2：等式约束
    @constraint(model, -x[1] - x[2]^2 + 2 == 0)
    @constraint(model, x[2] + 2 * x[3]^2 - 3 == 0)
    optimize!(model)
    println("求解状态: ", termination_status(model))
    println("目标函数值: ", round(objective_value(model), digits=4))
    println("最优解: ", round.(value.(x), digits=4))
end

# ╔═╡ cbd248a0-f972-11f1-954b-4762c8d78c8a
md"""
## 3.7  L1 范数最小化的两种写法

求解等式约束 $Ax = b$ 下的 $\min \sum_{j} c_j |x_j|$（$c = 1..4$）。本单元用辅助变量 $t_j \ge |x_j|$（即 $t_j \ge x_j,\ t_j \ge -x_j$）线性化 `abs` 项，选用 `HiGHS` 求解器，输出最优值与最优解（源程序 ex5_7_1.py）。
"""

# ╔═╡ cbd248a0-f972-11f1-bb31-8559ac918b49
let
    c = collect(1.0:4.0)
    a = [1.0 -1.0 -1.0 1.0; 1.0 -1.0 1.0 -3.0; 1.0 -1.0 -2.0 3.0]
    b = [0.0, 1.0, -1 / 2]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[1:4])
    @variable(model, t[1:4] >= 0)
    @objective(model, Min, sum(c .* t))
    @constraint(model, a * x .== b)
    @constraint(model, t .>= x)
    @constraint(model, t .>= -x)
    optimize!(model)
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(x))
end

# ╔═╡ cbd248a0-f972-11f1-9799-8dc6c87a250c
md"改写为线性规划：引入 $u, v \ge 0$ 令 $x = u - v$，则 $|x| = u + v$，目标变为 $\min\ c^T(u+v)$、约束 $A(u-v) = b$。用 `HiGHS` 求解后分别打印 $u, v$，并还原原问题最优解 $u - v$（源程序 ex5_7_2.py）。"

# ╔═╡ cbd248a0-f972-11f1-8041-4946913541bc
let
    c = collect(1.0:4.0)
    a = [1.0 -1.0 -1.0 1.0; 1.0 -1.0 1.0 -3.0; 1.0 -1.0 -2.0 3.0]
    b = [0.0, 1.0, -1 / 2]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, u[1:4] >= 0)
    @variable(model, v[1:4] >= 0)
    @objective(model, Min, sum(c .* (u .+ v)))
    @constraint(model, a * (u .- v) .== b)
    optimize!(model)
    println("最优值为:", objective_value(model))
    println("最优解为：\n", value.(u), "\n", value.(v))
    println("原问题的最优解为：", value.(u) .- value.(v))
end

# ╔═╡ cbd248a0-f972-11f1-96c2-6fbce85d3d7f
md"""
## 3.8  两料场选址-运输非线性规划

读取 `data/5_8.txt`（依次为工地坐标、需求等），构造决策向量 $[x_1,x_2,y_1,y_2,z_{ij}]$：目标为各工地到两料场的加权运输距离之和；等式约束保证每个工地运量满足需求 $c$，不等式约束保证每个料场运量不超过 $e=20$；各分量 $\ge 0$，随机初值出发用 `Ipopt` 求解，输出两个料场坐标与运输量表（源程序 ex5_8.py）。
"""

# ╔═╡ cbd248a0-f972-11f1-be26-2d9a6eed772f
let
    d = Float64.(readdlm(datapath("5_8.txt")))
    a = d[1, :]
    b = d[2, :]
    c = d[3, :]
    e = [20.0, 20.0]
    model = Model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, xyz[1:16] >= 0)
    Random.seed!(1)
    set_start_value.(xyz, rand(16))
    Z = permutedims(reshape(xyz[5:16], 2, 6))   # 6×2 运输量矩阵
    # 目标：加权运输距离之和（sqrt 内加 1e-8 避免料场与工地重合时的数值退化）
    @objective(model, Min, sum(Z[i, j] * sqrt((xyz[j] - a[i])^2 + (xyz[2+j] - b[i])^2 + 1e-8) for i in 1:6, j in 1:2))
    for i in 1:6
        @constraint(model, sum(Z[i, :]) == c[i])
    end
    @constraint(model, [j=1:2], sum(Z[:, j]) <= e[j])
    optimize!(model)
    println("求解状态: ", termination_status(model))
    s = round.(value.(xyz), digits=4)
    println("目标函数的最优值：", round(objective_value(model), digits=4))
    println("x 的坐标为：", s[1:2])
    println("y 的坐标为：", s[3:4])
    println("料场到工地的运输量为：\n", reshape(s[5:16], 2, 6))
end

# ╔═╡ cbd248a0-f972-11f1-91e8-dfdd8a59aa35
md"""
## 3.9  双目标规划的三种解法

利润目标 $c_1^T x$（取最小即最大利润）与排污目标 $c_2^T x$（最小）的双目标线性规划，约束 $Ax \le b, x \ge 0$。解法一等权平均：最小化 $0.5(c_1+c_2)^T x$；解法二距离法：先分别求两目标各自最优值 $v_1, v_2$，再最小化到理想点的距离平方 $(c_1x-v_1)^2+(c_2x-v_2)^2$；解法三序贯（分层）法：在附加约束 $c_1^T x = v_1$ 下最小化 $c_2^T x$。线性模型用 `HiGHS` 求解，距离法二次规划用 `Ipopt` 求解（源程序 ex5_9.py）。
"""

# ╔═╡ cbd248a0-f972-11f1-8b2c-4f6fdb230059
let
    c1 = [-2.0, -3.0]
    c2 = [1.0, 2.0]
    a = [0.5 0.25; 0.2 0.2; 1.0 5.0; -1.0 -1.0]
    b = [8.0, 4.0, 72.0, -10.0]
    # 解法一：等权平均
    model1 = Model(HiGHS.Optimizer)
    set_silent(model1)
    @variable(model1, x[1:2] >= 0)
    @constraint(model1, a * x .<= b)
    @objective(model1, Min, 0.5 * sum((c1 .+ c2) .* x))
    optimize!(model1)
    println("最优解为：", value.(x))
    println("最优值为：", objective_value(model1))
    # 分别求两目标各自的最优值
    model_v1 = Model(HiGHS.Optimizer)
    set_silent(model_v1)
    @variable(model_v1, xv1[1:2] >= 0)
    @constraint(model_v1, a * xv1 .<= b)
    @objective(model_v1, Min, sum(c1 .* xv1))
    optimize!(model_v1)
    v1 = objective_value(model_v1)
    model_v2 = Model(HiGHS.Optimizer)
    set_silent(model_v2)
    @variable(model_v2, xv2[1:2] >= 0)
    @constraint(model_v2, a * xv2 .<= b)
    @objective(model_v2, Min, sum(c2 .* xv2))
    optimize!(model_v2)
    v2 = objective_value(model_v2)
    println("两个目标函数的最优值分别为：", v1, " ", v2)
    # 解法二：距离法（最小化到理想点的距离平方）
    model2 = Model(Ipopt.Optimizer)
    set_silent(model2)
    @variable(model2, xm[1:2] >= 0)
    @constraint(model2, a * xm .<= b)
    l1 = sum(c1 .* xm)
    l2 = sum(c2 .* xm)
    @objective(model2, Min, (l1 - v1)^2 + (l2 - v2)^2)
    optimize!(model2)
    println("解法二的最优解：", value.(xm))
    # 解法三：序贯法（固定利润目标为最优值后最小化排放目标）
    model3 = Model(HiGHS.Optimizer)
    set_silent(model3)
    @variable(model3, x3[1:2] >= 0)
    @constraint(model3, a * x3 .<= b)
    @constraint(model3, sum(c1 .* x3) == v1)
    @objective(model3, Min, sum(c2 .* x3))
    optimize!(model3)
    xr = value.(x3)
    println("解法三的最优解：", xr)
    println("利润：", -sum(c1 .* xr))
    println("排放污染物：", sum(c2 .* xr))
end

# ╔═╡ cbd248a0-f972-11f1-9d30-c3becf31401c
md"""
## 3.10  带角度约束的偏差修正

给定 6 个点坐标 `x0, y0` 与方位角 `q`，先算两两欧氏距离阵 `d`（对角置 $\infty$）、方位角阵 `a0`、夹角阵 `b0`，分别写入 `data/5_10.xlsx` 的 sheet1、sheet2。再以偏差向量绝对值之和 $\sum|x_i|$ 为目标（用辅助变量 $t_i \ge |x_i|$ 线性化），用 `Ipopt` 在角度不等式约束、$x_i \in [-30,30]$ 边界下求最小修正量（随机初值出发），打印最优值与最优解（源程序 ex5_10.py）。
"""

# ╔═╡ cbd248a0-f972-11f1-a8b4-97fe6d5757b8
let
    x0 = [150.0, 85, 150, 145, 130, 0]
    y0 = [140.0, 85, 155, 50, 150, 0]
    q = [243.0, 236, 220.5, 159, 230, 52]
    d = zeros(6, 6)
    a0 = zeros(6, 6)
    b0 = zeros(6, 6)
    xy0 = hcat(x0, y0)
    for i in 1:6, j in 1:6
        d[i, j] = norm(xy0[i, :] - xy0[j, :])
    end
    d[d .== 0] .= Inf
    a0 .= asin.(8.0 ./ d) .* 180 / pi
    xy1 = x0 .+ im .* y0
    xy2 = exp.(im .* q .* pi ./ 180)
    for m in 1:6, n in 1:6
        if n != m
            b0[m, n] = angle((xy2[n] - xy2[m]) / (xy1[m] - xy1[n]))
        end
    end
    b0 .*= 180 / pi

    # 写入 data/5_10.xlsx 的 sheet1、sheet2（纯数值矩阵，无表头）
    XLSX.openxlsx(datapath("5_10.xlsx"), mode="w") do xf
        sh1 = xf[1]
        XLSX.rename!(sh1, "sheet1")
        for i in 1:6, j in 1:6
            sh1[i, j] = a0[i, j]
        end
        XLSX.addsheet!(xf, "sheet2")
        sh2 = xf["sheet2"]
        for i in 1:6, j in 1:6
            sh2[i, j] = b0[i, j]
        end
    end

    model = Model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, -30 <= x[1:6] <= 30)
    @variable(model, t[1:6] >= 0)
    Random.seed!(1)
    set_start_value.(x, 30 .* rand(6))
    set_start_value.(t, 30 .* rand(6))
    @constraint(model, t .>= x)
    @constraint(model, t .>= -x)
    @objective(model, Min, sum(t))
    for i in 1:5, j in i+1:6
        @constraint(model, abs(b0[i, j] + (x[i] + x[j]) / 2) - a0[i, j] >= 0)
    end
    optimize!(model)
    println("求解状态: ", termination_status(model))
    println("目标函数的最优值：", round(objective_value(model), digits=4))
    println("最优解为：", round.(value.(x), digits=4))
end

# ╔═╡ Cell order:
# ╟─cbd248a0-f972-11f1-bec4-bbf67baaa505
# ╠═cbd248a0-f972-11f1-bd21-830a37748972
# ╟─cbd248a0-f972-11f1-83d5-17a740ac56a5
# ╠═cbd248a0-f972-11f1-bf6c-934888e28e48
# ╟─cbd248a0-f972-11f1-9843-45fb98847217
# ╠═cbd248a0-f972-11f1-bf9c-932f2076b6d1
# ╟─cbd248a0-f972-11f1-aef4-6f9351686d7b
# ╠═cbd248a0-f972-11f1-9f60-4fcd0e6a0256
# ╟─cbd248a0-f972-11f1-9f54-8d65a97f43a9
# ╠═cbd248a0-f972-11f1-93d5-21562a2ce0d7
# ╟─cbd248a0-f972-11f1-8580-bb9ae63d7b2d
# ╠═cbd248a0-f972-11f1-ad64-9b207ecbe736
# ╟─cbd248a0-f972-11f1-954b-4762c8d78c8a
# ╠═cbd248a0-f972-11f1-bb31-8559ac918b49
# ╟─cbd248a0-f972-11f1-9799-8dc6c87a250c
# ╠═cbd248a0-f972-11f1-8041-4946913541bc
# ╟─cbd248a0-f972-11f1-96c2-6fbce85d3d7f
# ╠═cbd248a0-f972-11f1-be26-2d9a6eed772f
# ╟─cbd248a0-f972-11f1-91e8-dfdd8a59aa35
# ╠═cbd248a0-f972-11f1-8b2c-4f6fdb230059
# ╟─cbd248a0-f972-11f1-9d30-c3becf31401c
# ╠═cbd248a0-f972-11f1-a8b4-97fe6d5757b8

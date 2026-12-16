### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd81500-f972-11f1-85cd-b12552e4f10c
md"""
## 依赖导入

博弈论一节：矩阵对策的均衡条件用增广线性方程组、精确有理数行最简形与伪逆最小范数解求解；对策值用一对线性规划（LP）计算；连续对策的混合平衡用非线性约束优化求解。
"""

# ╔═╡ cbd81500-f972-11f1-81ff-29107f7c7d06
begin
    using LinearAlgebra, Statistics
    using DelimitedFiles, Printf
    using JuMP, HiGHS, Ipopt

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    # sympy.Matrix.rref 的等价实现：在有理数域上做精确 Gauss–Jordan 消元
    function rref_exact(M::AbstractMatrix{<:Integer})
        A = Rational{BigInt}.(M)
        m, n = size(A)
        r = 1
        pivots = Int[]
        for c in 1:n
            r > m && break
            p = findfirst(i -> A[i, c] != 0, r:m)
            p === nothing && continue
            pi = r + p - 1
            if pi != r
                tmp = copy(A[r, :])
                A[r, :] .= A[pi, :]
                A[pi, :] .= tmp
            end
            A[r, :] ./= A[r, c]
            for i in 1:m
                i == r && continue
                if A[i, c] != 0
                    A[i, :] .-= A[i, c] .* A[r, :]
                end
            end
            push!(pivots, c)
            r += 1
        end
        return A, pivots
    end

    fmt_rat(q::Rational) = denominator(q) == 1 ? string(numerator(q)) : string(numerator(q), "/", denominator(q))
end

# ╔═╡ cbd81500-f972-11f1-a593-d95d974d41ec
md"""
## 14.3  矩阵对策的均衡条件与线性方程组

6×6 实对策矩阵 A（每行一个策略）。把局中一的均衡条件写成 $A^{\top}x-u=0$：`Az1` 是 $A^{\top}$ 横接 -1 列，`Az2` 再纵接归一化方程 [1,…,1 | 0]，构成完整的系数阵；`B` 为常数项列（末行 1、其余 0），横接后得增广阵 `Az3`。精确行最简形由有理数域 `rref_exact` 求得（对应 sympy `Matrix.rref()`），并按行打印；`pinv(Az2) @ B` 求最小范数解。最后把对策矩阵 A 以 `%.0f` 保存到 `data/16_3.txt`，供 14.4 读取（源程序 ex16_3.py）。

Julia 适配说明：`rref_exact` 的主元列为 [1,2,3,4,5,7]，行最简形与 sympy 相同（含 1/3）；打印格式用 `[a, b, ...]` 逐行代替 sympy 的 `Matrix([...])`。
"""

# ╔═╡ cbd81500-f972-11f1-8d05-23f9590211c8
let
    A = [3 1 1 1 1 -1; 1 3 1 1 -1 1; 1 -1 3 1 1 1; -1 1 1 3 1 1; 1 1 -1 1 3 1; 1 1 1 -1 1 3]
    Az1 = hcat(A', -ones(6))
    Az2 = vcat(Az1, [1 1 1 1 1 1 0])
    B = reshape([0, 0, 0, 0, 0, 0, 1], 7, 1)
    Az3 = hcat(Az2, B)
    s1, piv = rref_exact(Int.(Az3))
    s2 = pinv(Az2) * B
    println("行最简形为：")
    for i in 1:size(s1, 1)
        println("[", join([fmt_rat(s1[i, j]) for j in 1:size(s1, 2)], ", "), "]")
    end
    println("最小范数解为：\n", s2)
    open(datapath("16_3.txt"), "w") do io
        for i in 1:size(A, 1)
            println(io, join([@sprintf("%.0f", A[i, j]) for j in 1:size(A, 2)], " "))
        end
    end
    nothing
end

# ╔═╡ cbd81500-f972-11f1-bc29-7f7ecb7051c2
md"""
## 14.4  两个线性规划求解矩阵对策（数据来自 14.3）

读 `data/16_3.txt` 的支付矩阵 A，变量 x、y 均 6 维且非负。局中一 LP：变量 u，Maximize u，约束 $A^{\top}x\ge u$、$\sum x=1$；局中二 LP：变量 v，Minimize v，约束 $Ay\le v$、$\sum y=1$。原 Python 用 `cvxpy` 以 `GLPK_MI` 求解；这里用 `solve_game_lp`（JuMP + HiGHS）求解同一对 LP，分别打印最优值 u、最优解 x 与最优值 v、最优解 y。最优时 u=v 即对策值。（源程序 ex16_4.py）

结果：u=v=1，x=y=[1/3, 0, 0, 1/3, 0, 1/3]（浮点误差约 1e-16，与 cvxpy 结果一致）。
"""

# ╔═╡ cbd81500-f972-11f1-9321-b700bd1a3034
# 矩阵对策的一对线性规划（对方支付矩阵 A）：
# 局中一：max u s.t. A'x >= u, sum(x)=1, x>=0；局中二：min v s.t. Ay <= v, sum(y)=1, y>=0
function solve_game_lp(A::AbstractMatrix)
    n = size(A, 1)
    m1 = Model(HiGHS.Optimizer)
    set_silent(m1)
    @variable(m1, x[1:n] >= 0)
    @variable(m1, u)
    @objective(m1, Max, u)
    @constraint(m1, [i = 1:n], sum(A[j, i] * x[j] for j in 1:n) >= u)
    @constraint(m1, sum(x) == 1)
    optimize!(m1)
    m2 = Model(HiGHS.Optimizer)
    set_silent(m2)
    @variable(m2, y[1:n] >= 0)
    @variable(m2, v)
    @objective(m2, Min, v)
    @constraint(m2, [i = 1:n], sum(A[i, j] * y[j] for j in 1:n) <= v)
    @constraint(m2, sum(y) == 1)
    optimize!(m2)
    return objective_value(m1), value.(x), objective_value(m2), value.(y)
end

let
    A = readdlm(datapath("16_3.txt"))
    u, x, v, y = solve_game_lp(A)
    println("最优值 u:", u)
    println("最优解 x:\n", x)
    println("最优解 v:", v)
    println("最优解 y:\n", y)
end

# ╔═╡ cbd81500-f972-11f1-96e3-53215b1636ed
md"""
## 14.5  3×3 具体对策的双 LP 解法

给定 3×3 支付矩阵（元素为 1/3、1/2、-2/5 等分数），方法与 14.4 完全相同：构造 Maximize u（$A^{\top}x\ge u$、$\sum x=1$）与 Minimize v（$Ay\le v$、$\sum y=1$）一对线性规划，均由 JuMP + HiGHS 求解（原代码用 `cvxpy` 的 `GLPK_MI`），打印最优值与保留 4 位的最优解 x、y。（源程序 ex16_5.py）

结果：u = -0.018867924528301883（v 与之相等）、x = [0.5283, 0, 0.4717]、y = [0, 0.3774, 0.6226]，与 Python 参考一致。
"""

# ╔═╡ cbd81500-f972-11f1-8d6f-476002083212
let
    A = [1 / 3 1 / 2 -1 / 3; -2 / 5 1 / 5 -1 / 2; 1 / 2 -3 / 5 1 / 3]
    u, x, v, y = solve_game_lp(A)
    println("最优值 u:", u)
    println("最优解 x:\n", round.(x, digits=4))
    println("最优解 v:", v)
    println("最优解 y:\n", round.(y, digits=4))
end

# ╔═╡ cbd81500-f972-11f1-8321-31aa3cdc7d1c
md"""
## 14.7  连续对策混合平衡的非线性规划解法

甲、乙两队的 3×3 支付矩阵 a、b。决策向量 z 的前三分量是甲的混合策略 x、后三个是乙的混合策略 y。用非线性约束优化解平衡：目标取 z 的分量和（即 x、y 概率和 = 2）；不等式约束 $x^{\top}a y - (ay)_i\ge 0$ 与 $x^{\top}b y - (b^{\top}x)_j\ge 0$；等式约束 x、y 两段概率和为 1；bounds 各分量 [0,1]。原 Python 用 `scipy.optimize.minimize`（SLSQP）；这里用 JuMP + Ipopt 求解同一 NLP（变量初值取 0.5），打印求解状态/目标值、x、y 及两队平均得分 x·a·y、x·b·y。原打印的 OptimizeResult 详细信息在 Julia 版改为状态与目标值摘要。（源程序 ex16_7.py）

结果：x = [0.5, 0, 0.5]、y = [0, 0.5, 0.5]，甲队平均得分 12.5、乙队平均得分 14.5，与 SLSQP 参考一致（零分量处为 1e-11 量级的数值零）。
"""

# ╔═╡ cbd81500-f972-11f1-8937-b1ad1f5300a2
let
    a = [14 13 12; 13 12 12; 12 12 13]
    b = [13 14 15; 14 15 15; 15 15 14]
    model = Model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, 0 <= z[1:6] <= 1)
    for i in 1:6
        set_start_value(z[i], 0.5)
    end
    @objective(model, Min, sum(z[i] for i in 1:6))
    @constraint(model, sum(z[1:3]) == 1)
    @constraint(model, sum(z[4:6]) == 1)
    xay = sum(a[k, l] * z[k] * z[3+l] for k in 1:3, l in 1:3)
    for i in 1:3
        ayi = sum(a[i, l] * z[3+l] for l in 1:3)
        @NLconstraint(model, xay - ayi >= 0)
    end
    xby = sum(b[k, l] * z[k] * z[3+l] for k in 1:3, l in 1:3)
    for j in 1:3
        btxj = sum(b[k, j] * z[k] for k in 1:3)
        @NLconstraint(model, xby - btxj >= 0)
    end
    optimize!(model)
    println("解的详细信息如下：\nstatus = ", termination_status(model), ", objective = ",
        objective_value(model))
    zv = value.(z)
    x = zv[1:3]
    y = zv[4:6]
    println("x 的解为:", x)
    println("y 的解为:", y)
    println("甲队平均得分:", x' * a * y)
    println("乙队平均得分:", x' * b * y)
end

# ╔═╡ Cell order:
# ╟─cbd81500-f972-11f1-85cd-b12552e4f10c
# ╠═cbd81500-f972-11f1-81ff-29107f7c7d06
# ╟─cbd81500-f972-11f1-a593-d95d974d41ec
# ╠═cbd81500-f972-11f1-8d05-23f9590211c8
# ╟─cbd81500-f972-11f1-bc29-7f7ecb7051c2
# ╠═cbd81500-f972-11f1-9321-b700bd1a3034
# ╟─cbd81500-f972-11f1-96e3-53215b1636ed
# ╠═cbd81500-f972-11f1-8d6f-476002083212
# ╟─cbd81500-f972-11f1-8321-31aa3cdc7d1c
# ╠═cbd81500-f972-11f1-8937-b1ad1f5300a2

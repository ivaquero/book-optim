### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd41d60-f972-11f1-895e-af9d27e76218
md"""
## 依赖导入

本例集合演示常微分/差分方程模型的数值求解与参数拟合：用自编自适应 Dormand–Prince RK45 积分器 `odeint`（对应 `scipy.integrate.odeint`）积分方程组（Logistic、Lorenz、三体轨道、追及与拦截问题等），用 `LsqFit.curve_fit` 拟合模型参数、用 `JuMP` + `Ipopt` 求解带约束非线性优化，并用 `XLSX` 读取 Excel 数据、`CairoMakie` 绘图。
"""

# ╔═╡ cbd41d60-f972-11f1-adf5-1bb2a97e4b9d
begin
    using CairoMakie
    using LinearAlgebra, Statistics, Random
    using LsqFit
    using JuMP, Ipopt
    using XLSX

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    # 自适应步长 Dormand–Prince RK45 积分器（对应 scipy.integrate.odeint）
    # f(y, t) 返回导数向量；t 为输出时刻向量；返回 length(t) × length(y0) 矩阵
    function odeint(f, y0, t; rtol = 1e-7, atol = 1e-7)
        n = length(t)
        m = length(y0)
        Y = zeros(n, m)
        Y[1, :] .= y0
        y = collect(float.(y0))
        for i in 1:n-1
            t0 = t[i]
            t1 = t[i+1]
            h = t1 - t0
            while t0 < t1 - 1e-14
                if t0 + h > t1
                    h = t1 - t0
                end
                k1 = f(y, t0)
                k2 = f(y .+ h*(1/5)*k1, t0 + h/5)
                k3 = f(y .+ h*(3/40*k1 + 9/40*k2), t0 + 3h/10)
                k4 = f(y .+ h*(44/45*k1 - 56/15*k2 + 32/9*k3), t0 + 4h/5)
                k5 = f(y .+ h*(19372/6561*k1 - 25360/2187*k2 + 64448/6561*k3 - 212/729*k4), t0 + 8h/9)
                k6 = f(y .+ h*(9017/3168*k1 - 355/33*k2 + 46732/5247*k3 + 49/176*k4 - 5103/18656*k5), t0 + h)
                ynew = y .+ h*(35/384*k1 + 500/1113*k3 + 125/192*k4 - 2187/6784*k5 + 11/84*k6)
                k7 = f(ynew, t0 + h)
                err = h*(71/57600*k1 - 71/16695*k3 + 71/1920*k4 - 17253/339200*k5 + 22/525*k6 - 1/40*k7)
                sc = atol .+ rtol .* max.(abs.(y), abs.(ynew))
                en = sqrt(mean((err ./ sc).^2))
                if en <= 1 || h <= 1e-12
                    t0 += h
                    y = ynew
                    h *= en == 0 ? 5.0 : clamp(0.9 * en^(-0.2), 0.2, 5.0)
                else
                    h *= clamp(0.9 * en^(-0.2), 0.2, 1.0)
                end
            end
            Y[i+1, :] .= y
        end
        return Y
    end
end

# ╔═╡ cbd41d60-f972-11f1-b1c5-a7a9ec9b2f6e
md"""
## 全局绘图配置

用 CairoMakie 的 `set_theme!` 统一字号为 15 并指定中文字体，保证后续各图的公式标签正常显示。
"""

# ╔═╡ cbd41d60-f972-11f1-88a0-654640eee8c0
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize = 15, fonts = (; regular = cjk, bold = cjk))
    nothing
end

# ╔═╡ cbd41d60-f972-11f1-928e-7fb3940dd007
md"""
## 6.1  Logistic 微分方程解曲线

对 Logistic 增长 $i(t)=\dfrac{1}{1+(1/i_0-1)e^{-rt}}$（$i_0=0.1, r=0.01$），左子图画其导数 $\dfrac{di}{dt}=r\,i(1-i)$、右子图画 $i(t)$ 随 $t\in[0,800]$ 的曲线，二者互相印证（源程序 zex8_1.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-afab-ebb5178eb90c
let
    i0 = 0.1
    r = 0.01

    it(t) = 1 / (1 + (1 / i0 - 1) * exp(-r * t))
    dit(t) = r * it(t) * (1 - it(t))

    t = collect(range(0, 800; length = 801))
    fig = Figure(size = (900, 380))
    ax = Axis(fig[1, 1]; xlabel = "t", ylabel = "di/dt")
    ax2 = Axis(fig[1, 2]; xlabel = "t", ylabel = "i(t)")
    lines!(ax, t, dit.(t))
    lines!(ax2, t, it.(t))
    fig
end

# ╔═╡ cbd41d60-f972-11f1-95df-2f48bbfc43ea
md"""
## 6.8  悬链线型方程数值积分

把二阶方程化为一阶方程组 `yx`（初值 $[0,0]$），用 `odeint` 在 $x\in[0,1)$、步长 $10^{-5}$ 上积分，绘制 $y_0(x)$ 曲线（源程序 ex8_8.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-bb9c-dd748f1d1e62
let
    yx(y, x) = [y[2], sqrt(1 + y[2]^2) / 5 / (1 - x)]

    x0 = collect(range(0, 0.99999; length = 100000))
    y0 = odeint(yx, [0.0, 0.0], x0)
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1])
    lines!(ax, x0, y0[:, 1])
    fig
end

# ╔═╡ cbd41d60-f972-11f1-aa36-116d5745b53a
md"""
## 6.9  Lorenz 吸引子与初值敏感性

用 `odeint` 积分 Lorenz 方程组 `g`（$\sigma=10,\rho=28,\beta=8/3$）。先 `Random.seed!(2)` 固定随机初值 $s_{01}$ 以保证每次运行可比（Julia 随机数取值与 numpy 不同，但同样可复现）；左子图用 3D 绘制轨线 $(x,y,z)$。再取扰动初值 $s_{02}=s_{01}+10^{-6}$ 积分，右子图绘制两条轨线 $x_1(t)-x_2(t)$ 之差随 $t$ 的增长，展示混沌系统的初值敏感性（源程序 ex8_9.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-a313-ab65250429d7
let
    Random.seed!(2)
    sigma = 10
    rho = 28
    beta = 8 / 3

    g(f, t) = [sigma * (f[2] - f[1]), rho * f[1] - f[2] - f[1] * f[3], f[1] * f[2] - beta * f[3]]

    s01 = rand(3)
    t0 = collect(range(0, 50; length = 5000))
    s1 = odeint(g, s01, t0)
    fig = Figure(size = (900, 420))
    ax = Axis3(fig[1, 1]; xlabel = "x", ylabel = "y", zlabel = "z")
    lines!(ax, s1[:, 1], s1[:, 2], s1[:, 3]; color = :red, linewidth = 1)
    s02 = s01 .+ 0.000001
    s2 = odeint(g, s02, t0)
    ax2 = Axis(fig[1, 2]; xlabel = "t", ylabel = "x1(t)-x2(t)")
    scatterlines!(ax2, t0, s1[:, 1] .- s2[:, 1]; markersize = 2, linewidth = 0.5)
    fig
end

# ╔═╡ cbd41d60-f972-11f1-a1fd-2d9d523714dd
md"""
## 6.10  追击运动微分方程

`df` 定义追者沿视线方向以速度 $w$ 运动的方程组，`d` 为两者距离函数。分别在 $t_1\in[0,3.4068]$（$w=20$，终值时间逐步凑出）与 $t_2\in[0,50]$（$w=5$）上积分，绘制两张距离 $d$ 随时间变化的曲线，比较可截获与追不上的情形（源程序 ex8_10.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-93f4-19b8676bc6ec
let
    function df(f, t, w)
        r = sqrt((10 + 20 * cos(t) - f[1])^2 + (20 + 15 * sin(t) - f[2])^2)
        return [
            w / r * (10 + 20 * cos(t) - f[1]),
            w / r * (20 + 15 * sin(t) - f[2]),
        ]
    end

    d(xy, t) = sqrt.((xy[:, 1] .- 10 .- 20cos.(t)).^2 .+ (xy[:, 2] .- 20 .- 15sin.(t)).^2)

    t1 = collect(range(0, 3.4068; length = 100))
    s1 = odeint((f, t) -> df(f, t, 20.0), [0.0, 0.0], t1)
    d1 = d(s1, t1)
    t2 = collect(range(0, 50; length = 501))
    s2 = odeint((f, t) -> df(f, t, 5.0), [0.0, 0.0], t2)
    d2 = d(s2, t2)

    fig = Figure(size = (900, 380))
    ax = Axis(fig[1, 1]; xlabel = "t", ylabel = "d")
    lines!(ax, t1, d1)
    ax2 = Axis(fig[1, 2]; xlabel = "t", ylabel = "d")
    lines!(ax2, t2, d2)
    fig
end

# ╔═╡ cbd41d60-f972-11f1-8a31-1951f8b10ddd
md"""
## 6.12  限制性三体问题的周期轨道

以地月质量比 $\mu=1/82.45$ 构造旋转坐标系下的 Hill 方程组 `dz`（4 维状态），用 `odeint` 从初值 $[1.2,0,0,-1.0494]$ 积分 $t\in[0,100]$，在 $(x,z)$ 平面绘制轨道曲线（源程序 ex8_12.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-9360-194e1be80b60
let
    mu = 1 / 82.45
    lamda = 1 - mu

    function dz(z, t)
        r1 = sqrt((z[1] + mu)^2 + z[3]^2)
        r2 = sqrt((z[1] + lamda)^2 + z[3]^2)
        return [
            z[2],
            2 * z[4] + z[1] - lamda * (z[1] + mu) / r1^3 - mu * (z[1] - lamda) / r2^3,
            z[4],
            -2 * z[2] + z[3] - lamda * z[3] / r1^3 - mu * z[3] / r2^3,
        ]
    end

    t = collect(range(0, 100; length = 1001))
    s = odeint(dz, [1.2, 0.0, 0.0, -1.0494], t)
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1])
    lines!(ax, s[:, 1], s[:, 3])
    fig
end

# ╔═╡ cbd41d60-f972-11f1-b167-856b73357a7b
md"""
## 6.13  美国人口 Logistic 拟合

读取 `data/8_13.xlsx`，隔行提取有效人口数据 `xd`、年份 `td`。方法一用 `LsqFit.curve_fit` 在参数边界 `bd` 下拟合 Logistic $x(t)$（初值 $x(1790)=3.9$）得 `p1` 并预测 2010 年值；方法二/三把模型线性化，分别以 $x_k$、$x_{k+1}$ 构造系数矩阵与常数项列（`b1`、`b2`），用 `pinv` 最小二乘估计 $r, x_m$，再预测 2010 年人口并横向比较（源程序 ex8_13.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-8f28-614dd2a5af5b
let
    mat = XLSX.readxlsx(datapath("8_13.xlsx"))[1][:]
    xd = [Float64(v) for row in 2:2:size(mat, 1) for v in mat[row, :] if !ismissing(v)]
    td = collect(range(1790, 2000; length = 22))

    x(t, r, xm) = xm / (1 + (xm / 3.9 - 1) * exp(-r * (t - 1790)))
    xmod(t, p) = p[2] ./ (1 .+ (p[2] / 3.9 - 1) .* exp.(-p[1] .* (t .- 1790)))
    bd = ([0.0, 0.1], [200.0, 1000.0])
    # 初值取 [0.03, 300] 使 LM 收敛到与 scipy curve_fit 相同的极小点
    p1 = LsqFit.curve_fit(xmod, td[2:end], xd[2:end], [0.03, 300.0];
                          lower = bd[1], upper = bd[2]).param
    println(p1)
    println("2010 年的预测值为：", round(x(2010, p1[1], p1[2]), digits = 4))

    n = length(xd)
    b1 = diff(xd) ./ 10 ./ xd[1:end-1]
    a1 = [ones(n - 1) -xd[1:end-1]]
    p2 = pinv(a1) * b1
    r = p2[1]
    xm = r / p2[2]
    xh2 = x(2010, r, xm)
    println("----------")
    println(round(r, digits = 4))
    println(round(xm, digits = 4))
    println(round(xh2, digits = 4))

    b2 = diff(xd) ./ 10 ./ xd[2:end]
    a2 = [ones(n - 1) -xd[2:end]]
    p3 = pinv(a2) * b2
    r = p3[1]
    xm = r / p3[2]
    xh3 = x(2010, r, xm)
    println("----------")
    println(round(r, digits = 4))
    println(round(xm, digits = 4))
    println(round(xh3, digits = 4))
end

# ╔═╡ cbd41d60-f972-11f1-b4df-af1c84b0be8f
md"""
## 6.14  捕食者-食饵方程参数辨识

给定时刻 `t0` 与食饵 `x0`、捕食者 `y0` 观测，构造差分 $\Delta t, \Delta x, \Delta y$，把 Lotka-Volterra 方程离散为线性方程组：`mat1, mat2` 拼成系数矩阵 `mat`、`b` 为常数项列，用 `pinv` 最小二乘拟合模型参数 $a, b, c, d$ 并输出（源程序 ex8_14.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-a30c-4b1bbe02a932
let
    t0 = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18]
    x0 = [60, 63, 64, 63, 61, 58, 53, 44, 39, 38, 41, 46, 53]
    y0 = [30, 34, 38, 44, 50, 55, 58, 56, 47, 38, 30, 27, 26]
    dt = diff(t0)
    dx = diff(x0)
    dy = diff(y0)
    temp = x0[1:end-1] .* y0[1:end-1]
    mat1 = [x0[1:end-1] -temp zeros(12, 2)]
    mat2 = [zeros(12, 2) -y0[1:end-1] temp]
    mat = vcat(mat1, mat2)
    b = vcat(dx ./ dt, dy ./ dt)
    cs = pinv(mat) * b
    println("参数 a,b,c,d 的值分别为: ", round.(cs, digits = 4))
end

# ╔═╡ cbd41d60-f972-11f1-aaeb-55a2ed6c2b18
md"""
## 6.16  等额本息月供（差分方程解析解）

贷款 $Q=300000$、月利率 $r=0.051/12$、期数 $N=360$，用等额本息公式 $x=\dfrac{(1+r)^N Q r}{(1+r)^N-1}$ 计算月供（保留 2 位）并输出总还款额 $x\cdot N$（源程序 ex8_16.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-a036-099b337a49b0
let
    Q = 300000
    r = 0.051 / 12
    N = 360
    x = round((1 + r)^N * Q * r / ((1 + r)^N - 1), digits = 2)
    println(x)
    println(x * N)
end

# ╔═╡ cbd41d60-f972-11f1-a7a3-67f4dc4a821f
md"""
## 6.17  人口 Logistic 离散模型拟合

读取 `data/8_13.xlsx` 提取有效人口 `xd`，以 $x_{k+1}=a x_k + b x_k^2$ 建立线性模型（`A` 为系数矩阵），用 `pinv` 最小二乘拟合参数 `cs`，据此递推预测 2010 年人口 `xh` 并输出（源程序 ex8_17.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-83e4-8ffbe60611e6
let
    mat = XLSX.readxlsx(datapath("8_13.xlsx"))[1][:]
    xd = [Float64(v) for row in 2:2:size(mat, 1) for v in mat[row, :] if !ismissing(v)]
    A = [xd[1:end-1] xd[1:end-1].^2]
    cs = pinv(A) * xd[2:end]
    xh = cs[1] * xd[end] + cs[2] * xd[end]^2
    println("参数值为：", round.(cs, digits = 4))
    println("2010 年人口预测值为：", round(xh, digits = 4))
end

# ╔═╡ cbd41d60-f972-11f1-9bbd-03209dfd1c39
md"""
## 6.18  追及问题的欧拉法数值解

追者速度 $u=5v$（$v=1$）、步长 $dt=4\times10^{-5}$，从原点 $(0,0)$ 出发，每步沿指向目标的视线方向用欧拉法更新 $(x,y)$ 与时间 $t$，同时逐点绘制轨线；当 $x$ 接近 1 时停止，输出 $x, y, t$（源程序 ex8_18.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-ac74-dfdb9554d249
let
    v = 1
    u = 5 * v
    dt = 0.00004
    x = 0.0
    y = 0.0
    t = 0.0
    xs = Float64[x]
    ys = Float64[y]
    while x <= 0.99999
        pq = [1 - x, v * t - y]
        x = x + u * pq[1] / norm(pq) * dt
        y = y + u * pq[2] / norm(pq) * dt
        t = t + dt
        push!(xs, x)
        push!(ys, y)
    end
    println("x=", round(x, digits = 4))
    println("y=", round(y, digits = 4))
    println("t=", round(t, digits = 4))
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "y")
    scatter!(ax, xs, ys; markersize = 2)
    fig
end

# ╔═╡ cbd41d60-f972-11f1-b1cc-09b224f433b6
md"""
## 6.19  捕捞策略优化（两种建模）

渔场捕捞模型上半：枚举年捕捞死亡率参数 $k\in[0,0.875)$（步长 $10^{-3}$），由存活率 $a=1-0.2^{1/12}$ 递推四个年龄组鱼群量 $x_1\dots x_4$，累加得年产量序列 $Z$，用 `findmax` 找最大产量及对应的 $k_4=0.001\cdot(\text{ind}-1)$、$k_3=0.42k_4$，并绘制产量-捕捞强度曲线 $z(k)$（源程序 ex8_19_1.py）。
"""

# ╔═╡ cbd41d60-f972-11f1-9dde-c9aa3979c48a
let
    a = 1 - 0.2^(1 / 12)
    m = 1.109 * 10^5
    w3 = 17.86
    w4 = 22.99
    X = Vector{Float64}[]
    Z = Float64[]
    N = Float64[]
    ks = collect(0:0.001:0.874)
    for k in ks
        x1 = 1.22 * 10^11 * (
            1 - 1 / (
                m * (1 - a - 0.42 * k)^8 * (1 - a)^24 *
                (1 / 2 + (1 - a - k)^8 * (1 - a)^4)
            )
        )
        x2 = (1 - a)^12 * x1
        x3 = (1 - a)^12 * x2
        x4 = (1 - a - 0.42 * k)^8 * (1 - a)^4 * x3
        push!(X, [x1, x2, x3, x4])
        n = m * (1 - a - 0.42 * k)^8 * (1 - a)^24 *
            (1 / 2 + (1 - a - k)^8 * (1 - a)^4) * x1
        push!(N, n)
        z = 0.42 * k * w3 * (1 - (1 - a - 0.42 * k)^8) / (a + 0.42 * k) * x3 +
            k * w4 * (1 - (1 - a - k)^8) / (a + k) * x4
        push!(Z, z)
    end
    mz, ind = findmax(Z)
    k4 = 0.001 * (ind - 1)
    k3 = 0.42 * k4
    println("最大生产量：", mz)
    println("各年龄组鱼群数：", X[ind])
    println("k4=", k4)
    println("k3=", k3)
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1]; xlabel = "k", ylabel = "z")
    lines!(ax, ks, Z)
    fig
end

# ╔═╡ cbd41d60-f972-11f1-8466-67369bffe375
md"""
下半改用 `JuMP` + `Ipopt` 直接优化：决策向量 $z=[x_1,x_2,x_3,x_4,k]$，`n(z)` 为补充量、`b(z)` 为存活率，目标 `obj(z)` 取负年产量（等价于最大化产量）；四个等式约束表达相邻年龄组的递推关系，变量下界 $x_i\ge 10^9$、$k\in[0,1-a)$，从随机初值 $1000\cdot\text{rand}(5)$ 出发，打印求解状态、最优解与最优值（源程序 ex8_19_2.py；原程序未固定随机种子，此处固定 `Random.seed!(1)` 以便复现）。
"""

# ╔═╡ cbd41d60-f972-11f1-b420-5bee2e15c653
let
    a = 1 - 0.2^(1 / 12)
    m = 1.109 * 10^5
    w = [5.07, 11.55, 17.86, 22.99]

    nfun(z) = m / 2 * (1 - a - 0.42 * z[5])^8 * z[3] + m * (1 - a - z[5])^8 * z[4]
    bfun(z) = 1.22 * 10^11 / (1.22 * 10^11 + nfun(z))
    objfun(z) = -(
        0.42 * z[5] * w[3] * (1 - (1 - a - 0.42 * z[5])^8) / (a + 0.42 * z[5]) * z[3] +
        z[5] * w[4] * (1 - (1 - a - z[5])^8) / (a + z[5]) * z[4]
    )

    model = Model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, z[1:5] >= 0)
    set_lower_bound.(z[1:4], 10^9)
    set_upper_bound(z[5], 1 - a)
    @constraint(model, z[1] - bfun(z) * nfun(z) == 0)
    @constraint(model, z[2] - (1 - a)^12 * z[1] == 0)
    @constraint(model, z[3] - (1 - a)^12 * z[2] == 0)
    @constraint(model, z[4] - (1 - a - 0.42 * z[5])^8 * (1 - a)^4 * z[3] == 0)
    @objective(model, Min, objfun(z))
    Random.seed!(1)
    set_start_value.(z, 1000 .* rand(5))
    optimize!(model)
    println("termination_status = ", termination_status(model))
    println("objective_value = ", objective_value(model))
    println("最优解：", round.(value.(z), digits = 4))
    println("目标函数的最优值：", round(objective_value(model), digits = 4))
end

# ╔═╡ Cell order:
# ╟─cbd41d60-f972-11f1-895e-af9d27e76218
# ╠═cbd41d60-f972-11f1-adf5-1bb2a97e4b9d
# ╟─cbd41d60-f972-11f1-b1c5-a7a9ec9b2f6e
# ╠═cbd41d60-f972-11f1-88a0-654640eee8c0
# ╟─cbd41d60-f972-11f1-928e-7fb3940dd007
# ╠═cbd41d60-f972-11f1-afab-ebb5178eb90c
# ╟─cbd41d60-f972-11f1-95df-2f48bbfc43ea
# ╠═cbd41d60-f972-11f1-bb9c-dd748f1d1e62
# ╟─cbd41d60-f972-11f1-aa36-116d5745b53a
# ╠═cbd41d60-f972-11f1-a313-ab65250429d7
# ╟─cbd41d60-f972-11f1-a1fd-2d9d523714dd
# ╠═cbd41d60-f972-11f1-93f4-19b8676bc6ec
# ╟─cbd41d60-f972-11f1-8a31-1951f8b10ddd
# ╠═cbd41d60-f972-11f1-9360-194e1be80b60
# ╟─cbd41d60-f972-11f1-b167-856b73357a7b
# ╠═cbd41d60-f972-11f1-8f28-614dd2a5af5b
# ╟─cbd41d60-f972-11f1-b4df-af1c84b0be8f
# ╠═cbd41d60-f972-11f1-a30c-4b1bbe02a932
# ╟─cbd41d60-f972-11f1-aaeb-55a2ed6c2b18
# ╠═cbd41d60-f972-11f1-a036-099b337a49b0
# ╟─cbd41d60-f972-11f1-a7a3-67f4dc4a821f
# ╠═cbd41d60-f972-11f1-83e4-8ffbe60611e6
# ╟─cbd41d60-f972-11f1-9bbd-03209dfd1c39
# ╠═cbd41d60-f972-11f1-ac74-dfdb9554d249
# ╟─cbd41d60-f972-11f1-b1cc-09b224f433b6
# ╠═cbd41d60-f972-11f1-9dde-c9aa3979c48a
# ╟─cbd41d60-f972-11f1-8466-67369bffe375
# ╠═cbd41d60-f972-11f1-b420-5bee2e15c653

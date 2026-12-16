### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd3a82e-f972-11f1-bb86-1fc717402ee6
md"""
## 依赖导入

本例集合覆盖插值与拟合两大类的数值实现：一维插值（Vandermonde 行列式与拉格朗日多项式、分段线性、三次样条、样条积分）、二维插值（网格插值、散点插值）、曲线拟合（最小二乘公式、伪逆、非线性最小二乘）以及用 `JuMP` + `Ipopt` 求解带约束的最小二乘。统一使用 `Dierckx`（样条）、`LsqFit`（非线性最小二乘）、`CairoMakie`（绘图）、`JuMP`/`Ipopt`（约束优化）、`LinearAlgebra`、`Statistics`、`Random` 与 `DelimitedFiles`。
"""

# ╔═╡ cbd3a82e-f972-11f1-a160-69f1beb920f2
begin
    using Dierckx
    using LsqFit
    using JuMP, Ipopt
    using CairoMakie
    using LinearAlgebra, Statistics, Random, DelimitedFiles

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    # ---------------- 多项式工具 ----------------
    pyfloat(x) = float(x)

    # Vandermonde 矩阵（列按降幂排列）
    vander(x, n) = [pyfloat(x[i])^(n - j) for i in eachindex(x), j in 1:n]

    # 多项式求值（p 系数从高次到低次）
    function polyval(p, x)
        y = zero(promote_type(eltype(p), typeof(pyfloat(x))))
        for c in p
            y = y * x + c
        end
        return y
    end
    polyval(p, x::AbstractArray) = map(xi -> polyval(p, xi), x)

    # 最小二乘多项式拟合（返回高次到低次系数）
    polyfit(x, y, deg) = vander(collect(float.(x)), deg + 1) \ collect(float.(y))

    function polymul(a, b)
        c = zeros(length(a) + length(b) - 1)
        for i in eachindex(a), j in eachindex(b)
            c[i + j - 1] += a[i] * b[j]
        end
        return c
    end

    # 拉格朗日插值多项式系数（逐项构造基函数，数值上比 Vandermonde 求逆更稳定）
    function lagrange_fit(x, y)
        xv = collect(float.(x))
        yv = collect(float.(y))
        n = length(xv)
        c = zeros(n)
        for i in 1:n
            poly = [1.0]
            denom = 1.0
            for j in 1:n
                j == i && continue
                poly = polymul(poly, [-xv[j], 1.0])
                denom *= (xv[i] - xv[j])
            end
            c .+= yv[i] ./ denom .* poly
        end
        return reverse(c)
    end

    # ---------------- 数值积分与差分 ----------------
    trapz(y, x) = sum((y[i] + y[i + 1]) / 2 * (x[i + 1] - x[i]) for i in firstindex(x):lastindex(x)-1)

    # 与 numpy.gradient(y, x) 一致的（非均匀）一阶中心差商
    function ngradient(y, x)
        n = length(y)
        g = zeros(n)
        g[1] = (y[2] - y[1]) / (x[2] - x[1])
        g[n] = (y[n] - y[n - 1]) / (x[n] - x[n - 1])
        for i in 2:n-1
            h1 = x[i] - x[i - 1]
            h2 = x[i + 1] - x[i]
            a = -h2 / (h1 * (h1 + h2))
            b = (h2 - h1) / (h1 * h2)
            c = h1 / (h2 * (h1 + h2))
            g[i] = a * y[i - 1] + b * y[i] + c * y[i + 1]
        end
        return g
    end

    # 按行展平（等价于 numpy 的 C 顺序 flatten）
    flat(A::AbstractMatrix) = vec(permutedims(A))

    # ---------------- 插值工具 ----------------
    # 分段线性插值
    function interp1_linear(x0, y0, xq)
        n = length(x0)
        out = zeros(length(xq))
        for (k, xx) in enumerate(xq)
            i = clamp(searchsortedlast(x0, xx), 1, n - 1)
            tt = (xx - x0[i]) / (x0[i + 1] - x0[i])
            out[k] = y0[i] + tt * (y0[i + 1] - y0[i])
        end
        return out
    end

    # 双线性网格插值：z[j, i] 对应 (x[i], y[j])，返回矩阵 (length(yq), length(xq))
    function interp2_linear(x, y, z::AbstractMatrix, xq, yq)
        if y[1] > y[end]
            return interp2_linear(x, reverse(y), z[end:-1:1, :], xq, yq)
        end
        nx = length(x)
        ny = length(y)
        out = zeros(length(yq), length(xq))
        for (jj, yy) in enumerate(yq)
            j = clamp(searchsortedlast(y, yy), 1, ny - 1)
            ty = (yy - y[j]) / (y[j + 1] - y[j])
            for (ii, xx) in enumerate(xq)
                i = clamp(searchsortedlast(x, xx), 1, nx - 1)
                tx = (xx - x[i]) / (x[i + 1] - x[i])
                out[jj, ii] = (1 - tx) * (1 - ty) * z[j, i] + tx * (1 - ty) * z[j, i + 1] +
                              (1 - tx) * ty * z[j + 1, i] + tx * ty * z[j + 1, i + 1]
            end
        end
        return out
    end

    # 双三次样条网格插值（沿两坐标方向张量积三次样条）
    function interp2_cubic(x, y, z::AbstractMatrix, xq, yq)
        if y[1] > y[end]
            return interp2_cubic(x, reverse(y), z[end:-1:1, :], xq, yq)
        end
        xv = collect(float.(x))
        yv = collect(float.(y))
        ny = length(yv)
        tmp = zeros(ny, length(xq))
        for j in 1:ny
            sp = Spline1D(xv, collect(float.(z[j, :])); k = 3, s = 0)
            tmp[j, :] = evaluate(sp, xq)
        end
        out = zeros(length(yq), length(xq))
        for i in eachindex(xq)
            sp = Spline1D(yv, tmp[:, i]; k = 3, s = 0)
            out[:, i] = evaluate(sp, yq)
        end
        return out
    end

    # 散点插值：薄板样条径向基函数（对应 griddata 的 smooth/cubic 插值）
    function rbf_interp(xy::AbstractMatrix, z, xq, yq)
        n = length(z)
        phi(r2) = r2 == 0 ? 0.0 : 0.5 * r2 * log(r2)
        K = zeros(n, n)
        for i in 1:n, j in 1:n
            K[i, j] = phi((xy[1, i] - xy[1, j])^2 + (xy[2, i] - xy[2, j])^2)
        end
        P = hcat(ones(n), xy[1, :], xy[2, :])
        M = [K P; P' zeros(3, 3)]
        sol = M \ vcat(collect(float.(z)), zeros(3))
        w = sol[1:n]
        a0 = sol[n+1:end]
        out = zeros(length(yq), length(xq))
        for j in eachindex(yq), i in eachindex(xq)
            v = a0[1] + a0[2] * xq[i] + a0[3] * yq[j]
            for k in 1:n
                v += w[k] * phi((xq[i] - xy[1, k])^2 + (yq[j] - xy[2, k])^2)
            end
            out[j, i] = v
        end
        return out
    end

    # 散点插值：最近邻（对应 griddata 的 nearest）
    function nearest_interp(xy::AbstractMatrix, z, xq, yq)
        out = zeros(length(yq), length(xq))
        for j in eachindex(yq), i in eachindex(xq)
            best = Inf
            val = float(z[1])
            for k in eachindex(z)
                d = (xq[i] - xy[1, k])^2 + (yq[j] - xy[2, k])^2
                if d < best
                    best = d
                    val = z[k]
                end
            end
            out[j, i] = val
        end
        return out
    end
end

# ╔═╡ cbd3a82e-f972-11f1-8633-692c5fac1a66
md"""
## 全局绘图配置

设置全局字号 16 并指定中文字体，保证后续各图的中文标题与标签正常显示。
"""

# ╔═╡ cbd3a82e-f972-11f1-af04-2d92b60da42e
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize = 16, fonts = (; regular = cjk, bold = cjk))
    nothing
end

# ╔═╡ cbd3a82e-f972-11f1-b62e-bdf1f3fab2c2
md"""
## 5.1  Vandermonde 矩阵的多项式插值

给定 6 个数据点 $x=1,\dots,6$ 与对应值 [16,18,21,17,15,12]：用 Vandermonde 矩阵 `A`（列按降幂排列）解 $Ap=y_0$ 得插值多项式从高次幂到低次幂的系数 p，打印 4 位小数；`polyval(p, [1.5, 2.6])` 计算多项式在两点处的预测函数值。图中以散点标出已知数据点，并在 `range(1, 6, length=100)` 的加密节点上叠加插值曲线（源程序 ex7_1.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-af5f-03fe6e4b1110
let
    x0 = collect(1.0:6.0)
    y0 = [16.0, 18, 21, 17, 15, 12]
    A = vander(x0, 6)
    p = A \ y0
    println("从高次幂到低次幂的系数为：", round.(p, digits=4))
    yh = polyval(p, [1.5, 2.6])
    println("预测值为：", round.(yh, digits=4))
    fig = Figure(size = (600, 400))
    ax = Axis(fig[1, 1])
    scatter!(ax, x0, y0)
    xt = collect(range(1, 6, length=100))
    lines!(ax, xt, polyval(p, xt))
    fig
end

# ╔═╡ cbd3a82e-f972-11f1-afa2-412e3c441ea9
md"""
## 5.2  拉格朗日插值多项式的系数

对同样 6 个数据点，用拉格朗日基函数逐项相乘构造过全部数据点的插值多项式系数（从高次幂到低次幂），打印系数并用 `polyval` 计算 $x=1.5,\;2.6$ 处的预测函数值，结果与 5.1 的 Vandermonde 解法一致（源程序 ex7_2.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-a274-6f3fb385d77b
let
    x0 = collect(1.0:6.0)
    y0 = [16.0, 18, 21, 17, 15, 12]
    p = lagrange_fit(x0, y0)
    println("从高次幂到低次幂的系数为：", round.(p, digits=4))
    yh = polyval(p, [1.5, 2.6])
    println("预测值为：", round.(yh, digits=4))
end

# ╔═╡ cbd3a82e-f972-11f1-b115-ad65c8f61ae5
md"""
## 5.3  等距拉格朗日插值与 Runge 现象

对 Runge 函数 $f(x)=\frac{1}{1+x^2}$，在 $[-5,5]$ 的等距节点 `range(-5, 5, length=n+1)` 上分别作 $n=6,8,10$ 的拉格朗日插值：`fun(n)` 返回 $n$ 次插值多项式的系数。分别绘制三条插值曲线（线型对应 `--*`、`-.`、`-p`）并叠加真实曲线 $1/(1+x^2)$，演示等距高次插值在区间端部附近显著偏离真函数的 Runge 现象（源程序 ex7_3.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-9d48-0b258d8db5d7
let
    yx(x) = 1 ./ (1 .+ x .^ 2)
    fun(n) = (x = collect(range(-5, 5, length = n + 1)); lagrange_fit(x, yx(x)))
    x0 = collect(range(-5, 5, length=100))
    N = [6, 8, 10]
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1])
    for (k, n) in enumerate(N)
        p = fun(n)
        yy = polyval(p, x0)
        if k == 1
            lines!(ax, x0, yy; linestyle = :dash, color = :blue, label = "n=6")
            scatter!(ax, x0, yy; marker = :star5, color = :blue, markersize = 6)
        elseif k == 2
            lines!(ax, x0, yy; linestyle = :dashdot, color = :orange, label = "n=8")
        else
            lines!(ax, x0, yy; linestyle = :solid, color = :green, label = "n=10")
            scatter!(ax, x0, yy; marker = :pentagon, color = :green, markersize = 6)
        end
    end
    lines!(ax, x0, yx(x0); color = :red, label = "1/(1+x^2)")
    axislegend(ax; position = :rt)
    fig
end

# ╔═╡ cbd3a82e-f972-11f1-b546-2db213d806e5
md"""
## 5.4  一维三种插值方法的比较

读取 `data/7_4.txt`（第 1 行横坐标 x0、第 2 行纵坐标 y0），在 `range(0, 15, length=151)` 上做三种插值：分段线性插值、拉格朗日多项式插值、三次样条插值（`Spline1D`）。对三次样条结果以差分商 `dy/dx` 的首个分量作为 $x=0$ 处斜率的数值解 dyx0；在尾段 `y3[131:]` 中找最小值 ymin 及其对应横坐标列表 xmin，三者均打印。最后并排三个子图分别绘制三种插值曲线，标题依次为“分段线性插值”“Lagrange 插值”“三次样条插值”（源程序 ex7_4.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-b935-09b0f35121c5
let
    a = Float64.(readdlm(datapath("7_4.txt")))
    x0 = a[1, :]
    y0 = a[2, :]
    x = collect(range(0, 15, length=151))
    y1 = interp1_linear(x0, y0, x)
    p2 = lagrange_fit(x0, y0)
    y2 = polyval(p2, x)
    sp3 = Spline1D(x0, y0; k = 3, s = 0)
    y3 = evaluate(sp3, x)
    dx = diff(x)
    dy = diff(y3)
    dyx = dy ./ dx
    dyx0 = dyx[1]
    xt = x[131:end]
    yt = y3[131:end]
    ymin = minimum(yt)
    xmin = xt[yt .== ymin]
    println("x=0 处斜率的数值解为：", dyx0)
    println("xmin=", xmin)
    println("ymin=", ymin)
    fig = Figure(size = (1100, 340))
    ax1 = Axis(fig[1, 1]; title = "分段线性插值")
    ax2 = Axis(fig[1, 2]; title = "Lagrange 插值")
    ax3 = Axis(fig[1, 3]; title = "三次样条插值")
    lines!(ax1, x, y1)
    lines!(ax2, x, y2)
    lines!(ax3, x, y3)
    fig
end

# ╔═╡ cbd3a82e-f972-11f1-b04f-c185a8690779
md"""
## 5.5  三次样条的定积分（两种方法）

给定 4 对数据 (t0, v0)。第 1 种方法：用 `Spline1D` 构造三次样条函数，打印其 B 样条系数 `get_coeffs`，并调用 `integrate(0.15, 0.18)` 求样条函数在区间上的定积分；第 2 种方法：在 $[0.15,0.18]$ 的 200 个等距节点上对样条求值后用 `trapz` 作梯形数值积分。打印两种方法的积分值（源程序 ex7_5.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-a4ca-b3d1b5ab38b2
let
    t0 = collect(range(0.15, 0.18, length=4))
    v0 = [3.5, 1.5, 2.5, 2.8]
    sp1 = Spline1D(t0, v0; k = 3, s = 0)
    println(get_coeffs(sp1))
    println("第 1 种方法的积分值：", Dierckx.integrate(sp1, 0.15, 0.18))
    sp2 = Spline1D(t0, v0; k = 3, s = 0)
    tn = collect(range(0.15, 0.18, length=200))
    vn = evaluate(sp2, tn)
    I2 = trapz(vn, tn)
    println("第 2 种方法的积分值：", I2)
end

# ╔═╡ cbd3a82e-f972-11f1-8d3b-19be944bc0ec
md"""
## 5.6  地块边界曲线的周长与面积（方法一：样条插值）

读取 `data/7_6.txt`，每 3 个数一组：按行取 `a[1:3:end, :]`、`a[2:3:end, :]`、`a[3:3:end, :]` 并展平，分别得到横坐标 x0、下边界纵坐标 y1、上边界纵坐标 y2（展平后以 `*-`、`.-` 描点绘图）。对两个边界分别用 `Spline1D`（默认平滑参数取临界值 `s=length(x0)`，与 `UnivariateSpline` 默认一致）作三次样条 f1/f2，`derivative` 求导函数，在 1000 个密集节点 x 上对弧长元素 $\sqrt{1+y'^2}$（两边界相加）与高度差 $f_2-f_1$ 分别作 `trapz` 积分得周长与面积；按水平方向 18 对应实际 40 换算（周长乘 $40/18$、面积乘 $1600/18^2$），打印周长 L、面积 S（round 4 位）及 S 相对 41288 的相对误差 delta（源程序 ex7_6_1.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-b4ed-173e9cc1de09
let
    a = Float64.(readdlm(datapath("7_6.txt")))
    x0 = flat(a[1:3:end, :])
    y1 = flat(a[2:3:end, :])
    y2 = flat(a[3:3:end, :])
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1])
    lines!(ax, x0, y1; color = :blue)
    scatter!(ax, x0, y1; marker = :star5, color = :blue)
    lines!(ax, x0, y2; color = :orange)
    scatter!(ax, x0, y2; marker = :circle, color = :orange)
    f1 = Spline1D(x0, y1; k = 3, s = length(x0))
    f2 = Spline1D(x0, y2; k = 3, s = length(x0))
    x = collect(range(x0[1], x0[end], length=1000))
    d10 = Dierckx.derivative(f1, x)
    d20 = Dierckx.derivative(f2, x)
    L = trapz(sqrt.(1 .+ d10 .^ 2) .+ sqrt.(1 .+ d20 .^ 2), x)
    L = L / 18 * 40
    println("周长 L=", round(L, digits=4))
    S = trapz(evaluate(f2, x) .- evaluate(f1, x), x)
    S = S / 18^2 * 1600
    println("面积 S=", round(S, digits=4))
    delta = (S - 41288) / 41288
    println("相对误差 delta=", round(delta, digits=4))
    fig
end

# ╔═╡ cbd3a82e-f972-11f1-bd7c-eb67bb8097a3
md"""
方法二（源程序 ex7_6_2.py）：同样的数据（x0、下边界 y1、上边界 y2 按每 3 个数一组取出并展平），不构造样条——直接用 `ngradient(y1, x0)`、`ngradient(y2, x0)` 以中心差商近似两边界导数，代入弧长元素 $\sqrt{1+y'^2}$ 后对 x0 作 `trapz` 积分得周长，面积直接对 $y_2-y_1$ 积分；$40/18$、$1600/18^2$ 的换算系数与打印输出同方法一。
"""

# ╔═╡ cbd3a82e-f972-11f1-9038-552335088e23
let
    a = Float64.(readdlm(datapath("7_6.txt")))
    x0 = flat(a[1:3:end, :])
    y1 = flat(a[2:3:end, :])
    y2 = flat(a[3:3:end, :])
    L = trapz(sqrt.(1 .+ ngradient(y1, x0) .^ 2) .+ sqrt.(1 .+ ngradient(y2, x0) .^ 2), x0)
    L = L / 18 * 40
    println("周长 L=", round(L, digits=4))
    S = trapz(y2 .- y1, x0)
    S = S / 18^2 * 1600
    println("面积 S=", round(S, digits=4))
    delta = (S - 41288) / 41288
    println("相对误差 delta=", round(delta, digits=4))
end

# ╔═╡ cbd3a82e-f972-11f1-922e-a5d7b32ef058
md"""
## 5.7  高程网格的双线性插值与曲面面积

`data/7_7.txt` 读入高程矩阵 z（列对应 $x=0,100,\dots,1400$，行对应 $y=1200,1100,\dots,0$），作双线性网格插值，在加密网格 xn（141 点）、yn（121 点）上计算插值点的函数值 zn。对每个网格小方格用对角线 p1–p3 分成两个三角形：`norm` 计算三边长，Heron 公式 $\sqrt{L(L-a)(L-b)(L-c)}$ 求两个三角形面积并累加为曲面总面积 s（打印）。左子图 `contour` 等高线并加标签，右子图用 `Axis3` + `surface!` 绘制地形曲面（viridis 色图）（源程序 ex7_7.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-8672-397b85bae1d5
let
    z = Float64.(readdlm(datapath("7_7.txt")))
    x = collect(0.0:100.0:1400)
    y = collect(1200.0:-100.0:0)
    xn = collect(range(0, 1400, length=141))
    yn = collect(range(0, 1200, length=121))
    zn = interp2_linear(x, y, z, xn, yn)
    m = length(xn)
    n = length(yn)
    s = 0.0
    for i in 1:m-1, j in 1:n-1
        p1 = [xn[i], yn[j], zn[j, i]]
        p2 = [xn[i + 1], yn[j], zn[j, i + 1]]
        p3 = [xn[i + 1], yn[j + 1], zn[j + 1, i + 1]]
        p4 = [xn[i], yn[j + 1], zn[j + 1, i]]
        p12 = norm(p1 - p2)
        p23 = norm(p3 - p2)
        p13 = norm(p3 - p1)
        p14 = norm(p4 - p1)
        p34 = norm(p4 - p3)
        L1 = (p12 + p23 + p13) / 2
        s1 = sqrt(L1 * (L1 - p12) * (L1 - p23) * (L1 - p13))
        L2 = (p13 + p14 + p34) / 2
        s2 = sqrt(L2 * (L2 - p13) * (L2 - p14) * (L2 - p34))
        s = s + s1 + s2
    end
    println("区域的面积为：", s)
    fig = Figure(size = (1000, 420))
    ax1 = Axis(fig[1, 1]; xlabel = "x", ylabel = "y")
    contour!(ax1, xn, yn, permutedims(zn); labels = true)
    ax2 = Axis3(fig[1, 2]; xlabel = "x", ylabel = "y", zlabel = "z")
    surface!(ax2, xn, yn, permutedims(zn); colormap = :viridis)
    fig
end

# ╔═╡ cbd3a82e-f972-11f1-b12a-c1645ed7b598
md"""
## 5.8  双三次样条插值求最大高程

读入 `data/7_8.txt` 的 4×5 高程矩阵 z0，对应节点 x0=range(100, 500, length=5)、y0=range(100, 400, length=4)，作双三次样条插值（张量积三次样条），在加密网格 xn（41 点）、yn（31 点）上求插值函数值 zn。`maximum(zn)` 得矩阵元素最大值 zm，`argmax` 定位行列下标，打印对应的 $x=x_n[i_x]$、$y=y_n[i_y]$ 与最大高程（round 4 位）（源程序 ex7_8.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-b461-77e1cf4adbb3
let
    z0 = Float64.(readdlm(datapath("7_8.txt")))
    x0 = collect(range(100, 500, length=5))
    y0 = collect(range(100, 400, length=4))
    xn = collect(range(100, 500, length=41))
    yn = collect(range(100, 400, length=31))
    zn = interp2_cubic(x0, y0, z0, xn, yn)
    zm = maximum(zn)
    iy, ix = Tuple(argmax(zn))
    println("x=", xn[ix])
    println("y=", yn[iy])
    println("最大高程为：", round(zm, digits=4))
end

# ╔═╡ cbd3a82e-f972-11f1-be50-89808e6029c1
md"""
## 5.9  散点数据的插值与曲面绘制

读入 `data/7_9.txt`：第 1 行 x、第 2 行 y、第 3 行取负后的 z。在 x、y 各自 min–max 范围的 100×100 网格节点上分别作薄板样条径向基插值（对应 `griddata` 的 `cubic` 插值）得 zn1、最近邻插值得 zn2，并把 zn1 中的 NaN 用 zn2 对应值替换掉。左子图用 `Axis3` 绘制曲面（viridis），右子图 `contour` 等高线加标签，图保存为 `data/7_9.png`（源程序 ex7_9.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-bf70-05180a9fd284
let
    a = Float64.(readdlm(datapath("7_9.txt")))
    x = a[1, :]
    y = a[2, :]
    z = -a[3, :]
    xy = vcat(x', y')
    xn = collect(range(minimum(x), maximum(x), length=100))
    yn = collect(range(minimum(y), maximum(y), length=100))
    zn1 = rbf_interp(xy, z, xn, yn)
    zn2 = nearest_interp(xy, z, xn, yn)
    for k in eachindex(zn1)
        isnan(zn1[k]) && (zn1[k] = zn2[k])
    end
    fig = Figure(size = (1000, 420))
    ax1 = Axis3(fig[1, 1]; xlabel = "x", ylabel = "y", zlabel = "z")
    surface!(ax1, xn, yn, permutedims(zn1); colormap = :viridis)
    ax2 = Axis(fig[1, 2])
    contour!(ax2, xn, yn, permutedims(zn1); labels = true)
    save(datapath("7_9.png"), fig; px_per_unit = 4)
    fig
end

# ╔═╡ cbd3a82e-f972-11f1-b8b6-b9c9cd6cb9be
md"""
## 5.10  线性最小二乘拟合的两种解法

$t=0,\dots,7$ 与降温数据 y。第 1 种：回归公式 $a_1=\sum(t-\bar t)(y-\bar y)/\sum(t-\bar t)^2$、$b_1=\bar y-a_1\bar t$；第 2 种：设计矩阵 `A = hcat(t, ones(length(t)))`，`pinv(A) * y` 伪逆解法向量。分别打印两种方法的拟合系数（源程序 ex7_10.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-a996-b18e19872dd9
let
    t = collect(0.0:7.0)
    y = [27.0, 26.8, 26.5, 26.3, 26.1, 25.7, 25.3, 24.8]
    tb = mean(t)
    yb = mean(y)
    a1 = sum((t .- tb) .* (y .- yb)) / sum((t .- tb) .^ 2)
    b1 = yb - a1 * tb
    println("拟合的多项式系数：", [a1, b1])
    A = hcat(t, ones(length(t)))
    p = pinv(A) * y
    println("拟合的多项式系数：", p)
end

# ╔═╡ cbd3a82e-f972-11f1-95d0-61c3e97403a3
md"""
## 5.11  五点拟合二次隐式曲线

读 `data/7_11.txt`（5 个点的 x、y 两行），代入二次方程 $c_0x^2+c_1xy+c_2y^2+c_3x+c_4y+1=0$：按列拼接 [x², xy, y², x, y] 得 5×5 系数矩阵 A，常数项 b 为 -1 向量，解线性方程组得拟合参数 c（round 4 位打印）。在 x∈[3,8]、y∈[-1,5] 的网格上计算 $f(x,y)=c_0x^2+c_1xy+c_2y^2+c_3x+c_4y$，绘制高度为 -1 的等高线，即过这五点的二次曲线（源程序 ex7_11.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-869d-d3ae81e64dbe
let
    a = Float64.(readdlm(datapath("7_11.txt")))
    x = a[1, :]
    y = a[2, :]
    A = hcat(x .^ 2, x .* y, y .^ 2, x, y)
    b = -ones(5)
    c = A \ b
    println("拟合的系数为：\n", round.(c, digits=4))
    f(x, y) = c[1] * x^2 + c[2] * x * y + c[3] * y^2 + c[4] * x + c[5] * y
    xg = collect(range(3, 8, length=100))
    yg = collect(range(-1, 5, length=100))
    zg = [f(xx, yy) for yy in yg, xx in xg]
    fig = Figure(size = (600, 400))
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "y")
    contour!(ax, xg, yg, permutedims(zg); levels = [-1.0])
    fig
end

# ╔═╡ cbd3a82e-f972-11f1-b9e5-1fc49d2e506e
md"""
## 5.12  约束最小二乘拟合（指数加对数模型）

读 `data/7_12.txt`（第 1 行 x、第 2 行 y），拟合 $y=ae^{x}+b\ln x$：决策变量 `t[1:2] >= 0`（t[1]=a、t[2]=b，带正性约束），设计矩阵 `C = hcat(exp.(x0), log.(x0))`，目标最小化残差平方和 $\|Ct-y_0\|^2$，约束 `sum(t) <= 1`，用 `JuMP` + `Ipopt` 求解并打印最优解（源程序 ex7_12.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-ba5a-0f039824a5cc
let
    a = Float64.(readdlm(datapath("7_12.txt")))
    x0 = a[1, :]
    y0 = a[2, :]
    C = hcat(exp.(x0), log.(x0))
    model = Model(Ipopt.Optimizer)
    set_silent(model)
    @variable(model, t[1:2] >= 0)
    @objective(model, Min, sum((C[i, 1] * t[1] + C[i, 2] * t[2] - y0[i])^2 for i in eachindex(x0)))
    @constraint(model, sum(t) <= 1)
    optimize!(model)
    println("最优解为：\n", value.(t))
end

# ╔═╡ cbd3a82e-f972-11f1-90a8-45ba8bf2138c
md"""
## 5.13  指数模型线性化（取对数后多项式拟合）

读 `data/7_13.txt` 第 1 行 t、第 2 行 y。对模型 $y=ke^{mt}$ 两边取对数化为线性关系，`polyfit(t, log.(y), 1)` 拟合一次多项式：斜率 p[1] 即 m、$k=e^{p[2]}$，分别打印多项式系数与 round 4 位后的 m、k（源程序 ex7_13.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-9be0-95a17027c518
let
    a = Float64.(readdlm(datapath("7_13.txt")))
    t = a[1, :]
    y = log.(a[2, :])
    p = polyfit(t, y, 1)
    println("多项式的系数为：", p)
    println("m=", round(p[1], digits=4))
    println("k=", round(exp(p[2]), digits=4))
end

# ╔═╡ cbd3a82e-f972-11f1-a227-918bd2058097
md"""
## 5.14  非线性最小二乘直接拟合指数模型

同一组数据（`data/7_13.txt` 的 t0、y0），写模型函数 $y(t;k,m)=ke^{mt}$，用 `LsqFit.curve_fit` 直接做非线性最小二乘（与 5.13 的线性化途径互为对照），打印 round 4 位的拟合参数 p，并用拟合结果预测 t=5、8 处的函数值（源程序 ex7_14.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-a94c-cd02339f5e42
let
    a = Float64.(readdlm(datapath("7_13.txt")))
    t0 = a[1, :]
    y0 = a[2, :]
    ymod(t, p) = p[1] .* exp.(p[2] .* t)
    fit = curve_fit(ymod, t0, y0, [1.0, 1.0])
    p = fit.param
    println("拟合的参数为：", round.(p, digits=4))
    yh = ymod([5.0, 8.0], p)
    println("预测值为：", round.(yh, digits=4))
end

# ╔═╡ cbd3a82e-f972-11f1-9f7e-59e6e22d037e
md"""
## 5.15  拟合双变量模型

给定自变量两行组成的 xy0（2×8）与观测向量 z0（长 8），模型 $z=a e^{t_1}+c t_2^{2}$，用 `curve_fit` 拟合后打印 a、b、c 的拟合值（源程序 ex7_15.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-a759-4708390f4599
let
    xy0 = [6 2 6 7 4 2 5 9; 4 9 5 3 8 5 8 2]
    z0 = [5.0, 2, 1, 9, 7, 4, 3, 3]
    zmod(t, p) = p[1] .* exp.(p[2] .* t[1, :]) .+ p[3] .* t[2, :] .^ 2
    fit = curve_fit(zmod, xy0, z0, [1.0, 1.0, 1.0])
    println("a，b，c 的拟合值为：", fit.param)
end

# ╔═╡ cbd3a82e-f972-11f1-8ca8-798b0e4c88c0
md"""
## 5.16  二维高斯曲面拟合（三种非线性最小二乘方法）

`Random.seed!(1)` 保证随机数可复现。在 x∈[-6,6]（m=200）、y∈[-8,8]（n=300）的网格上取无噪声函数值 $z=e^{-((x-m_1)^2+(y-m_2)^2)/(2s^2)}$（真参数 m1=1、m2=4、s=6），展平为散点 xy 并加 0.2 倍标准正态噪声得 zr。方法一：`curve_fit` 直接拟合三个参数并打印，按拟合参数计算曲面后用 `Axis3` + `surface!` 绘制（rainbow 色图），图保存为 `data/7_15.png`。方法二、三：以随机正初值出发，对残差函数分别用 `LsqFit.lmfit` 的两种调用方式迭代并打印结果 p2、p3（源程序 ex7_16.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-9b3f-2311cb94fb87
let
    Random.seed!(1)
    m = 200
    n = 300
    x = collect(range(-6, 6, length=m))
    y = collect(range(-8, 8, length=n))
    x2 = [xi for yi in y, xi in x]
    y2 = [yi for yi in y, xi in x]
    x3 = flat(x2)
    y3 = flat(y2)
    xy = vcat(x3', y3')   # 2×60000
    zxy(t, p) = exp.(-((t[1, :] .- p[1]) .^ 2 .+ (t[2, :] .- p[2]) .^ 2) ./ (2 * p[3]^2))
    z = zxy(xy, [1.0, 4.0, 6.0])
    zr = z .+ 0.2 .* randn(length(z))
    fit1 = curve_fit(zxy, xy, zr, [1.0, 1.0, 1.0])
    p1 = fit1.param
    println("三个参数的拟合值分别为：", p1)
    zn2 = [exp(-((xx - p1[1])^2 + (yy - p1[2])^2) / (2 * p1[3]^2)) for yy in y, xx in x]
    fig = Figure(size = (600, 450))
    ax = Axis3(fig[1, 1]; xlabel = "x", ylabel = "y", zlabel = "z")
    surface!(ax, x, y, permutedims(zn2); colormap = :rainbow)

    fun(t, x, y) = exp.(-((x .- t[1]) .^ 2 .+ (y .- t[2]) .^ 2) ./ (2 * t[3]^2))
    resid(p) = fun(p, x3, y3) .- zr
    p0 = abs.(randn(3)) .+ 1.0
    fit2 = LsqFit.lmfit(resid, p0, Float64[])
    println("p2:", fit2.param)
    fit3 = LsqFit.lmfit(resid, p0, Float64[])
    println("p3:", fit3.param)
    save(datapath("7_15.png"), fig; px_per_unit = 4)
    fig
end

# ╔═╡ cbd3a82e-f972-11f1-9681-83e7b78c775e
md"""
## 5.17  含未知分段点的分段线性拟合

13 对 (x0, y0) 数据，模型在分界点 k 两侧分别为 $a+bx$（$x<k$）与 $c+dx$（$x\geq k$），用布尔因子 `(x .< k)`、`(x .>= k)` 拼接成单一函数。`curve_fit` 带上下界：前 4 个参数上下界为 $\mp\infty$，k 限定在 $[\min(x_0), \max(x_0)]$，打印拟合参数；在 `range(x0.min(), x0.max(), 100)` 上画已知数据的星形散点与拟合函数曲线，图例为 data/fitted（源程序 ex7_17.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-a93c-a55884f3d6ad
let
    x0 = [0.81, 0.91, 0.13, 0.91, 0.63, 0.098, 0.28, 0.55, 0.96, 0.96, 0.16, 0.97, 0.96]
    y0 = [0.17, 0.12, 0.16, 0.0035, 0.37, 0.082, 0.34, 0.56, 0.15, -0.046, 0.17, -0.091, -0.071]
    ymod(x, p) = (p[1] .+ p[2] .* x) .* (x .< p[5]) .+ (p[3] .+ p[4] .* x) .* (x .>= p[5])
    LB = vcat(fill(-Inf, 4), minimum(x0))
    UB = vcat(fill(Inf, 4), maximum(x0))
    p0 = [0.0, 1.0, 1.0, -1.0, 0.5 * (minimum(x0) + maximum(x0))]
    fit = curve_fit(ymod, x0, y0, p0; lower = LB, upper = UB)
    p = fit.param
    println("拟合参数为:", p)
    x = collect(range(minimum(x0), maximum(x0), length=100))
    fig = Figure(size = (600, 400))
    ax = Axis(fig[1, 1])
    scatter!(ax, x0, y0; marker = :star5, label = "data")
    lines!(ax, x, ymod(x, p); label = "fitted")
    axislegend(ax)
    fig
end

# ╔═╡ cbd3a82e-f972-11f1-b3b5-5775fbeb586b
md"""
## 5.19  三次样条求总排沙量与两阶段多项式拟合

读 `data/7_19.txt`（相邻两行分别为水流量与含沙量），按行取 `a[1:2:end, :]`、`a[2:2:end, :]` 展平成 liu 与 sha，乘积 y=sha·liu 为排沙量；时刻 $t=(12i-4)\cdot 3600$ 秒（i=1…24）。`Spline1D` 作三次样条插值，在 $[t_1, t_2]$ 取 10000 个节点后用 `trapz` 数值积分得总含沙量 TL（打印）。左右子图分别画第一阶段前 11 个点与第二阶段其余点的星形散点，x 轴标题“第一阶段”“第二阶段”。随后对两阶段分别 `polyfit` 拟合 1、2 次多项式，预测值 `polyval` 与观测的误差平方和除以自由度 $n-i$ 开方得剩余标准差 rmse，打印各次系数与 rmse 数组（源程序 ex7_19.py）。
"""

# ╔═╡ cbd3a82e-f972-11f1-9326-1bc8d8cef1c7
let
    a = Float64.(readdlm(datapath("7_19.txt")))
    liu = flat(a[1:2:end, :])
    sha = flat(a[2:2:end, :])
    y = sha .* liu
    i = collect(1:24)
    t = (12 .* i .- 4) .* 3600
    t1 = t[1]
    t2 = t[end]
    f = Spline1D(t, y; k = 3, s = 0)
    tt = collect(range(t1, t2, length=10000))
    TL = trapz(evaluate(f, tt), tt)
    println("总含沙量为：", TL)

    fig = Figure(size = (900, 380))
    ax1 = Axis(fig[1, 1]; xlabel = "第一阶段")
    ax2 = Axis(fig[1, 2]; xlabel = "第二阶段")
    scatter!(ax1, liu[1:11], y[1:11]; marker = :star5)
    scatter!(ax2, liu[12:end], y[12:end]; marker = :star5)

    rmse1 = zeros(2)
    rmse2 = zeros(2)
    for d in 1:2
        nh1 = polyfit(liu[1:11], y[1:11], d)
        println("第一阶段，", d, "次多项式系数:", nh1)
        yh1 = polyval(nh1, liu[1:11])
        cha1 = sum((y[1:11] .- yh1) .^ 2)
        rmse1[d] = sqrt(cha1 / (10 - d))
    end
    println("剩余标准差分别为：", rmse1)
    for d in 1:2
        nh2 = polyfit(liu[12:end], y[12:end], d)
        println("第二阶段，", d, "次多项式系数:", nh2)
        yh2 = polyval(nh2, liu[12:end])
        cha2 = sum((y[12:end] .- yh2) .^ 2)
        rmse2[d] = sqrt(cha2 / (12 - d))
    end
    println("剩余标准差分别为：", rmse2)
    fig
end

# ╔═╡ Cell order:
# ╟─cbd3a82e-f972-11f1-bb86-1fc717402ee6
# ╠═cbd3a82e-f972-11f1-a160-69f1beb920f2
# ╟─cbd3a82e-f972-11f1-8633-692c5fac1a66
# ╠═cbd3a82e-f972-11f1-af04-2d92b60da42e
# ╟─cbd3a82e-f972-11f1-b62e-bdf1f3fab2c2
# ╠═cbd3a82e-f972-11f1-af5f-03fe6e4b1110
# ╟─cbd3a82e-f972-11f1-afa2-412e3c441ea9
# ╠═cbd3a82e-f972-11f1-a274-6f3fb385d77b
# ╟─cbd3a82e-f972-11f1-b115-ad65c8f61ae5
# ╠═cbd3a82e-f972-11f1-9d48-0b258d8db5d7
# ╟─cbd3a82e-f972-11f1-b546-2db213d806e5
# ╠═cbd3a82e-f972-11f1-b935-09b0f35121c5
# ╟─cbd3a82e-f972-11f1-b04f-c185a8690779
# ╠═cbd3a82e-f972-11f1-a4ca-b3d1b5ab38b2
# ╟─cbd3a82e-f972-11f1-8d3b-19be944bc0ec
# ╠═cbd3a82e-f972-11f1-b4ed-173e9cc1de09
# ╟─cbd3a82e-f972-11f1-bd7c-eb67bb8097a3
# ╠═cbd3a82e-f972-11f1-9038-552335088e23
# ╟─cbd3a82e-f972-11f1-922e-a5d7b32ef058
# ╠═cbd3a82e-f972-11f1-8672-397b85bae1d5
# ╟─cbd3a82e-f972-11f1-b12a-c1645ed7b598
# ╠═cbd3a82e-f972-11f1-b461-77e1cf4adbb3
# ╟─cbd3a82e-f972-11f1-be50-89808e6029c1
# ╠═cbd3a82e-f972-11f1-bf70-05180a9fd284
# ╟─cbd3a82e-f972-11f1-b8b6-b9c9cd6cb9be
# ╠═cbd3a82e-f972-11f1-a996-b18e19872dd9
# ╟─cbd3a82e-f972-11f1-95d0-61c3e97403a3
# ╠═cbd3a82e-f972-11f1-869d-d3ae81e64dbe
# ╟─cbd3a82e-f972-11f1-b9e5-1fc49d2e506e
# ╠═cbd3a82e-f972-11f1-ba5a-0f039824a5cc
# ╟─cbd3a82e-f972-11f1-90a8-45ba8bf2138c
# ╠═cbd3a82e-f972-11f1-9be0-95a17027c518
# ╟─cbd3a82e-f972-11f1-a227-918bd2058097
# ╠═cbd3a82e-f972-11f1-a94c-cd02339f5e42
# ╟─cbd3a82e-f972-11f1-9f7e-59e6e22d037e
# ╠═cbd3a82e-f972-11f1-a759-4708390f4599
# ╟─cbd3a82e-f972-11f1-8ca8-798b0e4c88c0
# ╠═cbd3a82e-f972-11f1-9b3f-2311cb94fb87
# ╟─cbd3a82e-f972-11f1-9681-83e7b78c775e
# ╠═cbd3a82e-f972-11f1-a93c-a55884f3d6ad
# ╟─cbd3a82e-f972-11f1-b3b5-5775fbeb586b
# ╠═cbd3a82e-f972-11f1-9326-1bc8d8cef1c7

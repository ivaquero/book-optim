### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd52ed2-f972-11f1-beb2-8d1a3beeeb53
md"""
## 依赖导入

本例演示回归分析的常用计算：一元/多元线性回归（公式接口与矩阵接口 OLS）、多项式回归、逐步回归、Logistic 回归（线性化最小二乘、二项 GLM、极大似然 logit）与 Probit 回归，以及参数显著性的 F 检验、t 检验和残差野值（离群点）诊断。Julia 侧用 `GLM` 拟合回归与广义线性模型，`Distributions` 提供 F、正态、t 分布分位数，`DataFrames`、`DelimitedFiles`、`XLSX` 处理数据，`CairoMakie` 绘图。
"""

# ╔═╡ cbd52ed2-f972-11f1-bdb9-7b0abe718558
begin
    using CairoMakie
    using LinearAlgebra, Statistics, Random
    using DelimitedFiles
    using DataFrames
    using Distributions, StatsBase
    using GLM
    using XLSX

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    flat(A::AbstractMatrix) = vec(permutedims(A))

    # 与 statsmodels 的 mse_resid 相同：残差平方和 / 残差自由度
    mse_resid(m) = deviance(m) / dof_residual(m)

    # 对应 statsmodels 的 outlier_test：外学生化残差 + t 检验 p 值 + Bonferroni 校正
    function outlier_test(m)
        r = residuals(m)
        X = modelmatrix(m)
        n = size(X, 1)
        h = diag(X * inv(X' * X) * X')
        sse = sum(abs2, r)
        df = dof_residual(m)
        rs = r .* sqrt(df - 1) ./ sqrt.(sse .* (1 .- h) .- r.^2)
        p = [2 * (1 - cdf(TDist(df - 1), abs(v))) for v in rs]
        return DataFrame(student_resid = rs, unadj_p = p, bonf = min.(1, p .* n))
    end

    # 打印 OLS 回归摘要（系数表 + R²、F 检验、对数似然等）
    function print_ols(m)
        println(coeftable(m))
        k = length(coef(m))
        println("R² = ", round(r2(m), digits = 4), ", Adj. R² = ", round(adjr2(m), digits = 4))
        try
            ft = try
                ftest(m)
            catch
                ftest(m.model)
            end
            println(ft)
        catch
        end
        ll = loglikelihood(m)
        println("Log-Likelihood = ", round(ll, digits = 4),
                ", AIC = ", round(-2ll + 2 * (k + 1), digits = 4),
                ", BIC = ", round(-2ll + (k + 1) * log(nobs(m)), digits = 4))
        println("No. Observations = ", Int(nobs(m)), ", Df Residuals = ", Int(dof_residual(m)),
                ", Df Model = ", k - 1)
        nothing
    end

    # 打印 GLM/Logit 回归摘要
    function print_glm(m)
        println(coeftable(m))
        ll = loglikelihood(m)
        k = length(coef(m))
        println("Log-Likelihood = ", round(ll, digits = 4), ", Deviance = ", round(deviance(m), digits = 4),
                ", AIC = ", round(-2ll + 2k, digits = 4))
        println("No. Observations = ", Int(nobs(m)), ", Df Residuals = ", Int(dof_residual(m)),
                ", Df Model = ", k - 1)
        nothing
    end
end

# ╔═╡ cbd52ed2-f972-11f1-9b0e-83d93a6eafec
md"""
## 全局绘图配置

用 CairoMakie 的 `set_theme!` 统一字号为 16 并指定中文字体，保证后续各图的公式与散点标签正常显示。
"""

# ╔═╡ cbd52ed2-f972-11f1-8bd2-63ce7419864d
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize = 16, fonts = (; regular = cjk, bold = cjk))
    nothing
end

# ╔═╡ cbd52ed2-f972-11f1-a114-57f557af3a93
md"""
## 8.1  一元线性回归与野值诊断

定义函数 check(d, ax)：取数据第 1、2 行为自变量 x 与因变量 y，用公式接口 `lm(@formula(y ~ x))` 拟合线性回归模型；打印回归摘要、`outlier_test` 的外学生化残差野值检验以及残差方差 `mse_resid`。再由杠杆值 $h_{ii}$ 与预测区间半径 $r=t_{0.975,\nu}s\sqrt{1+h_{ii}}$（对应 `get_prediction` 的 `summary_frame(alpha=0.05)` 中观测置信上下限之半），画出各观测点残差及置信半径的误差棒图。随后依次删除第 9 列与第 5 列后重复检验，演示逐步剔除野值的过程（源程序 ex10_1.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-bee0-75d40af8eb35
let
    function check(d, ax)
        x0 = d[1, :]
        y0 = d[2, :]
        df = DataFrame(x = x0, y = y0)
        m = lm(@formula(y ~ x), df)
        print_ols(m)
        ot = outlier_test(m)
        show(stdout, ot)
        println()
        println("残差的方差 ", mse_resid(m))
        X = modelmatrix(m)
        h = diag(X * inv(X' * X) * X')
        ta = quantile(TDist(dof_residual(m)), 0.975)
        rad = ta .* sqrt(mse_resid(m)) .* sqrt.(1 .+ h)
        num = collect(axes(d, 2))
        errorbars!(ax, num, residuals(m), rad)
        scatter!(ax, num, residuals(m); markersize = 6)
        nothing
    end

    a = readdlm(datapath("10_1.txt"))
    fig = Figure(size = (1200, 360))
    ax1 = Axis(fig[1, 1]; xlabel = "观测序号", ylabel = "残差")
    ax2 = Axis(fig[1, 2]; xlabel = "观测序号", ylabel = "残差")
    ax3 = Axis(fig[1, 3]; xlabel = "观测序号", ylabel = "残差")
    check(a, ax1)
    a2 = hcat(a[:, 1:8], a[:, 10:12])
    check(a2, ax2)
    a3 = hcat(a2[:, 1:4], a2[:, 6:11])
    check(a3, ax3)
    fig
end

# ╔═╡ cbd52ed2-f972-11f1-93da-b94229e6b298
md"""
## 8.1  一元线性回归与野值诊断（单步对照）

将上述诊断过程内联展开（不经 check 函数、不删列）：仅对完整数据拟合 `y~x`，打印回归摘要、野值检验与残差方差，并按预测置信上下限画残差-观测序号的误差棒图，作为 ex10_1.py 的单步对照（源程序 ex10_1_2.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-8354-712819d9d715
let
    d = readdlm(datapath("10_1.txt"))
    x0 = d[1, :]
    y0 = d[2, :]
    df = DataFrame(x = x0, y = y0)
    m = lm(@formula(y ~ x), df)
    print_ols(m)
    ot = outlier_test(m)
    show(stdout, ot)
    println()
    println("残差的方差 ", mse_resid(m))
    X = modelmatrix(m)
    h = diag(X * inv(X' * X) * X')
    ta = quantile(TDist(dof_residual(m)), 0.975)
    rad = ta .* sqrt(mse_resid(m)) .* sqrt.(1 .+ h)
    num = collect(eachindex(x0))
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1]; xlabel = "观测序号", ylabel = "残差")
    errorbars!(ax, num, residuals(m), rad)
    scatter!(ax, num, residuals(m); markersize = 6)
    fig
end

# ╔═╡ cbd52ed2-f972-11f1-ae5d-7d78093d0885
md"""
## 8.2  二元线性回归（公式接口）

读取 `data/10_2.txt`（三行：$x_1$、$x_2$、$y$），在同一子图分别用星号、圆圈画出 $x_1$、$x_2$ 对 $y$ 的散点并加图例；再用公式接口 `lm(@formula(y ~ x1 + x2))` 拟合二元线性回归，打印回归摘要与残差方差，并对点 $(9,10)$、$(10,9)$ 给出预测值（源程序 ex10_2_1.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-9a77-13aac92704b5
let
    a = readdlm(datapath("10_2.txt"))
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "y")
    scatter!(ax, a[1, :], a[3, :]; marker = :star5, label = "x1")
    scatter!(ax, a[2, :], a[3, :]; marker = :circle, label = "x2")
    axislegend(ax; position = :lt)

    df = DataFrame(x1 = a[1, :], x2 = a[2, :], y = a[3, :])
    m = lm(@formula(y ~ x1 + x2), df)
    print_ols(m)
    yh = predict(m, DataFrame(x1 = [9.0, 10.0], x2 = [10.0, 9.0]))
    println("残差的方差: ", mse_resid(m))
    println("预测值：", yh)
    fig
end

# ╔═╡ cbd52ed2-f972-11f1-b806-7bbace562215
md"""
## 8.2  二元线性回归（矩阵接口 OLS）

同一数据改用矩阵接口：为 $x_1,x_2$ 添加常数列后调用 `lm(X, y)` 拟合，再对含常数列的设计矩阵 `[1 9 10; 1 10 9]` 预测 $(9,10)$、$(10,9)$，打印摘要、残差方差与预测值，作为与公式接口等价的实现（源程序 ex10_2_2.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-b492-97de5e165016
let
    a = readdlm(datapath("10_2.txt"))
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "y")
    scatter!(ax, a[1, :], a[3, :]; marker = :star5, label = "x1")
    scatter!(ax, a[2, :], a[3, :]; marker = :circle, label = "x2")
    axislegend(ax; position = :lt)

    X = hcat(ones(size(a, 2)), a[1, :], a[2, :])
    m = lm(X, a[3, :])
    print_ols(m)
    yh = predict(m, [1.0 9 10; 1.0 10 9])
    println("残差的方差: ", mse_resid(m))
    println("预测值：", yh)
    fig
end

# ╔═╡ cbd52ed2-f972-11f1-92f1-bfc6b1339e2f
md"""
## 8.3  多项式（二次）回归

以 17~29 的奇数为自变量 $x$（`17:2:29`），读取 `data/10_3.txt` 的两列观测 $y_1,y_2$，在同一子图画两组散点；再把 $x$ 与两组 $y$ 分别复制拼接构造样本，用 `lm(@formula(y ~ x + x^2))` 拟合二次多项式回归，打印摘要与残差方差（源程序 ex10_3.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-a35c-5193da238b49
let
    x0 = collect(17:2:29)
    a = readdlm(datapath("10_3.txt"))
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "y")
    scatter!(ax, x0, a[1, :]; marker = :star5, label = "y1")
    scatter!(ax, x0, a[2, :]; marker = :circle, label = "y2")
    axislegend(ax)

    x = vcat(x0, x0)
    df = DataFrame(y = flat(a), x = x)
    m = lm(@formula(y ~ x + x^2), df)
    print_ols(m)
    println("残差的方差：", mse_resid(m))
    fig
end

# ╔═╡ cbd52ed2-f972-11f1-9de4-1369c7ca98c0
md"""
## 8.4  多项式模型结构比较

读取 `data/10_4.txt`（三行 $x_1,x_2,y$）画散点，分别用线性模型 `y~x1+x2`、纯二次 `y~x1+x2+x1^2+x2^2`、交叉 `y~x1*x2`、完全二次 `y~x1*x2+x1^2+x2^2` 四种结构拟合，逐一打印各自的残差方差进行对比；再对纯二次模型在 $(x_1,x_2)=(170,160)$ 处预测并打印其完整摘要，据此选择最优模型结构（源程序 ex10_4.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-aef9-e372b98eb930
let
    a = readdlm(datapath("10_4.txt"))
    x1 = a[1, :]
    x2 = a[2, :]
    y = a[3, :]
    fig = Figure(size = (640, 400))
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "y")
    scatter!(ax, x1, y; marker = :star5, label = "x1")
    scatter!(ax, x2, y; marker = :circle, label = "x2")
    axislegend(ax)

    df = DataFrame(y = y, x1 = x1, x2 = x2)
    df.x1sq = df.x1 .^ 2
    df.x2sq = df.x2 .^ 2
    re1 = lm(@formula(y ~ x1 + x2), df)
    println("线性回归的残差方差：", mse_resid(re1))
    re2 = lm(@formula(y ~ x1 + x2 + x1sq + x2sq), df)
    println("纯二次的残差方差：", mse_resid(re2))
    re3 = lm(@formula(y ~ x1 * x2), df)
    println("交叉的残差方差：", mse_resid(re3))
    re4 = lm(@formula(y ~ x1 * x2 + x1sq + x2sq), df)
    println("完全二次的残差方差：", mse_resid(re4))
    println("预测值：", predict(re2, DataFrame(x1 = [170.0], x2 = [160.0], x1sq = [170.0^2], x2sq = [160.0^2])))
    print_ols(re2)
    fig
end

# ╔═╡ cbd52ed2-f972-11f1-acaf-21f51c5609d0
md"""
## 8.5  多元回归：矩阵最小二乘、F/t 检验与完全二次模型

读取 `data/10_5.xlsx`，拼接观测向量 Y 与设计矩阵（`hcat` 加常数列得 XX，样本容量 25、变量数 $m=3$）。用 `pinv(XX) * Y` 以最小二乘求回归参数；令 $y_b$ 为 Y 均值、$y_h=XX\,cs$ 为估计值，计算残差平方和 $q=\sum(y_h-y)^2$ 与回归平方和 $u=\sum(y_h-\bar y)^2$，构造 $F=u/m/(q/(n-m-1))$ 并与 $F$ 分布上 $\alpha$ 分位数比较；再由 $(X^TX)^{-1}$ 的对角元构造 $t$ 统计量并与 $t$ 分布上 $\alpha/2$ 分位数比较。删除 $x_1$ 列重新拟合得 $x_2,x_3$ 子模型的参数；最后用公式接口拟合含交互与平方项的完全二次模型并输出系数（源程序 ex10_5.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-9bca-0f2dc5c5ce59
let
    mat = XLSX.readxlsx(datapath("10_5.xlsx"))[1][:]
    Y = vcat(Float64.(mat[:, 2]), Float64.(mat[1:end-1, 7]))
    X = vcat(Float64.(mat[:, 3:5]), Float64.(mat[1:end-1, 8:10]))
    XX = hcat(ones(25), X)
    cs = pinv(XX) * Y
    println("拟合的参数为：", round.(cs, digits = 4))
    yb = mean(Y)
    yh = XX * cs
    q = sum((yh .- Y).^2)
    u = sum((yh .- yb).^2)
    m = 3
    n = length(Y)
    F = u / m / (q / (n - m - 1))
    println("F=", round(F, digits = 4))
    fw = quantile(FDist(m, n - m - 1), 0.95)
    println("F 分布的上 alpha 分位数：", round(fw, digits = 4))
    c = diag(inv(XX' * XX))
    ts = cs ./ sqrt.(c) ./ sqrt(q / (n - m - 1))
    tw = quantile(TDist(n - m - 1), 0.975)
    println("t 统计量值为：", round.(ts, digits = 4))
    println("t 分布的上 alpha/2 分位数：", round(tw, digits = 4))
    XD = XX[:, [1, 3, 4]]
    cs2 = pinv(XD) * Y
    println("x2,x3 模型的参数值：", round.(cs2, digits = 4))

    df = DataFrame(y = Y, x1 = X[:, 1], x2 = X[:, 2], x3 = X[:, 3])
    df.x1sq = df.x1 .^ 2
    df.x2sq = df.x2 .^ 2
    df.x3sq = df.x3 .^ 2
    md = lm(@formula(y ~ x1 * x2 + x1 * x3 + x2 * x3 + x1sq + x2sq + x3sq), df)
    println("完全二次项的系数为：")
    println(DataFrame(term = coefnames(md), coef = round.(coef(md), digits = 6)))
end

# ╔═╡ cbd52ed2-f972-11f1-a937-a9eddd479578
md"""
## 8.6  逐步回归（按 t 值后向剔除变量）

读取 `data/10_6.txt`（$x_1..x_4$ 与 $y$ 共 5 列），先拟合全模型 `y~x1+x2+x3+x4` 打印各自变量的 $t$ 值，据此删除 $|t|$ 最小者得 `y~x1+x2+x4` 并再打印 $t$ 值，继续删除不显著者得 `y~x1+x2`，最后打印该模型的完整摘要与残差方差，演示后向剔除（backward elimination）的变量选择过程（源程序 ex10_6.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-98d6-0111c430dc94
let
    a = readdlm(datapath("10_6.txt"))
    df = DataFrame(x1 = a[:, 1], x2 = a[:, 2], x3 = a[:, 3], x4 = a[:, 4], y = a[:, 5])
    md1 = lm(@formula(y ~ x1 + x2 + x3 + x4), df)
    println(coeftable(md1))
    md2 = lm(@formula(y ~ x1 + x2 + x4), df)
    println(coeftable(md2))
    md3 = lm(@formula(y ~ x1 + x2), df)
    print_ols(md3)
    println("残差方差：", mse_resid(md3))
end

# ╔═╡ cbd52ed2-f972-11f1-9ab4-7f940c13d513
md"""
## 8.7  Logistic 回归：线性化最小二乘

读取 `data/10_7_1.txt`（第 1 列 $x$、第 2 列总数 $n$、第 3 列成功数），计算比例 $p_i=c/n$，取 logit 变换 $y_i=\ln(p_i/(1-p_i))$ 作响应，用含常数列的设计矩阵做最小二乘线性拟合，打印模型全部结果；再由拟合系数在 $x=9$ 处反变换得所求比例 $p_0=1/(1+e^{-\hat y})$ 并输出，最后用 `writedlm` 把回归系数保存到 `data/10_7_2.txt` 供后续调用（源程序 ex10_7_1.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-8e2c-575bf89a1bbc
let
    a = readdlm(datapath("10_7_1.txt"))
    x = a[:, 1]
    pi_ = a[:, 3] ./ a[:, 2]
    X = hcat(ones(length(x)), x)
    yi = log.(pi_ ./ (1 .- pi_))
    md = lm(X, yi)
    print_ols(md)
    b = coef(md)
    p0 = 1 / (1 + exp(-(b[1] + b[2] * 9)))
    println("所求比例 p0=", round(p0, digits = 4))
    writedlm(datapath("10_7_2.txt"), b)
end

# ╔═╡ cbd52ed2-f972-11f1-a0bd-275a2ec05b4f
md"""
## 8.7  Logistic 回归：GLM 二项族

同一数据改用广义线性模型：按“成功数/总数”的比例作为响应、以总数 $n$ 为权重，调用 `glm(@formula(pi ~ x), d, Binomial(); wts = n)` 拟合二项 Logistic 回归并打印摘要（与 statsmodels 的 `y=[成功,失败]` 分组二项 GLM 等价），作为线性化最小二乘方法的对照（源程序 ex10_7_2.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-82e2-e5e1f33465ca
let
    a = readdlm(datapath("10_7_1.txt"))
    x = a[:, 1]
    n = round.(Int, a[:, 2])
    k = round.(Int, a[:, 3])
    df = DataFrame(x = x, pi = k ./ n, n = n)
    md = glm(@formula(pi ~ x), df, Binomial(); wts = n)
    print_glm(md)
end

# ╔═╡ cbd52ed2-f972-11f1-94ca-d9b1750b7d28
md"""
## 8.8  二元逻辑回归（logit 极大似然）

读取 `data/10_8.txt`，把两部分样本分别堆叠成自变量矩阵 x（列 $x_1,x_2,x_3$）与响应向量 y；用 `glm(..., Binomial())`（logit 链接，极大似然）拟合并打印摘要；再删去 $x_2$ 拟合 `y~x1+x3` 打印摘要，通过两次结果对比判断变量显著性（源程序 ex10_8_1.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-ba4b-a10e9882a292
let
    a = readdlm(datapath("10_8.txt"))
    x = vcat(a[:, 2:4], a[:, 7:9])
    y = vcat(a[:, 5], a[:, 10])
    df = DataFrame(x1 = x[:, 1], x2 = x[:, 2], x3 = x[:, 3], y = round.(Int, y))
    md = glm(@formula(y ~ x1 + x2 + x3), df, Binomial())
    print_glm(md)
    md2 = glm(@formula(y ~ x1 + x3), df, Binomial())
    print_glm(md2)
end

# ╔═╡ cbd52ed2-f972-11f1-b704-d3f8ed01b593
md"""
## 8.8  二元逻辑回归（GLM 实现）

同一数据改用 `glm(@formula(...), d, Binomial())` 分别拟合含/不含 $x_2$ 的二项 Logistic 模型并打印摘要，与 logit 极大似然接口相互印证（源程序 ex10_8_2.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-8c17-d18d2b720b9c
let
    a = readdlm(datapath("10_8.txt"))
    x = vcat(a[:, 2:4], a[:, 7:9])
    y = vcat(a[:, 5], a[:, 10])
    df = DataFrame(x1 = x[:, 1], x2 = x[:, 2], x3 = x[:, 3], y = round.(Int, y))
    md1 = glm(@formula(y ~ x1 + x2 + x3), df, Binomial())
    print_glm(md1)
    md2 = glm(@formula(y ~ x1 + x3), df, Binomial())
    print_glm(md2)
end

# ╔═╡ cbd52ed2-f972-11f1-80e8-1f165401713b
md"""
## 8.9  Probit 回归

读取 `data/10_7_1.txt`，对比例 $p_i$ 取标准正态分位数 $y_i=\Phi^{-1}(p_i)$ 作响应，用含常数列的设计矩阵与最小二乘对 $x$ 线性拟合（Probit 的线性化解法），打印模型全部结果；再用正态 CDF 求 $x=9$ 处的所求比例 $p_0=\Phi(\hat y)$（源程序 ex10_9.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-b31a-a5cf1b82abde
let
    a = readdlm(datapath("10_7_1.txt"))
    x = a[:, 1]
    pi_ = a[:, 3] ./ a[:, 2]
    yi = quantile.(Normal(), pi_)
    X = hcat(ones(length(x)), x)
    md = lm(X, yi)
    print_ols(md)
    b = coef(md)
    p0 = cdf(Normal(), b[1] + b[2] * 9)
    println("所求比例 p0=", round(p0, digits = 4))
end

# ╔═╡ cbd52ed2-f972-11f1-a2b4-dd49886833fd
md"""
## 8.10  Logistic 系数的优势比

读取 ex10_7_1.py 保存的系数 `data/10_7_2.txt`，计算 $x=9$ 时的优势 $\text{odds}=e^{b\cdot(1,9)}$，以及 $x=9$ 相对 $x=8$ 的优势比 odds9vs8（两者之比），打印这两个值（源程序 ex10_10.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-9cf1-8b30917aba43
let
    b = vec(readdlm(datapath("10_7_2.txt")))
    odds9 = exp(dot(b, [1, 9]))
    odds9vs8 = exp(dot(b, [1, 9])) / exp(dot(b, [1, 8]))
    println("odds9=", round(odds9, digits = 4), ",odds9vs8=", round(odds9vs8, digits = 4))
end

# ╔═╡ cbd52ed2-f972-11f1-8837-7d6284726942
md"""
## 8.11  Logistic 回归（完全分离数据）

读取 `data/10_11.txt`（三个自变量与响应 $y$），用 `glm(..., Binomial())` 拟合 `y~x1+x2+x3` 并打印摘要；最后对给定两组新样本求预测概率。注：该数据完全分离（完美预测），极大似然估计不唯一——statsmodels 用 BFGS 与 Julia GLM 用 IRLS 会收敛到不同的分离超平面，但两组新样本的预测概率都趋于 0 与 1（源程序 ex10_11.py）。
"""

# ╔═╡ cbd52ed2-f972-11f1-8a45-b585f291e523
let
    a = readdlm(datapath("10_11.txt"))
    df = DataFrame(x1 = a[:, 1], x2 = a[:, 2], x3 = a[:, 3], y = round.(Int, a[:, 4]))
    md = glm(@formula(y ~ x1 + x2 + x3), df, Binomial())
    print_glm(md)
    pr = predict(md, DataFrame(x1 = [49.2, 40.6], x2 = [-17.2, 26.4], x3 = [0.3, 1.8]))
    println(pr)
end

# ╔═╡ Cell order:
# ╟─cbd52ed2-f972-11f1-beb2-8d1a3beeeb53
# ╠═cbd52ed2-f972-11f1-bdb9-7b0abe718558
# ╟─cbd52ed2-f972-11f1-9b0e-83d93a6eafec
# ╠═cbd52ed2-f972-11f1-8bd2-63ce7419864d
# ╟─cbd52ed2-f972-11f1-a114-57f557af3a93
# ╠═cbd52ed2-f972-11f1-bee0-75d40af8eb35
# ╟─cbd52ed2-f972-11f1-93da-b94229e6b298
# ╠═cbd52ed2-f972-11f1-8354-712819d9d715
# ╟─cbd52ed2-f972-11f1-ae5d-7d78093d0885
# ╠═cbd52ed2-f972-11f1-9a77-13aac92704b5
# ╟─cbd52ed2-f972-11f1-b806-7bbace562215
# ╠═cbd52ed2-f972-11f1-b492-97de5e165016
# ╟─cbd52ed2-f972-11f1-92f1-bfc6b1339e2f
# ╠═cbd52ed2-f972-11f1-a35c-5193da238b49
# ╟─cbd52ed2-f972-11f1-9de4-1369c7ca98c0
# ╠═cbd52ed2-f972-11f1-aef9-e372b98eb930
# ╟─cbd52ed2-f972-11f1-acaf-21f51c5609d0
# ╠═cbd52ed2-f972-11f1-9bca-0f2dc5c5ce59
# ╟─cbd52ed2-f972-11f1-a937-a9eddd479578
# ╠═cbd52ed2-f972-11f1-98d6-0111c430dc94
# ╟─cbd52ed2-f972-11f1-9ab4-7f940c13d513
# ╠═cbd52ed2-f972-11f1-8e2c-575bf89a1bbc
# ╟─cbd52ed2-f972-11f1-a0bd-275a2ec05b4f
# ╠═cbd52ed2-f972-11f1-82e2-e5e1f33465ca
# ╟─cbd52ed2-f972-11f1-94ca-d9b1750b7d28
# ╠═cbd52ed2-f972-11f1-ba4b-a10e9882a292
# ╟─cbd52ed2-f972-11f1-b704-d3f8ed01b593
# ╠═cbd52ed2-f972-11f1-8c17-d18d2b720b9c
# ╟─cbd52ed2-f972-11f1-80e8-1f165401713b
# ╠═cbd52ed2-f972-11f1-b31a-a5cf1b82abde
# ╟─cbd52ed2-f972-11f1-a2b4-dd49886833fd
# ╠═cbd52ed2-f972-11f1-9cf1-8b30917aba43
# ╟─cbd52ed2-f972-11f1-8837-7d6284726942
# ╠═cbd52ed2-f972-11f1-8a45-b585f291e523

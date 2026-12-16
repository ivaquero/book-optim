### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd4b9a0-f972-11f1-8729-83343e17a211
md"""
## 依赖导入

本例集合覆盖概率论与数理统计的常用计算：分布的密度/概率、数字特征、描述性统计、QQ 图与直方图、置信区间、假设检验（Z 检验、单样本/双样本 t 检验、卡方拟合优度、K-S 正态性检验）以及单因素/双因素方差分析。Julia 侧统一使用 `Distributions`、`StatsBase`、`HypothesisTests`、`GLM`、`DataFrames` 等包完成对应计算，`CairoMakie` 绘图。
"""

# ╔═╡ cbd4b9a0-f972-11f1-85f7-2b811edf5540
begin
    using CairoMakie
    using LinearAlgebra, Statistics, Random
    using DelimitedFiles
    using DataFrames
    using Distributions, StatsBase, HypothesisTests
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

    # pandas 的无偏样本偏度
    function pandas_skew(x)
        n = length(x)
        m = mean(x)
        m2 = sum((x .- m).^2) / n
        m3 = sum((x .- m).^3) / n
        return m3 / m2^(3 / 2) * sqrt(n * (n - 1)) / (n - 2)
    end

    # pandas 的无偏超额峰度
    function pandas_kurt(x)
        n = length(x)
        m = mean(x)
        m2 = sum((x .- m).^2) / n
        m4 = sum((x .- m).^4) / n
        g2 = m4 / m2^2 - 3
        return ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3))
    end

    # 与 numpy.histogram 相同的等宽分桶（区间 [lo, hi]）
    function np_hist(x, nbins)
        lo, hi = extrema(x)
        edges = collect(range(lo, hi; length = nbins + 1))
        counts = zeros(Int, nbins)
        for v in x
            i = clamp(searchsortedlast(edges, v), 1, nbins)
            counts[i] += 1
        end
        return counts, edges
    end

    ssr(m) = sum(abs2, residuals(m))

    function anova_table(labels, sss, dfs, ssr_full, dfe)
        mse = ssr_full / dfe
        ms = [ss / df for (ss, df) in zip(sss, dfs)]
        Fs = ms ./ mse
        ps = [ccdf(FDist(df, dfe), Fv) for (df, Fv) in zip(dfs, Fs)]
        return DataFrame(
            term = vcat(collect(labels), "Residual"),
            df = vcat(Float64.(dfs), dfe),
            sum_sq = vcat(Float64.(sss), ssr_full),
            mean_sq = vcat(Float64.(ms), mse),
            F = vcat(Float64.(Fs), NaN),
            PR = vcat(Float64.(ps), NaN),
        )
    end
end

# ╔═╡ cbd4b9a0-f972-11f1-af47-cd85819e418f
md"""
## 全局绘图配置

用 CairoMakie 的 `set_theme!` 统一字号为 16 并指定中文字体，保证后续各图的中文与公式标签正常显示。
"""

# ╔═╡ cbd4b9a0-f972-11f1-bb3a-ab4281028944
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize = 16, fonts = (; regular = cjk, bold = cjk))
    nothing
end

# ╔═╡ cbd4b9a0-f972-11f1-bdbb-dd463c46451b
md"""
## 7.1  Gamma 与指数分布的概率密度

在同一画布并排绘制尺度参数 $\theta$ 取 $\frac{1}{3},1,2$ 时的 Gamma(1, $\theta$) 与 Exponential($\theta$) 概率密度曲线（源程序 ex9_1.py）。两个子图各用三种点线样式区分三种尺度。
"""

# ╔═╡ cbd4b9a0-f972-11f1-a75e-af9c45004fb5
let
    x = collect(range(0, 3; length = 100))
    scales = [1 / 3, 1, 2]
    styles = [(:star5, 5.0), (:circle, 3.0), (:circle, 6.0)]
    labels = ["θ=1/3", "θ=1", "θ=2"]

    fig = Figure(size = (900, 380))
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "f(x)")
    ax2 = Axis(fig[1, 2]; xlabel = "x", ylabel = "f(x)")
    for (sc, st, lb) in zip(scales, styles, labels)
        scatterlines!(ax, x, pdf.(Gamma(1, sc), x); marker = st[1], markersize = st[2], label = lb)
        scatterlines!(ax2, x, pdf.(Exponential(sc), x); marker = st[1], markersize = st[2], label = lb)
    end
    axislegend(ax)
    axislegend(ax2)
    fig
end

# ╔═╡ cbd4b9a0-f972-11f1-b1e3-1dad028e1065
md"""
## 7.2  二项分布的概率质量函数

计算 $B(6,\,0.3)$ 各取值的概率质量并绘图（源程序 ex9_2.py）。左子图用红色圆点标出概率、并以竖线（线宽 2、透明度 0.5）连接横轴；右子图用火柴图呈现同一分布，结果保存为 `data/9_2.png`。
"""

# ╔═╡ cbd4b9a0-f972-11f1-a2b6-4f6bbeb1030c
let
    n, p = 6, 0.3
    x = collect(0:6)
    y = pdf.(Binomial(n, p), x)

    fig = Figure(size = (900, 380))
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "P(X=x)")
    ax2 = Axis(fig[1, 2]; xlabel = "x", ylabel = "P(X=x)")
    scatter!(ax, x, y; color = :red, markersize = 8)
    for i in eachindex(x)
        linesegments!(ax, [Point2f(x[i], 0), Point2f(x[i], y[i])]; color = (:black, 0.5), linewidth = 2)
    end
    scatter!(ax2, x, y; color = :black, markersize = 8)
    for i in eachindex(x)
        linesegments!(ax2, [Point2f(x[i], 0), Point2f(x[i], y[i])]; color = :black, linewidth = 1)
    end
    save(datapath("9_2.png"), fig; px_per_unit = 4)
    fig
end

# ╔═╡ cbd4b9a0-f972-11f1-a9c2-5b65ae77cfb3
md"""
## 7.3  正态分布分位数与方程求根

先求 $N(3,2^2)$ 的 0.25 分位数 `c1`；再对 $1-\Phi(c)-3\Phi(c)=0$ 从初值 1 出发用牛顿迭代求零点 `c2`（对应 `fsolve`，源程序 ex9_3.py）。
"""

# ╔═╡ cbd4b9a0-f972-11f1-bb41-193192a61da7
let
    c1 = quantile(Normal(3, 2), 0.25)

    fc(c) = 1 - cdf(Normal(3, 2), c) - 3 * cdf(Normal(3, 2), c)
    dfc(c) = -4 * pdf(Normal(3, 2), c)
    c2 = 1.0
    for _ in 1:100
        c2 = c2 - fc(c2) / dfc(c2)
        abs(fc(c2)) < 1e-14 && break
    end
    println("c1=", c1)
    println("c2=", c2)
end

# ╔═╡ cbd4b9a0-f972-11f1-a023-5b7c425cebb9
md"""
## 7.4  指数分布的数字特征

用 `Distributions` 的 `mean`/`var`/`skewness`/`kurtosis` 返回尺度参数为 3 的指数分布的均值、方差、偏度、峰度（对应 `expon.stats` 的 mvsk，源程序 ex9_4.py）。
"""

# ╔═╡ cbd4b9a0-f972-11f1-992f-c97a320249c4
let
    d = Exponential(3)
    println((mean(d), var(d), skewness(d), kurtosis(d)))
end

# ╔═╡ cbd4b9a0-f972-11f1-b729-4dbc89769595
md"""
## 7.5  按行计算多种描述统计量

读取 `data/9_5.txt`（无表头，行表示甲、乙两组成绩）转为矩阵后，按行分别计算均值、中位数、极差、样本方差（ddof=1）、样本标准差，并对整个矩阵计算协方差矩阵与相关系数矩阵（源程序 ex9_5.py）。
"""

# ╔═╡ cbd4b9a0-f972-11f1-af56-db25f38dff73
let
    b = readdlm(datapath("9_5.txt"), ',')
    mu = mean(b; dims = 2)
    zw = median(b; dims = 2)
    jc = [maximum(b[i, :]) - minimum(b[i, :]) for i in 1:size(b, 1)]
    fc = var(b; dims = 2, corrected = true)
    bz = std(b; dims = 2, corrected = true)
    xf = cov(b; dims = 2)
    xs = cor(b; dims = 2)
    nothing
end

# ╔═╡ cbd4b9a0-f972-11f1-aeee-37481e0a5407
md"""
## 7.6  转置后汇总描述统计

读取同一数据并转置（列变组、行为样本），输出计数/均值/标准差/分位数等，再分别输出偏度（pandas 无偏公式）、峰度（无偏超额峰度）与 90% 分位数（源程序 ex9_6.py）。
"""

# ╔═╡ cbd4b9a0-f972-11f1-88f3-1d295300a73c
let
    mat = permutedims(readdlm(datapath("9_5.txt"), ','))   # 30 × 2
    n = size(mat, 1)
    cols = [mat[:, j] for j in 1:size(mat, 2)]
    names = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    vals = [
        [n, n],
        vec(mean(mat; dims = 1)),
        vec(std(mat; dims = 1)),
        vec(minimum(mat; dims = 1)),
        [quantile(c, 0.25) for c in cols],
        [quantile(c, 0.5) for c in cols],
        [quantile(c, 0.75) for c in cols],
        vec(maximum(mat; dims = 1)),
    ]
    println("\t\t0\t\t1")
    for (nm, v) in zip(names, vals)
        println(nm, "\t\t", round(v[1], digits = 6), "\t", round(v[2], digits = 6))
    end
    println("-----\n偏度：")
    println("\t0\t", round(pandas_skew(cols[1]), digits = 6))
    println("\t1\t", round(pandas_skew(cols[2]), digits = 6))
    println("-----\n峰度：")
    println("\t0\t", round(pandas_kurt(cols[1]), digits = 6))
    println("\t1\t", round(pandas_kurt(cols[2]), digits = 6))
    println("-----\n90% 分位数：")
    println("\t0\t", quantile(cols[1], 0.9))
    println("\t1\t", quantile(cols[2], 0.9))
end

# ╔═╡ cbd4b9a0-f972-11f1-8adf-b378ae7fcd6a
md"""
## 7.7  直方图的两种画法

转置数据后分列绘制两组的 5 桶直方图（等宽分桶与 `numpy.histogram` 一致）并打印第一组的分组计数与分界点；随后用 `df.hist(bins=5)` 的思路演示按列分面直方图（另一种画法，源程序 ex9_7.py）。
"""

# ╔═╡ cbd4b9a0-f972-11f1-ae3f-552faeb9ade8
let
    mat = permutedims(readdlm(datapath("9_5.txt"), ','))
    d0 = mat[:, 1]
    d1 = mat[:, 2]
    counts0, edges0 = np_hist(d0, 5)
    println((counts0, edges0))
    fig = Figure(size = (900, 380))
    ax = Axis(fig[1, 1]; xlabel = "成绩", ylabel = "频数")
    ax2 = Axis(fig[1, 2]; xlabel = "成绩", ylabel = "频数")
    for (ax_, d) in ((ax, d0), (ax2, d1))
        c, e = np_hist(d, 5)
        barplot!(ax_, (e[1:end-1] .+ e[2:end]) ./ 2, c; width = e[2] - e[1], color = :steelblue)
    end
    fig
end

# ╔═╡ cbd4e0b0-f972-11f1-a563-a16180840af4
md"""
## 7.8  箱线图对比两组

转置数据后用 `boxplot!` 绘制甲、乙两班成绩的箱线图，横轴标签为“甲班”“乙班”（源程序 ex9_8.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-a40a-6fad9d7bc6f4
let
    mat = permutedims(readdlm(datapath("9_5.txt"), ','))
    fig = Figure(size = (500, 420))
    ax = Axis(fig[1, 1]; xticks = ([1, 2], ["甲班", "乙班"]))
    boxplot!(ax, vcat(fill(1, size(mat, 1)), fill(2, size(mat, 1))), vcat(mat[:, 1], mat[:, 2]);
             color = :transparent, strokecolor = :black, outliercolor = :black)
    fig
end

# ╔═╡ cbd4e0b0-f972-11f1-8e0b-b76ad7e9021e
md"""
## 7.9  累积频率直方图

提取甲班成绩，以密度归一化的累积阶梯直方图（`density=True, histtype="step", cumulative=True`）绘制并打印累积密度与分界点，加网格（源程序 ex9_9.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-b8a5-bf90f1a2dd8e
let
    d = readdlm(datapath("9_5.txt"), ',')[1, :]
    counts, edges = np_hist(d, 10)
    dens = counts ./ (length(d) .* (edges[2] - edges[1]))
    cumd = cumsum(dens)
    println((cumd, edges))
    fig = Figure(size = (500, 420))
    ax = Axis(fig[1, 1]; xlabel = "成绩", ylabel = "累积频率")
    stairs!(ax, edges, vcat(0.0, cumd))
    fig
end

# ╔═╡ cbd4e0b0-f972-11f1-89d5-eb893b65568d
md"""
## 7.10  QQ 图与正态概率图

提取甲班成绩，排序后用理论正态分位数作横轴、样本排序值作纵轴画 QQ 图，并叠加对角参照直线判断正态性；右子图按 `probplot` 的做法绘制正态概率图（理论分位数对有序数据及最小二乘拟合直线，源程序 ex9_10.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-b09f-57384bff47bf
let
    d = readdlm(datapath("9_5.txt"), ',')[1, :]
    mu, s = mean(d), std(d)
    sd = sort(d)
    n = length(d)
    x = ((0:n-1) .+ 0.5) ./ n
    yi = quantile.(Normal(mu, s), x)

    fig = Figure(size = (900, 380))
    ax = Axis(fig[1, 1]; xlabel = "理论分位数", ylabel = "样本分位数")
    scatter!(ax, yi, sd; label = "QQ 图")
    lines!(ax, sd, sd; label = "参照直线")
    axislegend(ax)
    ax2 = Axis(fig[1, 2]; xlabel = "理论分位数", ylabel = "有序值")
    osm = quantile.(Normal(), x)
    scatter!(ax2, osm, sd)
    A = hcat(ones(n), osm)
    coef = A \ sd
    lines!(ax2, [osm[1], osm[end]], coef[1] .+ coef[2] .* [osm[1], osm[end]])
    fig
end

# ╔═╡ cbd4e0b0-f972-11f1-b025-91b063c778e6
md"""
## 7.11  均值的 t 置信区间

读取 `data/9_11.txt` 展平，计算样本均值与标准误 `sem`，用自由度 $n-1$ 的双侧 95% t 分位数构造均值的置信区间并保留 4 位小数（源程序 ex9_11.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-90b8-8db165dd4bcf
let
    d = flat(readdlm(datapath("9_11.txt")))
    n = length(d)
    xb = mean(d)
    se = sem(d)
    a = 0.05
    ta = quantile(TDist(n - 1), 1 - a / 2)
    L = [xb - se * ta, xb + se * ta]
    println(round.(L, digits = 4))
end

# ╔═╡ cbd4e0b0-f972-11f1-8cd5-c7b55dea25d1
md"""
## 7.12  已知方差的双侧 Z 检验

样本标准差未知但总体标准差 $\sigma=4.2$ 已知，先按 `statsmodels` 的 `ztest`（分母用 ddof=1 的样本标准差）求检验统计量 `tstat`，再换算为已知 $\sigma$ 的 z 统计量并与双侧 $\alpha/2$ 分位数比较（源程序 ex9_12.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-9c37-ebd90e21f288
let
    alpha = 0.05
    sigma = 4.2
    a = [26.01, 26.00, 25.98, 25.86, 26.32, 25.58, 25.32, 25.89, 26.32, 26.18]
    n = length(a)
    tstat = (mean(a) - 26) / (std(a) / sqrt(n))   # 与 statsmodels ztest 一致（ddof=1）
    p = 2 * (1 - cdf(Normal(), abs(tstat)))
    z = tstat * std(a) / sigma
    za = quantile(Normal(), 1 - alpha / 2)
    println("z 统计量：", z)
    println("p 值：", p)
    println("分位数：", za)
end

# ╔═╡ cbd4e0b0-f972-11f1-a641-9bbf66e7bf8b
md"""
## 7.13  单样本右尾 Z 检验

读取 `data/9_13.txt` 展平，做大样本右尾（`alternative="larger"`）检验 $H_0:\mu=225$，打印检验统计量（按 `statsmodels` 的 `ztest` 分母用 ddof=1 的样本标准差，源程序 ex9_13.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-96b0-8789c21f0e32
let
    a = flat(readdlm(datapath("9_13.txt")))
    n = length(a)
    ts = (mean(a) - 225) / (std(a) / sqrt(n))
    println("t 统计量值：", ts)
end

# ╔═╡ cbd4e0b0-f972-11f1-aa16-817ca82eacf9
md"""
## 7.14  两独立样本 t 检验（库函数 + 手写）

读取 `data/9_14.txt` 两行数据为 a、b，先用 `EqualVarianceTTest` 做右尾两样本 t 检验，打印统计量、p 值与自由度；随后不依赖库函数，按合并方差公式 $t=\dfrac{\bar{x}_a-\bar{x}_b}{s_p\sqrt{1/n_1+1/n_2}}$ 手写复现同一统计量（源程序 ex9_14.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-a7ed-81a13bd406b8
let
    lines = readlines(datapath("9_14.txt"))
    a = parse.(Float64, split(lines[1]))
    b = parse.(Float64, split(lines[2]))
    tt = EqualVarianceTTest(a, b)
    println("检验统计量为：", tt.t)
    println("p 值为:", pvalue(tt; tail = :right))
    println("自由度为：", tt.df)

    n1, n2 = length(a), length(b)
    xa, xb = mean(a), mean(b)
    sa2, sb2 = var(a), var(b)
    sp = sqrt(((n1 - 1) * sa2 + (n2 - 1) * sb2) / (n1 + n2 - 2))
    ts = (xa - xb) / (sp * sqrt(1 / n1 + 1 / n2))
    println("检验统计量为：", ts)
end

# ╔═╡ cbd4e0b0-f972-11f1-8e8c-515774812c3a
md"""
## 7.15  泊松分布的卡方拟合优度检验

给定观测频数（次数 0~6），以样本均值估计泊松参数 $\lambda$，计算 0、1、2 及“$\ge 3$”合并组的期望频数与观测频数；分别用 $\sum(O-E)^2/E$（对应 `chisquare(ddof=1)` 的统计量）和 $\sum O^2/E-n$ 两种公式计算统计量并比较（源程序 ex9_15.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-926a-6383a33ce4a4
let
    obs = [36, 40, 19, 2, 0, 2, 1]
    vals = collect(0:6)
    n = sum(obs)
    lamda = dot(obs, vals) / n
    p0 = pdf.(Poisson(lamda), 0:2)
    p = vcat(p0, 1 - sum(p0))
    ex = n .* p
    ob = vcat(obs[1:3], sum(obs[4:end]))
    kf1 = sum((ob .- ex).^2 ./ ex)
    kf2 = sum(ob.^2 ./ ex) - n
    println(kf1)
    println(kf2)
end

# ╔═╡ cbd4e0b0-f972-11f1-b7a3-45e4949e026e
md"""
## 7.16  指数分布的卡方拟合优度检验

以 100、200、300、$\infty$ 为分点，用 Exponential(scale=200) 的 CDF 求各区间概率，与四段观测频数比较；计算卡方统计量与 p 值，输出统计量（保留 4 位，源程序 ex9_16.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-b42b-bbf3523a7c34
let
    edges = [100.0, 200.0, 300.0, Inf]
    cdf_vals = cdf.(Exponential(200), edges)
    p = vcat(cdf_vals[1], diff(cdf_vals))
    ob = [121, 78, 43, 58]
    n = sum(ob)
    ex = n .* p
    kf = sum((ob .- ex).^2 ./ ex)
    pv = ccdf(Chisq(length(ob) - 1), kf)
    println("检验统计量的值：", round(kf, digits = 4))
end

# ╔═╡ cbd4e0b0-f972-11f1-9289-876658c45cc3
md"""
## 7.17  K-S 正态性检验

读取 `data/9_17.txt` 所有数值，以样本均值、样本标准差为参数，用 `ExactOneSampleKSTest`（对应 `scipy.stats.kstest`）做正态性 Kolmogorov–Smirnov 检验，打印统计量与 p 值（各保留 4 位，源程序 ex9_17.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-8404-bd9bd980ad2e
let
    b = [parse(Float64, e) for line in readlines(datapath("9_17.txt")) for e in split(line)]
    xb, s = mean(b), std(b)
    ks = ExactOneSampleKSTest(b, Normal(xb, s))
    println("统计量：", round(ks.δ, digits = 4))
    println("p 值", round(pvalue(ks), digits = 4))
end

# ╔═╡ cbd4e0b0-f972-11f1-9a64-bf8de672d890
md"""
## 7.18  单因素方差分析（含缺失值）

读取 `data/9_18.xlsx`，转置后剔除缺失值得到观测值 y，并按组构造因子 x（4 组、各组样本数分别为 5、4、4、3）；用 `lm(@formula(y ~ x))` 与 `lm(@formula(y ~ 1))` 的残差平方和之差构造方差分析表（与 `ols("y~C(x)")` + `anova_lm` 一致，源程序 ex9_18.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-89ef-9b3a26c51af2
let
    mat = XLSX.readxlsx(datapath("9_18.xlsx"))[1][:]
    b = permutedims(mat)
    y = [Float64(v) for row in 1:size(b, 1) for v in b[row, :] if !ismissing(v)]
    x = vcat(ones(Int, 5), fill(2, 4), fill(3, 4), fill(4, 3))
    df = DataFrame(y = y, x = string.(x))
    m0 = lm(@formula(y ~ 1), df)
    m = lm(@formula(y ~ x), df)
    ss = ssr(m0) - ssr(m)
    dfe = dof_residual(m)
    tbl = anova_table(["C(x)"], [ss], [3], ssr(m), dfe)
    show(stdout, tbl)
    println()
    tbl
end

# ╔═╡ cbd4e0b0-f972-11f1-8b1a-f9d3de8ee57b
md"""
## 7.19  单因素方差分析（F 临界值与总偏差平方和）

读取 `data/9_19.txt`，展平观测值并按处理（5 行）与水平（1~5）构造因子 x（`repeat` 即每水平重复 4 次）；`lm` 得到方差表后，用 F 分布求 $\alpha=0.05$ 上侧临界值，并给出总的偏差平方和（源程序 ex9_19.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-99e6-6752c4caf7bf
let
    arr = readdlm(datapath("9_19.txt"))
    y = flat(arr)
    x = repeat(1:5, inner = 4)
    df = DataFrame(y = y, x = string.(x))
    m0 = lm(@formula(y ~ 1), df)
    m = lm(@formula(y ~ x), df)
    ss = ssr(m0) - ssr(m)
    dfx = dof(m) - dof(m0)
    dfe = dof_residual(m)
    tbl = anova_table(["C(x)"], [ss], [dfx], ssr(m), dfe)
    show(stdout, tbl)
    println()
    fa = quantile(FDist(dfx, dfe), 0.95)
    ts = ssr(m0)
    println("临界值：", round(fa, digits = 4))
    println("总的偏差平方和：", round(ts, digits = 4))
    tbl
end

# ╔═╡ cbd4e0b0-f972-11f1-a14b-6f3a441005c3
md"""
## 7.20  双因素无交互方差分析

读取 `data/9_20.txt`（4×3 矩阵），行因子 x1 取 1~4（每个重复 3 次）、列因子 x2 取 1~3（循环 4 次）；用可加模型 `y ~ x1 + x2` 做双因素方差分析并输出方差表（源程序 ex9_20.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-bdf2-cbf952de6a84
let
    a = readdlm(datapath("9_20.txt"))
    x1 = repeat(1:4, inner = 3)
    x2 = repeat(1:3, outer = 4)
    df = DataFrame(y = flat(a), x1 = string.(x1), x2 = string.(x2))
    m0 = lm(@formula(y ~ 1), df)
    m1 = lm(@formula(y ~ x1), df)
    m2 = lm(@formula(y ~ x1 + x2), df)
    ss1 = ssr(m0) - ssr(m1)
    ss2 = ssr(m1) - ssr(m2)
    dfe = dof_residual(m2)
    tbl = anova_table(["C(x1)", "C(x2)"], [ss1, ss2], [3, 2], ssr(m2), dfe)
    show(stdout, tbl)
    println()
    tbl
end

# ╔═╡ cbd4e0b0-f972-11f1-9248-5196f3a3caf6
md"""
## 7.21  双因素含交互方差分析

读取 `data/9_21.txt`（4×6 矩阵），行因子 x1 取 1~4（每个重复 6 次）、列因子 x2 按 [1,1,2,2,3,3] 循环 4 次；用带交互项的模型 `y ~ x1 * x2` 做双因素方差分析并输出方差表（源程序 ex9_21.py）。
"""

# ╔═╡ cbd4e0b0-f972-11f1-82c1-ad2b8a35060e
let
    a = readdlm(datapath("9_21.txt"))
    x1 = repeat(1:4, inner = 6)
    x2 = repeat([1, 1, 2, 2, 3, 3], outer = 4)
    df = DataFrame(y = flat(a), x1 = string.(x1), x2 = string.(x2))
    m0 = lm(@formula(y ~ 1), df)
    m1 = lm(@formula(y ~ x1), df)
    m2 = lm(@formula(y ~ x1 + x2), df)
    m3 = lm(@formula(y ~ x1 * x2), df)
    ss1 = ssr(m0) - ssr(m1)
    ss2 = ssr(m1) - ssr(m2)
    ss3 = ssr(m2) - ssr(m3)
    dfe = dof_residual(m3)
    tbl = anova_table(["C(x1)", "C(x2)", "C(x1):C(x2)"], [ss1, ss2, ss3], [3, 2, 6], ssr(m3), dfe)
    show(stdout, tbl)
    println()
    tbl
end

# ╔═╡ Cell order:
# ╟─cbd4b9a0-f972-11f1-8729-83343e17a211
# ╠═cbd4b9a0-f972-11f1-85f7-2b811edf5540
# ╟─cbd4b9a0-f972-11f1-af47-cd85819e418f
# ╠═cbd4b9a0-f972-11f1-bb3a-ab4281028944
# ╟─cbd4b9a0-f972-11f1-bdbb-dd463c46451b
# ╠═cbd4b9a0-f972-11f1-a75e-af9c45004fb5
# ╟─cbd4b9a0-f972-11f1-b1e3-1dad028e1065
# ╠═cbd4b9a0-f972-11f1-a2b6-4f6bbeb1030c
# ╟─cbd4b9a0-f972-11f1-a9c2-5b65ae77cfb3
# ╠═cbd4b9a0-f972-11f1-bb41-193192a61da7
# ╟─cbd4b9a0-f972-11f1-a023-5b7c425cebb9
# ╠═cbd4b9a0-f972-11f1-992f-c97a320249c4
# ╟─cbd4b9a0-f972-11f1-b729-4dbc89769595
# ╠═cbd4b9a0-f972-11f1-af56-db25f38dff73
# ╟─cbd4b9a0-f972-11f1-aeee-37481e0a5407
# ╠═cbd4b9a0-f972-11f1-88f3-1d295300a73c
# ╟─cbd4b9a0-f972-11f1-8adf-b378ae7fcd6a
# ╠═cbd4b9a0-f972-11f1-ae3f-552faeb9ade8
# ╟─cbd4e0b0-f972-11f1-a563-a16180840af4
# ╠═cbd4e0b0-f972-11f1-a40a-6fad9d7bc6f4
# ╟─cbd4e0b0-f972-11f1-8e0b-b76ad7e9021e
# ╠═cbd4e0b0-f972-11f1-b8a5-bf90f1a2dd8e
# ╟─cbd4e0b0-f972-11f1-89d5-eb893b65568d
# ╠═cbd4e0b0-f972-11f1-b09f-57384bff47bf
# ╟─cbd4e0b0-f972-11f1-b025-91b063c778e6
# ╠═cbd4e0b0-f972-11f1-90b8-8db165dd4bcf
# ╟─cbd4e0b0-f972-11f1-8cd5-c7b55dea25d1
# ╠═cbd4e0b0-f972-11f1-9c37-ebd90e21f288
# ╟─cbd4e0b0-f972-11f1-a641-9bbf66e7bf8b
# ╠═cbd4e0b0-f972-11f1-96b0-8789c21f0e32
# ╟─cbd4e0b0-f972-11f1-aa16-817ca82eacf9
# ╠═cbd4e0b0-f972-11f1-a7ed-81a13bd406b8
# ╟─cbd4e0b0-f972-11f1-8e8c-515774812c3a
# ╠═cbd4e0b0-f972-11f1-926a-6383a33ce4a4
# ╟─cbd4e0b0-f972-11f1-b7a3-45e4949e026e
# ╠═cbd4e0b0-f972-11f1-b42b-bbf3523a7c34
# ╟─cbd4e0b0-f972-11f1-9289-876658c45cc3
# ╠═cbd4e0b0-f972-11f1-8404-bd9bd980ad2e
# ╟─cbd4e0b0-f972-11f1-9a64-bf8de672d890
# ╠═cbd4e0b0-f972-11f1-89ef-9b3a26c51af2
# ╟─cbd4e0b0-f972-11f1-8b1a-f9d3de8ee57b
# ╠═cbd4e0b0-f972-11f1-99e6-6752c4caf7bf
# ╟─cbd4e0b0-f972-11f1-a14b-6f3a441005c3
# ╠═cbd4e0b0-f972-11f1-bdf2-cbf952de6a84
# ╟─cbd4e0b0-f972-11f1-9248-5196f3a3caf6
# ╠═cbd4e0b0-f972-11f1-82c1-ad2b8a35060e

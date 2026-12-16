### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd6dc80-f972-11f1-9ee8-e56efb607465
md"""
## 依赖导入

本例演示偏最小二乘（PLS）回归：读取原始数据矩阵、用 `zscore` 标准化、以交叉验证均方误差选择成分个数，再输出成分得分、载荷以及标准化/原始尺度的回归系数。Python 侧依赖 `scipy.stats.zscore` 与 `sklearn` 的 `PLSRegression`、`cross_val_predict`、`mean_squared_error`。Julia 侧以 `pls_fit` 按 sklearn 的 NIPALS 算法（中心化/标准化、逐个成分提取权向量与得分并收缩 $X、Y$）实现 PLS 回归，以 `cv_mse` 复现 `cross_val_predict`（默认 5 折 `KFold`，不打乱）与 `mean_squared_error`，`CairoMakie` 绘图，`DelimitedFiles` 读数据。
"""

# ╔═╡ cbd6dc80-f972-11f1-aa02-096a3a56db7a
begin
    using CairoMakie
    using LinearAlgebra, Statistics
    using DelimitedFiles

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    # scipy.stats.zscore(ddof=1)
    zscore1(X::AbstractMatrix) = (X .- mean(X, dims = 1)) ./ std(X, dims = 1; corrected = true)

    # sklearn.cross_decomposition.PLSRegression(n_components)（NIPALS，mode="A"，
    # deflation_mode="regression"，scale=true：X、Y 各自中心化并除以样本标准差）
    # 复现其 fit 过程；返回 x_scores/y_scores/x_loadings/y_loadings 等，
    # coef 为标准化尺度下的回归系数矩阵（p×q，即 ŷ = X·coef + 截距，旧版 sklearn 的 coef_ 约定）
    function pls_fit(X0::AbstractMatrix, Y0::AbstractMatrix, ncomp::Int; scale = true, max_iter = 500, tol = 1e-6)
        n, p = size(X0)
        q = size(Y0, 2)
        x_mean = vec(mean(X0, dims = 1))
        y_mean = vec(mean(Y0, dims = 1))
        X = X0 .- x_mean'
        Y = Y0 .- y_mean'
        if scale
            x_std = vec(std(X, dims = 1; corrected = true)); x_std[x_std .== 0] .= 1.0
            y_std = vec(std(Y, dims = 1; corrected = true)); y_std[y_std .== 0] .= 1.0
            X = X ./ x_std'
            Y = Y ./ y_std'
        else
            x_std = ones(p); y_std = ones(q)
        end
        Xk = copy(X); Yk = copy(Y)
        Wx = zeros(p, ncomp); Wy = zeros(q, ncomp)
        Tx = zeros(n, ncomp); Ty = zeros(n, ncomp)
        Px = zeros(p, ncomp); Py = zeros(q, ncomp)
        for k in 1:ncomp
            epsx = eps(Float64)
            for j in 1:q
                all(abs.(Yk[:, j]) .< 10 * epsx) && (Yk[:, j] .= 0.0)
            end
            y_score = nothing
            for j in 1:q
                if any(abs.(Yk[:, j]) .> epsx)
                    y_score = Yk[:, j]
                    break
                end
            end
            y_score === nothing && error("y residual is constant")
            # 幂法求 XᵀY 的首对奇异向量（sklearn 的 _get_first_singular_vectors_power_method）
            w_old = fill(100.0, p)
            w = zeros(p); v = zeros(q)
            for it in 1:max_iter
                w = (Xk' * y_score) / dot(y_score, y_score)
                w /= sqrt(dot(w, w)) + epsx
                x_score = Xk * w
                v = (Yk' * x_score) / dot(x_score, x_score)
                y_score = (Yk * v) / (dot(v, v) + epsx)
                diff = w .- w_old
                if dot(diff, diff) < tol || q == 1
                    break
                end
                w_old = w
            end
            # sklearn 的 _svd_flip_1d：令权向量绝对值最大分量为正，符号同步给 v
            jm = argmax(abs.(w))
            sgn = sign(w[jm])
            w .*= sgn
            v .*= sgn
            t = Xk * w
            Tx[:, k] .= t
            Ty[:, k] .= (Yk * v) / dot(v, v)
            denom = dot(t, t)
            xl = (Xk' * t) / denom
            Xk = Xk .- t * xl'
            yl = (Yk' * t) / denom
            Yk = Yk .- t * yl'
            Wx[:, k] .= w
            Wy[:, k] .= v
            Px[:, k] .= xl
            Py[:, k] .= yl
        end
        x_rotations = Wx * pinv(Px' * Wx)
        y_rotations = Wy * pinv(Py' * Wy)
        coef = ((x_rotations * Py') .* y_std') ./ x_std
        predict = Xn -> (Xn .- x_mean') * coef .+ y_mean'
        return (; x_scores = Tx, y_scores = Ty, x_loadings = Px, y_loadings = Py,
                x_weights = Wx, y_weights = Wy, x_rotations, y_rotations,
                coef, x_mean, y_mean, predict)
    end

    # 对应 cross_val_predict(pls, X, Y) + mean_squared_error(Y, Y_cv)：
    # 默认 KFold(5, shuffle=False)：按样本顺序均分（前 n mod 5 折多 1 个），逐折用训练集拟合、测试集预测，
    # 最后对全部单元格求平方误差均值
    function cv_mse(X::AbstractMatrix, Y::AbstractMatrix, ncomp::Int; n_splits = 5)
        n = size(X, 1)
        sizes = [div(n, n_splits) + (i <= n % n_splits ? 1 : 0) for i in 1:n_splits]
        ypred = similar(Y, Float64)
        start = 0
        for s in 1:n_splits
            te = (start+1):(start+sizes[s])
            tr = vcat(1:start, (start+sizes[s]+1):n)
            m = pls_fit(X[tr, :], Y[tr, :], ncomp)
            ypred[te, :] .= m.predict(X[te, :])
            start += sizes[s]
        end
        return sum(abs2, Y .- ypred) / length(ypred)
    end
end

# ╔═╡ cbd6dc80-f972-11f1-b93d-c7b10b924bfd
md"""
## 全局绘图配置

用 CairoMakie 的 `set_theme!` 统一字号为 15 并指定中文字体（SimHei），保证后续回归系数柱状图与“预测—观测”散点图的中文标签正常显示（对应 matplotlib 的 `font.family="SimHei"`、`font.size=15`）。
"""

# ╔═╡ cbd6dc80-f972-11f1-8341-29784c2018fe
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize = 15, fonts = (; regular = cjk, bold = cjk))
    nothing
end

# ╔═╡ cbd6dc80-f972-11f1-aafd-7785fbb0c22f
md"""
## 11.1  偏最小二乘回归的成分数选择与回归系数

读取 `data/13_1.txt`，先求均值 `mu`、标准差 `s`，再用 `zscore` 标准化得 `d`，前三列为自变量 $X$、后三列为因变量 $Y$。对成分数 $1\sim n$ 逐一做交叉验证（5 折）计算均方误差 `rmse`，取其最小值给出建议成分数（源程序 ex13_1.py）。随后拟合两成分 PLS 模型 `md`，输出 $X/Y$ 的成分得分 `xd/yd`、用 `pinv` 求得的自变量与因变量成分系数 `zx/zy`、主成分载荷 `xzh/yzh` 及标准化回归系数 `beta2`（保留 4 位）；再按均值/标准差把标准化系数换算成原始尺度的回归系数矩阵 `beta3`（首行为截距项），构造设计矩阵 `aa` 求出预测值 `yh`。最后绘制按三个因变量分组的回归系数柱状图（横轴标注“单杠/弯曲/跳高”），并给出各因变量的“预测—观测”散点及 $y=x$ 对角参照线。
注：现代 sklearn 的 `PLSRegression.coef_` 形状为 `(n_targets, n_features)`，而本程序（及 11.2 的换算公式）按 `(n_features, n_targets)` 使用；`pls_fit` 的 `coef` 采用后一种约定（即 sklearn `coef_` 的转置），故打印的 `beta2` 与新版 sklearn 直接输出互为转置，而 `beta3`、`yh` 与图形符合书中原意。原程序用两个画布分别画柱状图与三幅散点图，这里合并到同一画布的上下两行（上：柱状图，下：三个散点图）。
"""

# ╔═╡ cbd6dc80-f972-11f1-b1ed-a31b7b206ab2
let
    d0 = readdlm(datapath("13_1.txt"))
    N = size(d0, 1)
    mu = vec(mean(d0, dims = 1))
    s = vec(std(d0, dims = 1; corrected = true))
    d = zscore1(d0)
    a = d[:, 1:3]
    b = d[:, 4:6]
    n = size(a, 2)
    m = size(b, 2)
    rmse = [cv_mse(a, b, i) for i in 1:n]
    println("均方误差：\n", rmse)
    println("建议的成分个数: ", argmin(rmse))
    md = pls_fit(a, b, 2)
    xd = md.x_scores
    yd = md.y_scores
    zx = pinv(a) * xd
    println("自变量的成分系数 (列）：\n", zx)
    zy = pinv(b) * yd
    println("因变量的成分系数 (列)：\n", zy)
    xzh = md.x_loadings
    yzh = md.y_loadings
    println("x 主成分回归 (行)：\n", xzh)
    println("\n------")
    println("y 主成分回归 (行)：\n", yzh)
    println("\n------")
    beta2 = md.coef
    println("（标准化）y 关于 x 回归系数 (列)：\n", round.(beta2, digits = 4))
    beta3 = zeros(n + 1, m)
    t0 = vec((mu[1:n] ./ s[1:n])' * beta2)
    beta3[1, :] = mu[n+1:end] .- t0 .* s[n+1:end]
    for i in 1:m
        beta3[2:end, i] = s[n+i] ./ s[1:n] .* beta2[:, i]
    end
    println("(原始数据)y 关于 x 回归系数 (列):\n", beta3)
    aa = hcat(ones(N), d0[:, 1:n])
    yh = aa * beta3

    # 上：三个因变量上三个自变量的（标准化）回归系数柱状图；下：三个因变量的预测—观测散点图与 y=x 参照线
    x0 = [1, 2, 3]
    fig = Figure(size = (1100, 760))
    ax = Axis(fig[1, 1:3]; xticks = (x0 .+ 0.1, ["单杠", "弯曲", "跳高"]))
    for (i, col) in enumerate((RGBf(0.122, 0.467, 0.706), RGBf(1.0, 0.498, 0.055), RGBf(0.173, 0.627, 0.173)))
        barplot!(ax, x0 .+ (i - 1) * 0.1, beta2[i, :]; width = 0.1, color = col, gap = 0)
    end
    b0 = d0[:, 4:6]
    mb = vec(maximum(b0, dims = 1))
    for (j, mk) in enumerate((:circle, :star5, :pentagon))
        axs = Axis(fig[2, j]; xlabel = "预测数据", ylabel = "观测数据")
        scatter!(axs, yh[:, j], d0[:, 3+j]; marker = mk, color = RGBf(0.122, 0.467, 0.706))
        lines!(axs, [0, mb[j]], [0, mb[j]]; color = RGBf(1.0, 0.498, 0.055))
    end
    fig
end

# ╔═╡ cbd6dc80-f972-11f1-886c-472e4d730789
md"""
## 11.2  偏最小二乘回归系数（标准化与原始尺度）

读取 `data/13_2.txt`，求均值、标准差并用 `zscore` 标准化；前七列为自变量、其后四列为因变量。用交叉验证（5 折）均方误差在 $1\sim n$ 个成分中选择并给出建议成分数（源程序 ex13_2.py）。拟合两成分 PLS 后输出标准化数据的回归系数 `coef`，并按均值/标准差换算为原始尺度的回归系数 `b0`（首行为截距项）。与 11.1 相同，`coef` 取 `(n_features, n_targets)` 约定（现代 sklearn 的 `coef_` 为其转置，原 Python 代码按转置约定会在 7×4 的系数上触发形状错误）；换算公式与原程序一致，得到 `b0` 为 $8\times 4$ 矩阵。
"""

# ╔═╡ cbd6dc80-f972-11f1-b6ad-cd7a7289b044
let
    d0 = readdlm(datapath("13_2.txt"))
    mu = vec(mean(d0, dims = 1))
    s = vec(std(d0, dims = 1; corrected = true))
    d = zscore1(d0)
    a = d[:, 1:7]
    b = d[:, 8:end]
    n = size(a, 2)
    m = size(b, 2)
    mse = [cv_mse(a, b, i) for i in 1:n]
    println("均方误差：\n", mse)
    println("建议的成分个数: ", argmin(mse))
    md = pls_fit(a, b, 2)
    bcoef = md.coef
    println("标准化数据的回归系数 (列)：\n", bcoef)
    b0 = zeros(n + 1, m)
    t0 = vec((mu[1:n] ./ s[1:n])' * bcoef)
    b0[1, :] = mu[n+1:end] .- t0 .* s[n+1:end]
    for i in 1:m
        b0[2:end, i] = s[n+i] ./ s[1:n] .* bcoef[:, i]
    end
    println("(原始数据)y 关于 x 回归系数 (列):\n", b0)
end

# ╔═╡ Cell order:
# ╟─cbd6dc80-f972-11f1-9ee8-e56efb607465
# ╠═cbd6dc80-f972-11f1-aa02-096a3a56db7a
# ╟─cbd6dc80-f972-11f1-b93d-c7b10b924bfd
# ╠═cbd6dc80-f972-11f1-8341-29784c2018fe
# ╟─cbd6dc80-f972-11f1-aafd-7785fbb0c22f
# ╠═cbd6dc80-f972-11f1-b1ed-a31b7b206ab2
# ╟─cbd6dc80-f972-11f1-886c-472e4d730789
# ╠═cbd6dc80-f972-11f1-b6ad-cd7a7289b044

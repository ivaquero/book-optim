### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd66750-f972-11f1-a4a3-7dd501e331ec
md"""
## 依赖导入

本例集合演示降维与因子分析：用 `sklearn.decomposition.PCA` 做主成分分析（标准化、贡献率、主成分回归、核主成分综合评价），用 `factor_analyzer.FactorAnalyzer` 做 varimax 旋转的因子分析与因子得分评价。Julia 侧用 `LinearAlgebra` 的 `svd`/`eigen` 按 sklearn PCA 的算法（中心化 + SVD + `svd_flip` 符号约定）实现 `pca_fit`，用 `Ipopt` 实现 `FactorAnalyzer` 的最小残差（minres）因子提取与 varimax 旋转（`fa_fit`），用 `XLSX`/`DelimitedFiles` 读写数据。
"""

# ╔═╡ cbd66750-f972-11f1-8fba-33a75139be61
begin
    using LinearAlgebra, Statistics
    using DelimitedFiles
    using XLSX
    using Ipopt

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    # scipy.stats.zscore(ddof=1)：按列标准化（除以 n-1 样本标准差）
    zscore1(X::AbstractMatrix) = (X .- mean(X, dims = 1)) ./ std(X, dims = 1; corrected = true)

    # sklearn.decomposition.PCA（精确 SVD 解）：
    # 中心化后做 SVD，特征值 = S²/(n-1)；按 svd_flip(u_based_decision=False) 使每个主成分
    # 绝对值最大的分量为正（sklearn 的确定性符号约定），components 的每行是一个主成分
    function pca_fit(X::AbstractMatrix)
        n = size(X, 1)
        Xc = X .- mean(X, dims = 1)
        F = svd(Xc)
        U, S, Vt = F.U, F.S, F.Vt
        for i in axes(Vt, 1)
            j = argmax(abs.(Vt[i, :]))
            if Vt[i, j] < 0
                U[:, i] .*= -1
                Vt[i, :] .*= -1
            end
        end
        ev = S .^ 2 ./ (n - 1)
        return (; components = Vt, explained_variance = ev, explained_variance_ratio = ev ./ sum(ev))
    end

    # ---------------- 因子分析：minres 提取 + varimax 旋转（复现 factor_analyzer.FactorAnalyzer） ----------------
    # 目标函数：相关阵对角元换成 1 - psi 后，前 nf 个特征对重构载荷 L，残差平方和 ||C - LLᵀ||²_F
    function uls_objective(psi::AbstractVector, corr::AbstractMatrix, nf::Int)
        C = copy(corr)
        p = length(psi)
        for i in 1:p
            C[i, i] = 1 - psi[i]
        end
        F = eigen(Symmetric(C))
        vals = max.(F.values[p-nf+1:p], eps(Float64) * 100)
        V = F.vectors[:, p-nf+1:p]
        L = V * Diagonal(sqrt.(vals))
        return sum(abs2, C .- L * L')
    end

    # 盒约束最小化：Ipopt（limited-memory 拟牛顿，对应 scipy 的 L-BFGS-B），梯度用中心差分
    function minimize_box(f, x0::Vector{Float64}, lb::Vector{Float64}, ub::Vector{Float64})
        n = length(x0)
        grad! = function (x, g)
            h = 1e-6
            for i in 1:n
                xp = copy(x); xm = copy(x)
                xp[i] += h; xm[i] -= h
                g[i] = (f(xp) - f(xm)) / (2h)
            end
            return nothing
        end
        prob = Ipopt.CreateIpoptProblem(n, lb, ub, 0, Float64[], Float64[],
                                        0, 0, f, (x, g) -> nothing, grad!,
                                        (x, rows, cols, values) -> nothing, nothing)
        Ipopt.AddIpoptIntOption(prob, "print_level", 0)
        Ipopt.AddIpoptStrOption(prob, "sb", "yes")
        Ipopt.AddIpoptStrOption(prob, "hessian_approximation", "limited-memory")
        Ipopt.AddIpoptIntOption(prob, "max_iter", 1000)
        Ipopt.AddIpoptNumOption(prob, "tol", 1e-9)
        Ipopt.IpoptSolve(prob)
        return prob.x, prob.obj_val, prob.status
    end

    # varimax 正交旋转：Kaiser 归一化、power=4、max_iter=500、tol=1e-5，与 factor_analyzer.Rotator._varimax 一致
    function varimax(loadings::AbstractMatrix; normalize = true, max_iter = 500, tol = 1e-5)
        X = copy(loadings)
        nr, nc = size(X)
        nc < 2 && return X
        if normalize
            nrm = sqrt.(sum(abs2, X, dims = 2))
            Xn = X ./ nrm
        else
            nrm = ones(nr)
            Xn = X
        end
        R = Matrix{Float64}(I, nc, nc)
        d = 0.0
        for _ in 1:max_iter
            old_d = d
            basis = Xn * R
            diagonal = vec(sum(abs2, basis, dims = 1))
            transformed = Xn' * (basis .^ 3 .- basis * Diagonal(diagonal) ./ nr)
            F = svd(transformed)
            R = F.U * F.Vt
            d = sum(F.S)
            d < old_d * (1 + tol) && break
        end
        Xr = Xn * R
        if normalize
            Xr = Xr .* nrm
        end
        return Xr
    end

    # 对应 FactorAnalyzer(nf, rotation="varimax", method="minres")：
    # 以 SMC（1 - 1/(R⁻¹)_ii）为初值 → Ipopt 极小化 ULS 目标 → 归一化求载荷 → varimax 旋转
    # → 列符号对齐（列和为正）→ 按因子方差降序重排。components 为载荷的转置（因子×变量）。
    function fa_fit(X::AbstractMatrix, nf::Int; rotation = "varimax", bounds = (0.005, 1.0))
        p = size(X, 2)
        corr = Matrix{Float64}(cor(X))
        smc = 1 .- 1 ./ diag(inv(corr))
        psi, obj, status = minimize_box(psi -> uls_objective(psi, corr, nf),
                                        vec(1 .- smc), fill(bounds[1], p), fill(bounds[2], p))
        C = copy(corr)
        for i in 1:p
            C[i, i] = 1 - psi[i]
        end
        F = eigen(Symmetric(C))
        vals = max.(F.values[p-nf+1:p], 0.0)
        L = F.vectors[:, p-nf+1:p] * Diagonal(sqrt.(vals))
        rotation == "varimax" && (L = varimax(L))
        for j in 1:nf
            sum(L[:, j]) < 0 && (L[:, j] .*= -1)
        end
        ord = sortperm(vec(sum(abs2, L, dims = 1)), rev = true)
        L = L[:, ord]
        return (; loadings = L, components = L', psi, obj, status)
    end
end

# ╔═╡ cbd66750-f972-11f1-86eb-9dfc4aead8e8
md"""
## 10.1  PCA 拟合与主成分系数

读取 `data/12_1.txt`，用 `zscore(ddof=1)` 标准化后 `PCA().fit`，输出特征值 `explained_variance_`、各主成分贡献率与主成分系数（每行一个主成分）。再按各主成分系数之和的符号统一方向（和为负则乘以 $-1$），输出调整后的主成分系数（源程序 ex12_1.py）。Julia 侧 `pca_fit` 对标准化数据做精确 SVD（对应 sklearn 的 `svd_solver="full"`），特征值为奇异值平方除以 $n-1$，并按 sklearn 的 `svd_flip(u_based_decision=False)` 约定使每个主成分绝对值最大的分量为正，结果与 sklearn 一致。
"""

# ╔═╡ cbd66750-f972-11f1-a605-0f83383d1dde
let
    a = readdlm(datapath("12_1.txt"))
    b = zscore1(a)
    md = pca_fit(b)
    println("特征值为：", md.explained_variance)
    println("各主成分贡献率：", md.explained_variance_ratio)
    xs1 = md.components
    println("各主成分系数:\n", xs1)
    check = sum(xs1, dims = 2)
    xs2 = xs1 .* sign.(check)
    println("调整后的主成分系数：", xs2)
end

# ╔═╡ cbd66750-f972-11f1-8c4b-8ddc8bd19d4b
md"""
## 10.2  主成分回归

读取 `data/12_2.txt`，逐列求均值、标准差（$n-1$）并标准化 `b`（去掉最后一列因变量），对其做 `PCA`，输出特征值、贡献率、主成分系数与累积贡献率。取前 3 个主成分得 `f`；分别用原始数据与主成分做带截距的最小二乘回归，再把主成分回归系数换算回原始变量（常数项 `xs40`、其他系数 `xs4`），并比较两种回归的残差方差 `mse_resid`（源程序 ex12_2.py）。注：原 Python 用 `sm.formula.ols("y~x", ...)`（字典数据 + 二维数组），在新版 statsmodels 下 `params` 为带名字的 Series，原代码的 `xs3[0]` 会报 KeyError；Julia 侧直接以最小二乘 `X \ y` 求解，两者数值等价。
"""

# ╔═╡ cbd66750-f972-11f1-b92c-6b56d261ac97
let
    a = readdlm(datapath("12_2.txt"))
    mu = vec(mean(a, dims = 1))
    s = vec(std(a, dims = 1; corrected = true))
    b = (a .- mu') ./ s'
    r = cor(b[:, 1:end-1])
    md1 = pca_fit(b[:, 1:end-1])
    println("特征值为：", md1.explained_variance)
    println("各主成分贡献率：", md1.explained_variance_ratio)
    xs = md1.components
    println("主成分系数：\n", round.(xs, digits = 4))
    println("累积贡献率：", cumsum(md1.explained_variance_ratio))
    n = 3
    f = b[:, 1:end-1] * xs[1:n, :]'
    y = a[:, end]
    # 直接回归 y ~ x（含截距）
    X2 = hcat(ones(size(a, 1)), a[:, 1:end-1])
    c2 = X2 \ y
    mse2 = sum(abs2, y - X2 * c2) / (size(a, 1) - size(X2, 2))
    # 主成分回归 y ~ z（含截距）
    X3 = hcat(ones(size(a, 1)), f)
    xs3 = X3 \ y
    mse3 = sum(abs2, y - X3 * xs3) / (size(a, 1) - size(X3, 2))
    xs40 = xs3[1] - sum(vec(xs3[2:end]' * xs[1:n, :]) .* mu[1:end-1] ./ s[1:end-1])
    xs4 = vec(xs3[2:end]' * xs[1:n, :]) ./ s[1:end-1]
    println("回归方程的常数项：", round(xs40, digits = 4))
    println("回归方程的其他系数：", round.(xs4, digits = 4))
    println("直接回归的残差方差：", mse2)
    println("主成分回归的残差方差：", mse3)
end

# ╔═╡ cbd66750-f972-11f1-a7e5-136885982b22
md"""
## 10.3  主成分与核主成分综合评价

读取 `data/12_3.xlsx` 标准化。上半做普通 `PCA`：取前 4 个主成分，按贡献率加权得综合得分 `g1`，用 `argsort` 给出从大到小的名次 `ind11`。下半为核主成分分析：构造多项式核 $K_{ij}=(1+c_i\cdot c_j)^3$ 并中心化得 $K_w = K - K I_n - I_n K + I_n K I_n$（$I_n$ 为元素全为 $1/n$ 的矩阵），对其做 `PCA`、取前 2 主成分加权得 `g2` 并输出名次（源程序 ex12_3.py）。
"""

# ╔═╡ cbd66750-f972-11f1-b975-b166d8e62a9c
let
    a = Matrix{Float64}(XLSX.readxlsx(datapath("12_3.xlsx"))[1][:])
    b = a
    c = zscore1(b)
    md1 = pca_fit(c)
    println("特征值为：", md1.explained_variance)
    r1 = md1.explained_variance_ratio
    println("各主成分贡献率：", r1)
    xs1 = md1.components
    println("主成分系数：\n", round.(xs1, digits = 4))
    println("累积贡献率：", cumsum(r1))
    n1 = 4
    df1 = c * xs1[1:n1, :]'
    g1 = df1 * r1[1:n1]
    println("主成分评价得分", round.(g1, digits = 4))
    ind1 = sortperm(-g1)
    ind11 = zeros(15)
    ind11[ind1] .= 1:15
    println("排序结果：", ind11)
    println("---------------")
    n = size(b, 1)
    K = [(1 + dot(c[i, :], c[j, :]))^3 for i in 1:n, j in 1:n]
    In = ones(n, n) / n
    Kw = K - K * In - In * K + In * K * In
    md2 = pca_fit(Kw)
    println("特征值为：", md2.explained_variance)
    r2 = md2.explained_variance_ratio
    println("各主成分贡献率：", r2)
    xs2 = md2.components
    println("主成分系数：\n", round.(xs2, digits = 4))
    println("累积贡献率：", cumsum(r2))
    n2 = 2
    df2 = Kw * xs2[1:n2, :]'
    g2 = df2 * r2[1:n2]
    println("核主成分评价得分：", round.(g2))
    ind2 = sortperm(-g2)
    ind22 = zeros(15)
    ind22[ind2] .= 1:15
    println("排序结果：", ind22)
end

# ╔═╡ cbd66750-f972-11f1-be53-b1d47caecac3
md"""
## 10.4  因子分析主成分解与载荷矩阵

给定相关系数阵 `r`，求特征值/特征向量，按广播 $A_0=\text{vec}\cdot\sqrt{\text{val}}$（第 $j$ 列乘以 $\sqrt{\lambda_j}$）得载荷矩阵；读取公共因子个数 `num`（原程序由键盘 `int(input(...))` 输入，Pluto 中改为直接设定），截取载荷阵前 `num` 列得 `A`，计算各变量的信息贡献（逐列平方和 `Ac`）与共同度（逐行平方和 `Ar`）（源程序 ex12_4.py）。注：`np.linalg.eig` 对对称阵也走一般 eigen 例程，特征值的排列顺序与特征向量符号取决于 LAPACK 实现；Julia 侧用 `eigen(Symmetric(r))` 并按特征值从大到小排序（即取贡献最大的公共因子），故载荷矩阵的列顺序/符号可能与 Python 打印不同，但 `Ac`、`Ar` 的数值相同。
"""

# ╔═╡ cbd66750-f972-11f1-b037-c9be05be9c37
let
    r = [1 1/5 -1/5; 1/5 1 -2/5; -1/5 -2/5 1]
    F = eigen(Symmetric(r))
    perm = sortperm(F.values, rev = true)
    val = F.values[perm]
    V = F.vectors[:, perm]
    A0 = V .* sqrt.(val)'
    println("特征值:", val, "\n载荷矩阵：\n", A0, "\n----------")
    num = 2  # 原代码为 num = int(input("请输入选择公共因子的个数："))
    A = A0[:, 1:num]
    Ac = vec(sum(A .^ 2, dims = 1))
    Ar = vec(sum(A .^ 2, dims = 2))
    println("对x的贡献为：", Ac)
    println("共同度为：", Ar)
end

# ╔═╡ cbd66750-f972-11f1-a2d7-8575667558f5
md"""
## 10.5  因子分析与 varimax 旋转（载荷矩阵 `fa.loadings_`）

读取 `data/12_5_1.txt` 标准化、求相关阵 `r` 及其特征值贡献率（`sorted(rate, reverse=True)` 降序打印）。用 `FactorAnalyzer(3, rotation="varimax")` 拟合，取载荷矩阵 `A = fa.loadings_`，计算信息贡献 `gx`、特殊方差 `s2 = 1 -` 行平方和、因子得分系数 $S_2^{-1}A(A^TS_2^{-1}A)^{-1}$（$S_2=\mathrm{diag}(s_2)$）与因子得分 `df = d·F`，按 $pj = df\cdot gx/\sum gx$ 得综合评价值并排名，最后把 `r`、`df`、`pj` 写入 `data/12_5_2.xlsx` 的 Sheet1–Sheet3（源程序 ex12_5_1.py）。
Julia 侧 `fa_fit` 复现 `FactorAnalyzer` 默认的 minres 提取：以 SMC（$1-1/(R^{-1})_{ii}$）为初值，用 Ipopt（limited-memory 拟牛顿，对应 L-BFGS-B）在 $[0.005,1]$ 内极小化“相关阵对角元换成 $1-\psi_i$ 后由前 3 个特征对重构载荷的残差平方和”，再做 Kaiser 归一化的 varimax 迭代旋转，最后统一列符号（列和为正）并按因子方差降序排列。`eigen` 的特征值按升序返回，而 numpy 的 `eig` 顺序由 LAPACK 决定，故首行“特征值”的排列可能不同（贡献率已降序，不受影响）。
"""

# ╔═╡ cbd66750-f972-11f1-a570-b708a7fe226a
let
    c = readdlm(datapath("12_5_1.txt"))
    d = zscore1(c)
    r = cor(d)
    val = eigvals(Symmetric(r))
    cs = cumsum(val)
    rate = val ./ cs[end]
    srate = sort(rate, rev = true)
    println("特征值为：", val, "\n贡献率为：", srate)
    fa = fa_fit(d, 3)
    A = fa.loadings
    gx = vec(sum(abs2, A, dims = 1))
    s2 = 1 .- vec(sum(abs2, A, dims = 2))
    ss = inv(Diagonal(s2))
    f = ss * A * inv(A' * ss * A)
    df = d * f
    pj = df * gx / sum(gx)
    println("载荷矩阵为：\n", round.(A, digits = 4))
    println("特殊方差为：", round.(s2, digits = 4))
    println("各因子的方差贡献：", round.(gx, digits = 4))
    println("评价值为：\n", pj)
    ind0 = sortperm(-pj)
    ind = zeros(17)
    ind[ind0] .= 1:17
    println("排名次序为：", ind)
    # 写入 data/12_5_2.xlsx：Sheet1 为相关阵 r（带索引/表头），Sheet2 为因子得分 df，Sheet3 为综合评价值 pj
    XLSX.openxlsx(datapath("12_5_2.xlsx"), mode = "w") do xf
        sh1 = xf[1]
        XLSX.rename!(sh1, "Sheet1")
        for j in axes(r, 2)
            sh1[1, j+1] = j - 1
        end
        for i in axes(r, 1)
            sh1[i+1, 1] = i - 1
            for j in axes(r, 2)
                sh1[i+1, j+1] = r[i, j]
            end
        end
        XLSX.addsheet!(xf, "Sheet2")
        sh2 = xf["Sheet2"]
        for j in axes(df, 2)
            sh2[1, j] = j - 1
        end
        for i in axes(df, 1), j in axes(df, 2)
            sh2[i+1, j] = df[i, j]
        end
        XLSX.addsheet!(xf, "Sheet3")
        sh3 = xf["Sheet3"]
        sh3[1, 1] = 0
        for i in eachindex(pj)
            sh3[i+1, 1] = pj[i]
        end
    end
end

# ╔═╡ cbd66750-f972-11f1-b003-373f1b21ccd0
md"""
同一数据的第二种写法：改用 `fa.components_.T` 作为载荷矩阵 `A`，其余信息贡献 `gx`、特殊方差 `s2`、因子得分 `df` 与综合评价值 `pj` 的计算相同，输出载荷矩阵、特殊方差并计算得分 `pj`（源程序 ex12_5.py）。注：已发布的 `factor_analyzer` 各版本均无 `components_` 属性（原代码在此库上会报 AttributeError）；Julia 侧令 `fa.components` 为载荷矩阵的转置（因子×变量），故 `A = fa.components'` 与原意一致，等于上一格的 `loadings_`，只是打印时不取整。
"""

# ╔═╡ cbd66750-f972-11f1-8e36-49fb849a45bc
let
    c = readdlm(datapath("12_5_1.txt"))
    d = zscore1(c)
    r = cor(d)
    val = eigvals(Symmetric(r))
    cs = cumsum(val)
    rate = val ./ cs[end]
    println("特征值为：", val, "\n贡献率为：", rate)
    fa = fa_fit(d, 3)
    A = fa.components'
    gx = vec(sum(abs2, A, dims = 1))
    s2 = 1 .- vec(sum(abs2, A, dims = 2))
    ss = inv(Diagonal(s2))
    df = d * ss * A * inv(A' * ss * A)
    println("载荷矩阵为：\n", A)
    println("特殊方差为：\n", s2)
    pj = df * gx / sum(gx)
end

# ╔═╡ Cell order:
# ╟─cbd66750-f972-11f1-a4a3-7dd501e331ec
# ╠═cbd66750-f972-11f1-8fba-33a75139be61
# ╟─cbd66750-f972-11f1-86eb-9dfc4aead8e8
# ╠═cbd66750-f972-11f1-a605-0f83383d1dde
# ╟─cbd66750-f972-11f1-8c4b-8ddc8bd19d4b
# ╠═cbd66750-f972-11f1-b92c-6b56d261ac97
# ╟─cbd66750-f972-11f1-a7e5-136885982b22
# ╠═cbd66750-f972-11f1-b975-b166d8e62a9c
# ╟─cbd66750-f972-11f1-be53-b1d47caecac3
# ╠═cbd66750-f972-11f1-b037-c9be05be9c37
# ╟─cbd66750-f972-11f1-a2d7-8575667558f5
# ╠═cbd66750-f972-11f1-a570-b708a7fe226a
# ╟─cbd66750-f972-11f1-b003-373f1b21ccd0
# ╠═cbd66750-f972-11f1-8e36-49fb849a45bc

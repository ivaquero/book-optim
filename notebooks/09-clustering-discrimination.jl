### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd5f220-f972-11f1-af86-0d2f40b38366
md"""
## 依赖导入

本例演示聚类与判别分析：系统聚类（`scipy.cluster.hierarchy`：`linkage`/`dendrogram`/`fcluster`，含马氏距离法）、K 均值聚类（`sklearn.cluster.KMeans`）、用轮廓系数与肘部法则选 K、判别分析（马氏距离判别、`sklearn` 的 `LinearDiscriminantAnalysis` 及交叉验证）。Julia 侧用 `Clustering` 做 K 均值与轮廓系数，用 `XLSX`、`DelimitedFiles` 读数据，用 `CairoMakie` 绘图；`Clustering` 没有直接对应的 `linkage`/`fcluster`/`dendrogram` 与 `LinearDiscriminantAnalysis`，因此在辅助单元里按 scipy/sklearn 的算法实现（`linkage_from_matrix`、`fcluster_maxclust`、`dendrogram_plot`、`lda_fit`），并用 `Clustering.kmeans` 多次随机初始化取最优近似 sklearn 的 `n_init`。9.3 中读取用户输入的类数原为 `int(input(...))`，Pluto 中改为直接设定变量 `n0`。
"""

# ╔═╡ cbd5f220-f972-11f1-b98a-adb201e2d558
begin
    using CairoMakie
    using LinearAlgebra, Statistics, Random
    using DelimitedFiles
    using DataFrames
    using Clustering, Distances
    using XLSX

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    # 下标数字与 ω 标签（与 matplotlib 的 $\omega_i$ 对应）
    const SUBS = ['₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉']
    omega(i::Integer) = i <= 9 ? "ω" * string(SUBS[i]) : "ω" * string(i)

    # ---------------- 系统聚类：与 scipy.cluster.hierarchy 等价的凝聚层次聚类 ----------------
    # 输入对称距离矩阵 D，返回 (n-1)×4 的 Z 矩阵：
    # 第 1、2 列（0 起编号）为合并的两个簇，第 3 列为合并距离，第 4 列为新簇的样本数
    function linkage_from_matrix(d::AbstractMatrix, method::Symbol)
        n = size(d, 1)
        Z = zeros(n - 1, 4)
        active = collect(1:n)
        D = zeros(2n - 1, 2n - 1)
        D[1:n, 1:n] .= d
        sizes = ones(Int, 2n - 1)
        for step in 1:n-1
            best = Inf; bi = 0; bj = 0
            act = sort(active)
            for ii in firstindex(act):lastindex(act)-1, jj in (ii+1):lastindex(act)
                v = D[act[ii], act[jj]]
                if v < best
                    best = v; bi = act[ii]; bj = act[jj]
                end
            end
            newid = n + step
            Z[step, 1] = bi - 1
            Z[step, 2] = bj - 1
            Z[step, 3] = best
            sizes[newid] = sizes[bi] + sizes[bj]
            Z[step, 4] = sizes[newid]
            filter!(x -> x != bi && x != bj, active)
            push!(active, newid)
            for c in active
                c == newid && continue
                if method == :single
                    D[newid, c] = D[c, newid] = min(D[bi, c], D[bj, c])
                elseif method == :complete
                    D[newid, c] = D[c, newid] = max(D[bi, c], D[bj, c])
                elseif method == :average
                    D[newid, c] = D[c, newid] = (sizes[bi] * D[bi, c] + sizes[bj] * D[bj, c]) / (sizes[bi] + sizes[bj])
                end
            end
        end
        return Z
    end

    # 把 condensed 距离向量（上三角按行排列）还原为对称距离矩阵
    function squareform(d::AbstractVector, n::Integer)
        D = zeros(n, n); k = 0
        for i in 1:n-1, j in i+1:n
            k += 1
            D[i, j] = D[j, i] = d[k]
        end
        return D
    end

    # 欧氏距离矩阵（X 的每一行是一个样本）
    function pdist_euclid(X::AbstractMatrix)
        n = size(X, 1)
        d = [begin
                 s = 0.0
                 for k in axes(X, 2)
                     s += (X[i, k] - X[j, k])^2
                 end
                 sqrt(s)
             end for i in 1:n-1 for j in i+1:n]
        return squareform(d, n)
    end

    # 对应 scipy 的 fcluster(..., t, criterion="maxclust")：只取前 n-t 次合并，得到至多 t 类
    function fcluster_maxclust(Z, t::Integer)
        n = size(Z, 1) + 1
        parent = collect(1:(2n - 1))
        function find(x)
            while parent[x] != x
                x = parent[x]
            end
            return x
        end
        for r in 1:(n - t)
            ri = find(round(Int, Z[r, 1]) + 1)
            rj = find(round(Int, Z[r, 2]) + 1)
            parent[rj] = ri
            parent[n + r] = ri
        end
        roots = [find(i) for i in 1:n]
        uniq = unique(roots)
        return [findfirst(==(r), uniq) for r in roots]
    end

    # 谱系图：按 Z 矩阵递归定叶节点位置，画 U 形连线并标注叶标签
    function dendrogram_plot(Z, labels; ylabel = "距离")
        n = size(Z, 1) + 1
        N = 2n - 1
        left = zeros(Int, N); right = zeros(Int, N); height = zeros(N)
        for r in 1:n-1
            idx = n + r
            left[idx] = round(Int, Z[r, 1]) + 1
            right[idx] = round(Int, Z[r, 2]) + 1
            height[idx] = Z[r, 3]
        end
        xpos = zeros(N); order = Int[]
        function dfs(idx)
            if idx <= n
                push!(order, idx)
                xpos[idx] = length(order)
            else
                dfs(left[idx]); dfs(right[idx])
                xpos[idx] = 0.5 * (xpos[left[idx]] + xpos[right[idx]])
            end
        end
        dfs(2n - 1)
        segs = Point2f[]
        for r in 1:n-1
            idx = n + r
            hn = height[idx]
            for ch in (left[idx], right[idx])
                push!(segs, Point2f(xpos[ch], height[ch]))
                push!(segs, Point2f(xpos[ch], hn))
            end
            push!(segs, Point2f(xpos[left[idx]], hn))
            push!(segs, Point2f(xpos[right[idx]], hn))
        end
        fig = Figure(size = (700, 420))
        ax = Axis(fig[1, 1]; ylabel = ylabel,
                  xticks = (xpos[order], string.(labels[order])),
                  xticklabelrotation = π / 4, xticklabelsize = 12, yticklabelsize = 12,
                  xgridvisible = false, ygridvisible = false)
        linesegments!(ax, segs; color = :black, linewidth = 1)
        ylims!(ax, 0, maximum(Z[:, 3]) * 1.05)
        xlims!(ax, 0.5, n + 0.5)
        hideydecorations!(ax)
        hidespines!(ax, :l, :r, :t)
        return fig
    end

    # KMeans：k-means++ 初始化，重复 nstart 次取组内平方和（totalcost）最小者
    # X 为 d×n 矩阵（每列一个样本），与 Clustering.kmeans 的输入约定一致
    function kmeans_best(X, k; nstart = 20, seed = 1)
        rng = MersenneTwister(seed)
        best = nothing
        for s in 1:nstart
            r = kmeans(X, k; init = :kmpp, maxiter = 100, rng = rng, tol = 1e-8)
            if best === nothing || r.totalcost < best.totalcost
                best = r
            end
        end
        return best
    end

    # 线性判别分析（二分类），复现 sklearn LinearDiscriminantAnalysis(solver="svd") 的解：
    # coef = S_w^{-1}(μ_{c2}-μ_{c1})，intercept = -½(μ_{c1}+μ_{c2})ᵀ·coef + ln(n2/n1)
    # 其中 c1<c2 为升序的两类，S_w 为按类样本数加权的类内协方差（偏协方差，除以总样本数）
    function lda_fit(X, y)
        cls = sort(unique(y))
        length(cls) == 2 || error("仅支持二分类")
        i0 = findall(==(cls[1]), y); i1 = findall(==(cls[2]), y)
        X0 = X[i0, :]; X1 = X[i1, :]
        n0, n1 = length(i0), length(i1)
        m0 = vec(mean(X0, dims = 1)); m1 = vec(mean(X1, dims = 1))
        S = (n0 * cov(X0; corrected = false) + n1 * cov(X1; corrected = false)) / (n0 + n1)
        coef = vec(inv(S) * (m1 - m0))
        intercept = -0.5 * dot(m0 + m1, coef) + log(n1 / n0)
        predict = Xn -> (score = Xn * coef .+ intercept; [s > 0 ? cls[2] : cls[1] for s in score])
        return (; coef, intercept, cls, predict)
    end

    # StratifiedKFold(2)（不打乱）：每类样本按出现顺序前半入第 1 折、后半入第 2 折
    function stratified_kfold2(y)
        folds = [Int[] for _ in 1:2]
        for c in sort(unique(y))
            idx = findall(==(c), y)
            h = length(idx) ÷ 2
            append!(folds[1], idx[1:h])
            append!(folds[2], idx[h+1:end])
        end
        return folds
    end
end

# ╔═╡ cbd5f220-f972-11f1-a89c-fbe253d8d83f
md"""
## 全局绘图配置

用 CairoMakie 的 `set_theme!` 统一字号为 16 并指定中文字体，保证后续谱系图与曲线图的中文、公式标签正常显示。
"""

# ╔═╡ cbd5f220-f972-11f1-a110-83db4b4a72ce
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize = 16, fonts = (; regular = cjk, bold = cjk))
    nothing
end

# ╔═╡ cbd5f220-f972-11f1-a963-bbad5e5138b8
md"""
## 9.1  系统聚类谱系图（原始数据）

将一维数据 $\{2,3,3.5,7,9\}$ 转为列向量，用 `linkage`（最短距离法，single）做系统聚类，并以 $\omega_1..\omega_5$ 为标签绘制谱系图（dendrogram）（源程序 ex11_1_1.py）。Julia 侧以 `linkage_from_matrix` 复现 `scipy.cluster.hierarchy.linkage` 的合并顺序与高度，以 `dendrogram_plot` 复现谱系图样式（叶节点按合并顺序从左到右排列）。
"""

# ╔═╡ cbd5f220-f972-11f1-b264-834e1aeb129e
let
    a = reshape([2.0, 3, 3.5, 7, 9], 5, 1)
    c = linkage_from_matrix(pdist_euclid(a), :single)
    s = [omega(i) for i in 1:5]
    dendrogram_plot(c, s)
end

# ╔═╡ cbd5f220-f972-11f1-8616-55d218ce93b1
md"""
## 9.1  系统聚类谱系图（距离向量输入）

改为直接由数据两两绝对差 `d` 构成 condensed 距离向量，再由距离做系统聚类，并以 $\omega_1..\omega_n$ 为标签绘制谱系图，作为与列向量输入方式的等价对照（源程序 ex11_1_2.py）。`squareform` 把 condensed 向量还原为对称距离阵后送入同一 `linkage_from_matrix`，所得谱系树与上格完全一致。
"""

# ╔═╡ cbd5f220-f972-11f1-8b69-a149ed1f5b62
let
    a = [2, 3, 3.5, 7, 9]
    n = length(a)
    d = [abs(a[i] - a[j]) for i in 1:n-1 for j in i+1:n]
    c = linkage_from_matrix(squareform(d, n), :single)
    dendrogram_plot(c, [omega(i) for i in 1:n])
end

# ╔═╡ cbd5f220-f972-11f1-b91b-65e0f596bdd2
md"""
## 9.2  标准化后的系统聚类

读取 `data/11_2.txt`，对每一列做 0-1 标准化 `(a - a.min(axis=0)) / (a.max(axis=0) - a.min(axis=0))` 以消除量纲差异，再调用 `linkage`（最短距离法）聚类，并以 $\omega_1..\omega_n$ 为标签绘制谱系图（源程序 ex11_2.py）。
"""

# ╔═╡ cbd5f220-f972-11f1-a38a-17f0476b0c53
let
    a = readdlm(datapath("11_2.txt"))
    n = size(a, 1)
    b = (a .- minimum(a; dims = 1)) ./ (maximum(a; dims = 1) .- minimum(a; dims = 1))
    z = linkage_from_matrix(pdist_euclid(b), :single)
    dendrogram_plot(z, [omega(i) for i in 1:n])
end

# ╔═╡ cbd5f220-f972-11f1-b640-91d9757cf907
md"""
## 9.3  马氏距离系统聚类与类数选择

对 $\{2,3,3.5,7,9\}$ 用 `linkage(a, "complete", "mahalanobis")`（最长距离法 + 马氏距离）聚类并绘制谱系图；随后取类数 `n0`（原程序由键盘 `int(input(...))` 输入，Pluto 中改为直接设定变量），用 `sch.fcluster(c, t=n0, criterion='maxclust')` 按最大类数切割，打印各样本的聚类结果（源程序 ex11_3.py）。一维情形马氏距离为 $d_{ij}=|x_i-x_j|/\sqrt{s}$（$s$ 为样本方差），Julia 侧据此先构造距离阵再调用同一 `linkage_from_matrix`，`fcluster_maxclust` 对应 `fcluster` 的 maxclust 准则。
"""

# ╔═╡ cbd5f220-f972-11f1-b07f-f347c5079449
let
    a = reshape([2.0, 3, 3.5, 7, 9], 5, 1)
    n = length(a)
    s = cov(a)
    D = [sqrt((a[i] - a[j])^2 / s[1, 1]) for i in 1:n, j in 1:n]
    c = linkage_from_matrix(D, :complete)
    fig = dendrogram_plot(c, [omega(i) for i in 1:n])
    n0 = 2  # 原代码为 n0 = int(input("请输入聚类的类数 n0:\n"))，此处直接给定类数
    cluster = fcluster_maxclust(c, n0)
    println("聚类的结果为：", cluster)
    fig
end

# ╔═╡ cbd5f220-f972-11f1-a387-e7b3c6d42c46
md"""
## 9.4  K 均值聚类（二维点集）

对二维点集 $\{(1,3),(1.5,3.2),(1.3,2.8),(3,1)\}$ 用 `KMeans(2).fit(a)` 构建并求解 2 类聚类模型，提取各样本的聚类标签 `labels_` 与聚类中心 `cluster_centers_`（每一行是一个聚类中心）并打印（源程序 ex11_4.py）。Julia 侧用 `Clustering.kmeans`（k-means++ 初始化，重复 20 次取组内平方和最小者，近似 sklearn 的 `n_init`）：输入为 $d\times n$ 矩阵，`assignments` 从 1 开始编号（对应 sklearn `labels_ + 1`），`centers` 的每一列是一个中心（即 `cluster_centers_` 的转置）。
"""

# ╔═╡ cbd5f220-f972-11f1-b084-8db1cd9028d9
let
    a = [1.0 3.0; 1.5 3.2; 1.3 2.8; 3.0 1.0]
    md = kmeans_best(permutedims(a), 2)
    labels = md.assignments
    centers = permutedims(md.centers)
    println(labels, "\n-----------\n", round.(centers, digits = 8))
end

# ╔═╡ cbd5f220-f972-11f1-a5b6-57e238e83040
md"""
## 9.5  K 均值聚类（一维数据）

将一维数据 $\{2,3,3.5,7,9\}$ 转为列向量后用 `KMeans(2).fit(a)` 构造并求解 2 类聚类，打印聚类标签与聚类中心（每行一个中心），与 9.1 的系统聚类结果相互对照（源程序 ex11_5.py）。
"""

# ╔═╡ cbd5f220-f972-11f1-a2e3-4f30b2c53595
let
    a = reshape([2.0, 3, 3.5, 7, 9], 5, 1)
    md = kmeans_best(permutedims(a), 2)
    labels = md.assignments
    centers = permutedims(md.centers)
    println(labels, "\n-----------\n", round.(centers, digits = 8))
end

# ╔═╡ cbd5f220-f972-11f1-b25f-8b8ed78fde47
md"""
## 9.6  肘部法则（SSE 随类数 K 变化）

读取并标准化 `data/11_2.txt`，对类数 $K=1..n$ 依次做 `KMeans(K).fit(b)`，记录每个模型的惯性（组内平方和 `inertia_`，即 `Clustering.kmeans` 的 `totalcost`）到 SSE，再绘制 SSE-K 折线（星号标记），用“肘部”位置判断合适的聚类数（源程序 ex11_6.py）。注：Julia 侧每个 K 重复 20 次随机初始化取最优，个别 K（如 K=6）会得到比 sklearn 单次运行更小的 SSE（0.2946 对 0.4213），曲线整体形态与肘部位置一致。
"""

# ╔═╡ cbd5f220-f972-11f1-af39-85a19adf018c
let
    a = readdlm(datapath("11_2.txt"))
    b = (a .- minimum(a; dims = 1)) ./ (maximum(a; dims = 1) .- minimum(a; dims = 1))
    SSE = Float64[]
    K = collect(axes(a, 1))
    for k in K
        md = kmeans_best(permutedims(b), k)
        push!(SSE, md.totalcost)
    end
    fig = Figure(size = (600, 420))
    ax = Axis(fig[1, 1]; xlabel = "K", ylabel = "SSE")
    lines!(ax, K, SSE)
    scatter!(ax, K, SSE; marker = :star5, markersize = 12)
    fig
end

# ╔═╡ cbd5f220-f972-11f1-8411-7528e8831d2c
md"""
## 9.7  轮廓系数选择类数

标准化 `data/11_2.txt` 后，对 $K=2..n-1$ 依次做 KMeans 并取标签，计算每个 K 的轮廓系数（`sklearn.metrics.silhouette_score`，即各样本轮廓值的平均，对应 Julia 的 `mean(silhouettes(md, b'; metric = Euclidean()))`），绘制轮廓系数-K 折线，取轮廓系数最大者为最佳聚类数（源程序 ex11_7.py）。与 9.6 相同的随机初始化差异会使个别 K 的轮廓值略高于 sklearn 单次运行，但曲线走势与最优类数判断一致。
"""

# ╔═╡ cbd5f220-f972-11f1-b49b-9557ea373686
let
    a = readdlm(datapath("11_2.txt"))
    b = (a .- minimum(a; dims = 1)) ./ (maximum(a; dims = 1) .- minimum(a; dims = 1))
    S = Float64[]
    K = collect(2:size(a, 1)-1)
    for k in K
        md = kmeans_best(permutedims(b), k)
        push!(S, mean(silhouettes(md, permutedims(b); metric = Euclidean())))
    end
    fig = Figure(size = (600, 420))
    ax = Axis(fig[1, 1]; xlabel = "K", ylabel = "轮廓系数")
    lines!(ax, K, S)
    scatter!(ax, K, S; marker = :star5, markersize = 12)
    fig
end

# ╔═╡ cbd5f220-f972-11f1-aba9-d5bb282b6c61
md"""
## 9.8  按相关系数做变量聚类

读取 `data/11_8.xlsx` 的（相关系数）矩阵并转置，用 `np.triu(b, k=1)` 取对角线上方元素 $r$，以距离 $d=1-|r|$ 做最长距离法系统聚类 `sch.linkage(d, 'complete')`，并以 `range(1, 15)` 作为变量标签绘制谱系图，实现变量聚类（源程序 ex11_8.py）。
"""

# ╔═╡ cbd5f220-f972-11f1-9674-65e70f0d1c6e
let
    a = XLSX.readxlsx(datapath("11_8.xlsx"))[1][:]
    b = permutedims(a)
    n = size(b, 1)
    r = Float64[]
    for i in 1:n-1, j in i+1:n
        v = b[i, j]
        if !ismissing(v) && v != 0
            push!(r, Float64(v))
        end
    end
    d = 1 .- abs.(r)
    z = linkage_from_matrix(squareform(d, n), :complete)
    dendrogram_plot(z, collect(1:n))
end

# ╔═╡ cbd5f220-f972-11f1-930d-b9b34a798897
md"""
## 9.10  马氏距离判别分析

读取 `data/11_10.xlsx`：前 16 行为已知样本观测 $x_0$ 及其真实类别 $y_0$，末两行为待判样本 $x$。以前 10 个已知样本为第 1 类、其余 6 个为第 2 类，分别求均值 $\mu_1,\mu_2$ 与样本协方差阵 $s_1,s_2$（`cov` 默认除以 $n-1$，对应 `np.cov(..., ddof=1)`）；对待判样本与已知样本各计算到两类的马氏距离 $d=\sqrt{(x-\mu)^T s^{-1}(x-\mu)}$，按 `argmin + 1` 取最近类判类。打印待判样本分类与已知样本回判结果，并计算已知样本的误判率（源程序 ex11_10.py）。原表末列含字符串“待判”，故只对数值列做浮点转换。
"""

# ╔═╡ cbd5f220-f972-11f1-89f2-67e775dd98b1
let
    a = XLSX.readxlsx(datapath("11_10.xlsx"))[1][:]
    x0 = [Float64(a[i, j]) for i in 1:16, j in 1:5]
    y0 = [Float64(a[i, 6]) for i in 1:16]
    x = [Float64(a[i, j]) for i in 17:18, j in 1:5]
    A1 = x0[1:10, :]
    A2 = x0[11:16, :]
    mu1 = vec(mean(A1, dims = 1))
    mu2 = vec(mean(A2, dims = 1))
    s1 = cov(A1)
    s2 = cov(A2)
    maha(x, mu, s) = sqrt((x - mu)' * inv(s) * (x - mu))
    D = [[maha(i, mu1, s1), maha(i, mu2, s2)] for i in eachrow(x)]
    ind = [argmin(D[i]) for i in 1:2]
    check = [[maha(i, mu1, s1), maha(i, mu2, s2)] for i in eachrow(x0)]
    ind2 = [argmin(check[i]) for i in 1:16]
    rate = sum(y0 - ind2) / length(y0)
    println("待判样本的分类：", ind)
    println("已知样本的检验：", ind2)
    println("误判率：", rate)
end

# ╔═╡ cbd5f220-f972-11f1-bead-9d220a30fe61
md"""
## 9.11  两总体线性判别（Fisher/LDA）

读取 `data/11_11.txt`：前 5 行为 A 类、次 5 行为 B 类已知样本，其余 6 行为待判样本 $x$。计算合并协方差阵 $V$（`cov` 除以 $n_1+n_2-1$，对应 `np.cov(ddof=1)`）及其逆阵，直接构造判别函数 $w(x)=k^Tx+b$，其中 $k=V^{-1}(\mu_1-\mu_2)$、$b=-\tfrac12(\mu_1+\mu_2)^TV^{-1}(\mu_1-\mu_2)$；由判别值 $val$ 的正负判类。
再用 `sklearn` 的 `LDA` 库函数拟合并取出 `coef_`、`intercept_`，验证其与手算 $k$、$b$ 成同一比例 $c$（即两法等价），打印两法判别结果、$k/b$、$k_2/b_2$、$c$ 及已知样本误判率（源程序 ex11_11.py）。
Julia 侧以 `lda_fit` 复现 sklearn LDA（svd 解）的闭式结果：设两类按标签升序为 $c_1<c_2$，则 `coef_` $=S_w^{-1}(\mu_{c_2}-\mu_{c_1})$，其中 $S_w$ 为按类样本数加权的类内协方差（偏协方差，除以两类总样本数），`intercept_` $=-\tfrac12(\mu_{c_1}+\mu_{c_2})^T\mathrm{coef}_-+\ln(n_2/n_1)$（含先验概率比；本问两类各 5 个样本，该对数项为 0）；得分大于 0 判为第二类。
"""

# ╔═╡ cbd5f220-f972-11f1-bc84-9b64f4a95860
let
    a = readdlm(datapath("11_11.txt"))
    a1 = a[1:5, :]
    a2 = a[6:10, :]
    x = a[11:16, :]
    V = cov(a[1:10, :])
    VI = inv(V)
    mu1 = vec(mean(a1, dims = 1))
    mu2 = vec(mean(a2, dims = 1))
    k = VI * (mu1 - mu2)
    b = -dot(mu1 + mu2, VI * (mu1 - mu2)) / 2
    val = x * k .+ b
    println("判别函数的值：", val)
    d = Dict(0 => "B", 1 => "A")
    println("直接计算结果：", [d[Int(e > 0)] for e in val])
    y0 = vcat(ones(5), zeros(5))
    md = lda_fit(a[1:10, :], y0)
    k2 = md.coef
    b2 = md.intercept
    c = b2 / b
    check = k .* c
    println("库函数结果：  ", [d[Int(e)] for e in md.predict(x)])
    println("k=", k, ",b=", b)
    println("k2=", k2, ",b2=", b2)
    println("比例 c=", c)
    println("已知样本误判率为：", 1 - mean(md.predict(a[1:10, :]) .== y0))
end

# ╔═╡ cbd5f220-f972-11f1-8d32-e377e7447090
md"""
## 9.12  判别分析的交叉验证

读取 `data/11_10.xlsx` 已知样本的特征 $x_0$ 与类别 $y_0$，用 `LinearDiscriminantAnalysis` 配合 `cross_val_score(md, x0, y0, cv=2)` 做 2 折分层交叉验证，输出各折的准确率以评估判别模型的泛化能力（源程序 ex11_12.py）。Julia 侧按 `StratifiedKFold(2)`（不打乱）的分折规则：每类样本按出现顺序前半入第 1 折、后半入第 2 折；每折用 `lda_fit` 在训练集上拟合、测试集上计算准确率。
"""

# ╔═╡ cbd5f220-f972-11f1-b0ac-55d32116ca96
let
    a = XLSX.readxlsx(datapath("11_10.xlsx"))[1][:]
    x0 = [Float64(a[i, j]) for i in 1:16, j in 1:5]
    y0 = [Float64(a[i, 6]) for i in 1:16]
    folds = stratified_kfold2(y0)
    scores = Float64[]
    for f in 1:2
        te = folds[f]
        tr = folds[3 - f]
        md = lda_fit(x0[tr, :], y0[tr])
        push!(scores, mean(md.predict(x0[te, :]) .== y0[te]))
    end
    println(scores)
end

# ╔═╡ Cell order:
# ╟─cbd5f220-f972-11f1-af86-0d2f40b38366
# ╠═cbd5f220-f972-11f1-b98a-adb201e2d558
# ╟─cbd5f220-f972-11f1-a89c-fbe253d8d83f
# ╠═cbd5f220-f972-11f1-a110-83db4b4a72ce
# ╟─cbd5f220-f972-11f1-a963-bbad5e5138b8
# ╠═cbd5f220-f972-11f1-b264-834e1aeb129e
# ╟─cbd5f220-f972-11f1-8616-55d218ce93b1
# ╠═cbd5f220-f972-11f1-8b69-a149ed1f5b62
# ╟─cbd5f220-f972-11f1-b91b-65e0f596bdd2
# ╠═cbd5f220-f972-11f1-a38a-17f0476b0c53
# ╟─cbd5f220-f972-11f1-b640-91d9757cf907
# ╠═cbd5f220-f972-11f1-b07f-f347c5079449
# ╟─cbd5f220-f972-11f1-a387-e7b3c6d42c46
# ╠═cbd5f220-f972-11f1-b084-8db1cd9028d9
# ╟─cbd5f220-f972-11f1-a5b6-57e238e83040
# ╠═cbd5f220-f972-11f1-a2e3-4f30b2c53595
# ╟─cbd5f220-f972-11f1-b25f-8b8ed78fde47
# ╠═cbd5f220-f972-11f1-af39-85a19adf018c
# ╟─cbd5f220-f972-11f1-8411-7528e8831d2c
# ╠═cbd5f220-f972-11f1-b49b-9557ea373686
# ╟─cbd5f220-f972-11f1-aba9-d5bb282b6c61
# ╠═cbd5f220-f972-11f1-9674-65e70f0d1c6e
# ╟─cbd5f220-f972-11f1-930d-b9b34a798897
# ╠═cbd5f220-f972-11f1-89f2-67e775dd98b1
# ╟─cbd5f220-f972-11f1-bead-9d220a30fe61
# ╠═cbd5f220-f972-11f1-bc84-9b64f4a95860
# ╟─cbd5f220-f972-11f1-8d32-e377e7447090
# ╠═cbd5f220-f972-11f1-b0ac-55d32116ca96

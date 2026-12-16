### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd72a9e-f972-11f1-9c7f-05e6dfabd261
md"""
## 依赖导入

本 notebook 汇总综合评价方法：指标数据的归一化/标准化预处理、Logistic 增长型隶属函数标定、人岗匹配的 0-1 整数规划、灰色关联分析、TOPSIS 熵权与秩和比、模糊集合贴近度、隶属度函数加权综合以及 DEA 数据包络分析。
"""

# ╔═╡ cbd72a9e-f972-11f1-bab5-35ca9da019aa
begin
    using CairoMakie
    using LinearAlgebra, Statistics
    using DelimitedFiles, Printf
    using JuMP, HiGHS
    using XLSX

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    # scipy.optimize.fsolve 的二维牛顿法实现（中心差分雅可比，初值 [0.5, 0.5]）
    function fsolve2(f, x0; tol=1e-12, maxiter=100)
        x = float.(collect(x0))
        for _ in 1:maxiter
            F = f(x)
            J = zeros(2, 2)
            h = 1e-7
            for k in 1:2
                e = zeros(2)
                e[k] = h
                J[:, k] .= (f(x .+ e) .- f(x .- e)) ./ (2h)
            end
            dx = J \ F
            x .-= dx
            norm(dx) < tol && break
        end
        return x
    end

    # scipy.stats.rankdata(A, axis=0)：逐列编秩（1 起始），并列取平均秩
    function rankdata_cols(A::AbstractMatrix)
        R = zeros(size(A))
        n = size(A, 1)
        for j in 1:size(A, 2)
            col = A[:, j]
            p = sortperm(col)
            r = zeros(n)
            i = 1
            while i <= n
                k = i
                while k < n && col[p[k+1]] == col[p[i]]
                    k += 1
                end
                avg = (i + k) / 2
                for t in i:k
                    r[p[t]] = avg
                end
                i = k + 1
            end
            R[:, j] .= r
        end
        return R
    end

    # 按 pandas DataFrame(M).to_excel(index=None) 的布局写矩阵：首行为 0 起始列号，无索引列
    function put_matrix!(sh, M::AbstractMatrix)
        nr, nc = size(M)
        for j in 1:nc
            sh[1, j] = j - 1
        end
        for i in 1:nr, j in 1:nc
            sh[i+1, j] = M[i, j]
        end
        return nothing
    end

    # 读回上述布局的矩阵（跳过首行表头）
    function read_matrix(path::AbstractString, sheet::AbstractString)
        raw = XLSX.readxlsx(path)[sheet][:]
        return Matrix{Float64}(raw[2:end, :])
    end
end

# ╔═╡ cbd72a9e-f972-11f1-95be-15d6419238d2
md"""
## 12.1  指标数据的归一化与标准化预处理

读取 `data/14_1_1.txt` 的指标矩阵 a，逐列计算 2 范数 b、列最大值 m1、列最小值 m2，据此生成三种规范化矩阵：R1 = a/b 为列向量归一化，R2 = a/m1 为比例变换，R3 = (a-m2)/(m1-m2) 为极差变换。第 4 列为成本型（越小越好）指标，故分别取 1-a/b、m2/a、(m1-a)/(m1-m2) 作逆向处理。结果 R1 以 `%.4f` 写入 `data/14_1_2.txt`，三种矩阵再写入 `data/14_1_3.xlsx` 的三个 Sheet 便于后续制表（与 pandas `to_excel(index=None)` 布局一致：首行为 0 起始列号、无索引列）。（源程序 ex14_1.py）
"""

# ╔═╡ cbd72a9e-f972-11f1-9194-4fa4f78d8ed3
let
    a = readdlm(datapath("14_1_1.txt"))
    b = [sqrt(sum(abs2, @view a[:, j])) for j in 1:size(a, 2)]
    m1 = vec(maximum(a, dims=1))
    m2 = vec(minimum(a, dims=1))
    R1 = a ./ b'
    R2 = a ./ m1'
    R3 = (a .- m2') ./ (m1' .- m2')
    R1[:, 4] = 1 .- a[:, 4] ./ b[4]
    R2[:, 4] = m2[4] ./ a[:, 4]
    R3[:, 4] = (m1[4] .- a[:, 4]) ./ (m1[4] - m2[4])
    open(datapath("14_1_2.txt"), "w") do io
        for i in 1:size(R1, 1)
            println(io, join([@sprintf("%.4f", R1[i, j]) for j in 1:size(R1, 2)], " "))
        end
    end
    XLSX.openxlsx(datapath("14_1_3.xlsx"), mode="w") do xf
        sh1 = xf[1]
        XLSX.rename!(sh1, "Sheet1")
        put_matrix!(sh1, R1)
        XLSX.addsheet!(xf, "Sheet2")
        put_matrix!(xf["Sheet2"], R2)
        XLSX.addsheet!(xf, "Sheet3")
        put_matrix!(xf["Sheet3"], R3)
    end
    nothing
end

# ╔═╡ cbd72a9e-f972-11f1-9a60-cdce00239126
md"""
综合测评隶属度标定示例（源程序 anli14_1_1.py）。用 `fsolve2`（二维牛顿法）解出 Logistic 型隶属函数的待定参数：
对增长型部分 `f1` 由 f(1)=0.01、f(3)=0.8 定出 c1（alpha、beta）；对饱和型部分 `f2` 由对数直线在 x=3、x=5 处取值 0.8、1 定出 c2（a、b）。`fx(x)` 将两段按 x∈[1,3]、x∈(3,5] 拼接成分段隶属函数，并绘出曲线（x0=range(1,5,length=100)）。
随后读 `data/14_1_1.txt`：第 0 列为初试成绩 d1，第 3 列起为复试指标 d2，经 `fx` 打分后按行取均值再极差标准化得复试成绩 e2，初试成绩同样标准化得 e1，综合得分 f=(e1+e2)/2；`sortperm(-f)` 从大到小排序、再按排序位置赋值 1..n 得名次数组，打印得分与名次并按原程序把 f 写入 `data/14_1_2.txt`（与原代码一致的覆盖行为；12.2 因此改从 xlsx 读取 R1）。（原代码中 `f2=fx(2)`、`f4=fx(4)` 为演示标定值的死变量，已删；原 matplotlib 曲线改为 CairoMakie 绘制并设 SimHei 字体。）
"""

# ╔═╡ cbd72a9e-f972-11f1-bd39-9dbc41f8a57b
let
    f1(t) = [1 / (1 + t[1] / (1 - t[2])^2) - 0.01, 1 / (1 + t[1] / (3 - t[2])^2) - 0.8]
    c1 = fsolve2(f1, [0.5, 0.5])
    f2(t) = [t[1] * log(3) + t[2] - 0.8, t[1] * log(5) + t[2] - 1]
    c2 = fsolve2(f2, [0.5, 0.5])
    fx(x) = 1 ./ (1 .+ c1[1] ./ (x .- c1[2]) .^ 2) .* ((x .>= 1) .& (x .<= 3)) .+
        (c2[1] .* log.(x) .+ c2[2]) .* ((x .> 3) .& (x .<= 5))
    x0 = range(1, 5; length=100)
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize=15, fonts=(; regular=cjk, bold=cjk))
    fig = Figure(size=(700, 480))
    ax = Axis(fig[1, 1]; xlabel="x", ylabel="隶属度")
    lines!(ax, collect(x0), fx(collect(x0)))
    d0 = readdlm(datapath("14_1_1.txt"))
    d1 = d0[:, 1]
    d2 = d0[:, 4:end]
    e20 = fx(d2)
    e21 = vec(mean(e20, dims=2))
    e2 = (e21 .- minimum(e21)) ./ (maximum(e21) - minimum(e21))
    e1 = (d1 .- minimum(d1)) ./ (maximum(d1) - minimum(d1))
    f = (e1 .+ e2) ./ 2
    ind = sortperm(-f)
    ind[ind] .= 1:length(ind)
    println("综合得分：\n", f)
    println("综合得分排序：\n", ind)
    open(datapath("14_1_2.txt"), "w") do io
        for v in f
            println(io, @sprintf("%.18e", v))
        end
    end
    fig
end

# ╔═╡ cbd72a9e-f972-11f1-8a5e-fb888b183255
md"""
人岗匹配 0-1 整数规划（源程序 anli14_1_2.py）。方法与上一格类似，但增长段端点改为 f(1)=0.01、f(4)=0.8，饱和段对数直线过 (4,0.8)、(7,1)，得隶属函数 f(x)。`g(x)` 把评分差值映射为等级分（差 0→4、-1→5、…、≥3→1），对每位应聘者 i 与每个部门 j，用 `f(g(b_j-a_i)).mean()` 得到部门对应聘者的评分矩阵 s。
读取综合得分 `data/14_1_2.txt` 为 d。用 0-1 整数变量 x（n 名应聘者 × m 个部门）最大化综合得分与匹配评分之和，约束：总录用 8 人、每人至多 1 部门、每部门 1~2 人。求解后打印最优值与最优解，提取非零匹配，按部门序号排序后与评分矩阵 s 一起写入 `data/14_1_4.xlsx`。

Julia 适配说明：数据目录中 4×6 的 `data/14_1_1.txt` 仅用于 12.1 的 4 人指标演示，而本格与下一格的 16 名应聘者数据实际存放于 `data/til14_1_1.txt`（16×7：首列为综合成绩，第 4~7 列为 4 个指标）与 `data/til14_1_2.txt`（16 个综合得分）；`data/14_1_2.txt` 在运行中会被规范化矩阵/得分覆盖，按原路径读取会得到 4×6 矩阵而无法构造 16 人模型。故按数据实际来源改读 `til14_1_1.txt` 与 `til14_1_2.txt`（b 仍取 `data/14_1_3.txt` 第 7~10 列），求得的 s 与仓库原 `data/14_1_4.xlsx` 的 Sheet1 逐元素一致。求解器改用 JuMP + HiGHS（复现 `cvxpy` 的 `GLPK_MI` 整数规划）：该 MILP 存在多个目标值相同的最优解（部门评分列成对对称），HiGHS 返回的部门—人员配对与书中 GLPK_MI 的排列不同，但最优值同为 11.9013、录用的 8 人集合相同且满足全部约束；`data/14_1_4.xlsx` 的 Sheet2 记录所用求解器返回的最优匹配之一，最优值一致。（原代码中 `f17=f(np.arange(1,8))` 为演示死变量，已删。）
"""

# ╔═╡ cbd72a9e-f972-11f1-a689-292e71502414
let
    f1(t) = [1 / (1 + t[1] / (1 - t[2])^2) - 0.01, 1 / (1 + t[1] / (4 - t[2])^2) - 0.8]
    c1 = fsolve2(f1, [0.5, 0.5])
    f2(t) = [t[1] * log(4) + t[2] - 0.8, t[1] * log(7) + t[2] - 1]
    c2 = fsolve2(f2, [0.5, 0.5])
    f(x) = 1 ./ (1 .+ c1[1] ./ (x .- c1[2]) .^ 2) .* ((x .>= 1) .& (x .<= 4)) .+
        (c2[1] .* log.(x) .+ c2[2]) .* ((x .> 4) .& (x .<= 7))
    g(x) = 4 .* (x .== 0) .+ 5 .* (x .== -1) .+ 6 .* (x .== -2) .+ 7 .* (x .== -3) .+
        3 .* (x .== 1) .+ 2 .* (x .== 2) .+ (x .>= 3)
    d1 = readdlm(datapath("til14_1_1.txt"))
    d2 = readdlm(datapath("14_1_3.txt"))
    a = d1[:, 4:end]
    b = d2[:, 7:end]
    n = size(a, 1)
    m = size(b, 1)
    s = zeros(n, m)
    for i in 1:n, j in 1:m
        t1 = g(b[j, :] .- a[i, :])
        t2 = f(t1)
        s[i, j] = mean(t2)
    end
    d = vec(readdlm(datapath("til14_1_2.txt")))
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:n, 1:m] <= 1, Int)
    @objective(model, Max, sum(d[i] * sum(x[i, j] for j in 1:m) for i in 1:n) +
        sum(s[i, j] * x[i, j] for i in 1:n, j in 1:m))
    @constraint(model, sum(x) == 8)
    @constraint(model, [i = 1:n], sum(x[i, j] for j in 1:m) <= 1)
    @constraint(model, [j = 1:m], sum(x[i, j] for i in 1:n) >= 1)
    @constraint(model, [j = 1:m], sum(x[i, j] for i in 1:n) <= 2)
    optimize!(model)
    println("最优值：", objective_value(model))
    xv = round.(Int, value.(x))
    println("最优解：\n", xv)
    pf0 = s .* xv
    I = findall(!iszero, pf0)
    j = [ci[2] for ci in I]
    i = [ci[1] for ci in I]
    pf = pf0[I]
    out = vcat(permutedims(j), permutedims(i), permutedims(d[i]), permutedims(pf))
    XLSX.openxlsx(datapath("14_1_4.xlsx"), mode="w") do xf
        sh1 = xf[1]
        XLSX.rename!(sh1, "Sheet1")
        put_matrix!(sh1, s)
        XLSX.addsheet!(xf, "Sheet2")
        put_matrix!(xf["Sheet2"], out)
    end
end

# ╔═╡ cbd72a9e-f972-11f1-b87b-57fdd3f0a4bb
md"""
基于相互满意度的人岗匹配（源程序 anli14_1_3.py）。`fx(x)=log(4-x)/log(3)` 在 x=1,2,3 处取值得到权重向量 w = [1, log2/log3, 0]，用于部门满意度的分档加权。读取 `data/14_1_1.txt` 的志愿类别列 a（第 2、3 列；同样因 16 行数据在 `til14_1_1.txt` 而改读该文件）与 `data/14_1_3.txt` 的部门客观评分列（第 2~6 列取均值），`g(x)` 把志愿类别映射到部门列下标（0 起始）：类别 1→[0,0]、2→[1,2]、3→[3,4]、4→[5,6]。构造权重矩阵 wij（第一志愿权重 1、第二志愿权重 w 的第 2 个分量 log2/log3），与部门客观均值相乘得应聘者对部门的满意度 t；读取上一步结果 `data/14_1_4.xlsx` 的 Sheet1 得部门对应聘者的评分 s（16×7），相互满意度 `r=sqrt(s*t)`。再用与上一格相同约束的 0-1 最大匹配（JuMP + HiGHS），打印最优值/最优解、提取非零满意度并按部门排序，写入 `data/14_1_5.xlsx`。本格结果与仓库原 `data/14_1_5.xlsx` 逐元素一致（最优值 5.7009）。
"""

# ╔═╡ cbd72a9e-f972-11f1-97ae-ad8618435a1b
let
    fx(x) = log.(4 .- x) ./ log(3)
    w = fx(collect(1:3))
    d1 = readdlm(datapath("til14_1_1.txt"))
    d2 = readdlm(datapath("14_1_3.txt"))
    a = d1[:, [2, 3]]
    g(x) = x == 1 ? [0, 0] : x == 2 ? [1, 2] : x == 3 ? [3, 4] : [5, 6]
    wij = zeros(16, 7)
    for i in 1:16
        wij[i, g(a[i, 1]) .+ 1] .= 1
        wij[i, g(a[i, 2]) .+ 1] .= w[2]
    end
    tj = d2[:, 2:6]
    t = wij .* vec(mean(tj, dims=2))'
    s = read_matrix(datapath("14_1_4.xlsx"), "Sheet1")
    r = sqrt.(s .* t)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 <= x[1:16, 1:7] <= 1, Int)
    @objective(model, Max, sum(r[i, j] * x[i, j] for i in 1:16, j in 1:7))
    @constraint(model, sum(x) == 8)
    @constraint(model, [i = 1:16], sum(x[i, j] for j in 1:7) <= 1)
    @constraint(model, [j = 1:7], sum(x[i, j] for i in 1:16) >= 1)
    @constraint(model, [j = 1:7], sum(x[i, j] for i in 1:16) <= 2)
    optimize!(model)
    println("最优值：", objective_value(model))
    xx = round.(Int, value.(x))
    println("最优解：\n", xx)
    fc0 = r .* xx
    I = findall(!iszero, xx)
    j = [ci[2] for ci in I]
    i = [ci[1] for ci in I]
    fc = [fc0[ci] for ci in I]
    out = vcat(permutedims(j), permutedims(i), permutedims(fc))
    XLSX.openxlsx(datapath("14_1_5.xlsx"), mode="w") do xf
        sh = xf[1]
        XLSX.rename!(sh, "Sheet1")
        put_matrix!(sh, out)
    end
end

# ╔═╡ cbd72a9e-f972-11f1-b7a9-6718d91ae4c2
md"""
## 12.2  TOPSIS、灰色关联、熵权与秩和比综合评价

读取 `data/14_1_2.txt` 的规范化矩阵 a，用四种方法分别给对象打分：①TOPSIS——以列最大/最小为正、负理想解 bp/bm，算欧氏距离 d1、d2，贴近度 f1=d2/(d1+d2)；②灰色关联——参考序列与各行之差 c，取最大差 m1、最小差 m2，分辨系数 r=0.5，关联系数 xs 后按行求均值 f2；③熵权法——特征比重 P=a/a.sum(axis=0)，信息熵 e 求出差异系数 g=1-e，权重 w=g/g.sum()，评价值 f3=P@w；④秩和比——`rankdata(a,axis=0)` 逐列编秩后取行均值除以对象数 n 得 RSR。分别打印四类评价值（灰色关联、熵权、秩和比保留 4 位）。（源程序 ex14_2.py）

Julia 适配说明：原代码读取的 `data/14_1_2.txt`（4 位小数的 R1）会被 12.1 的得分单元格覆盖为 4 个得分。为保证重跑时结果不变，这里从 `data/14_1_3.xlsx` 的 Sheet1 读取 12.1 写出的同一 R1 矩阵并四舍五入到 4 位小数（与 `%.4f` 文本逐位相同），四种方法输出与原 Python 读取 14_1_2.txt 的结果一致。`rankdata_cols` 对并列取平均秩（1 起始），与 `scipy.stats.rankdata` 默认 average 方法一致。
"""

# ╔═╡ cbd72a9e-f972-11f1-a3e7-0f89e96a2416
let
    a = round.(read_matrix(datapath("14_1_3.xlsx"), "Sheet1"), digits=4)
    bp = vec(maximum(a, dims=1))
    bm = vec(minimum(a, dims=1))
    d1 = sqrt.(vec(sum(abs2, a .- bp', dims=2)))
    d2 = sqrt.(vec(sum(abs2, a .- bm', dims=2)))
    f1 = d2 ./ (d1 .+ d2)
    println("TOPSIS 评价值：", f1)
    c = bp' .- a
    m1 = maximum(c)
    m2 = minimum(c)
    r = 0.5
    xs = (m2 .+ r * m1) ./ (c .+ r * m1)
    f2 = vec(mean(xs, dims=2))
    println("灰色关联度：", round.(f2, digits=4))
    n = size(a, 1)
    s = vec(sum(a, dims=1))
    P = a ./ s'
    e = -vec(sum(P .* log.(P), dims=1)) ./ log(n)
    g = 1 .- e
    w = g ./ sum(g)
    f3 = P * w
    println("评价值：", round.(f3, digits=4))
    R = rankdata_cols(a)
    RSR = vec(mean(R, dims=2)) ./ n
    println("秩和比：", round.(RSR, digits=4))
end

# ╔═╡ cbd72a9e-f972-11f1-8575-abde0e42c1cc
md"""
## 12.3  模糊集合的贴近度

给定三个隶属函数向量 a 与目标向量 b，对每个 e 计算贴近度 $1-\sum|e-b|/3$（$\sum|e-b|$ 即 `sum(abs.(e-b))`），结果保留 4 位打印。原逐行 append 循环改为数组推导式，数值不变。（源程序 ex14_3.py）
"""

# ╔═╡ cbd72a9e-f972-11f1-b778-c562eef6bb8e
let
    a = [0.4 0.3 0.5 0.3; 0.3 0.3 0.4 0.4; 0.2 0.3 0.3 0.3]
    b = [0.2, 0.3, 0.4, 0.3]
    N = [1 - sum(abs.(a[i, :] .- b)) / 3 for i in 1:3]
    println("贴近度为：", round.(N, digits=4))
end

# ╔═╡ cbd72a9e-f972-11f1-8315-1dcbb0a3c133
md"""
## 12.4  隶属度函数加权综合评值

读取 `data/14_4.txt`（5 行指标），为第 i 行定义隶属度函数 f1..f5（分别为线性型、负线性型、降半/梯形型等）。原 Python 代码用 `eval("f{i+1}(a[i])")` 动态调用（存在安全隐患 S307），现改为安全等价写法：把函数放入元组 `funcs=(f1,f2,f3,f4,f5)`，用 `R = vcat([permutedims(funcs[i](a[i,:])) for i in 1:size(a,1)]...)` 逐行调用对应函数拼成 5×5 矩阵 R，再以权重 w 求综合评价值 B=w'R（每列一个对象的综合值），保留 4 位打印。（源程序 ex14_4.py）
"""

# ╔═╡ cbd72a9e-f972-11f1-8d2c-3b8af305c0be
let
    a = readdlm(datapath("14_4.txt"))
    f1(x) = x ./ 8800
    f2(x) = 1 .- x ./ 8000
    f3(x) = (x .<= 5.5) .+ ((8 .- x) ./ (8 - 5.5)) .* ((x .> 5.5) .& (x .< 8))
    f4(x) = 1 .- x ./ 200
    f5(x) = (x .- 50) ./ (1500 - 50)
    funcs = (f1, f2, f3, f4, f5)
    R = vcat([permutedims(funcs[i](a[i, :])) for i in 1:size(a, 1)]...)
    w = [0.25, 0.2, 0.2, 0.1, 0.25]
    B = vec(w' * R)
    println("评价值：", round.(B, digits=4))
end

# ╔═╡ cbd72a9e-f972-11f1-bcbf-116c705735b8
md"""
## 12.5  DEA 数据包络分析

读取 `data/14_5.txt`，前三列为投入 a、后两列为产出 b。对每个决策单元 j，用线性规划求权重变量 u（3 个投入权，非负）、v（2 个产出权，非负）：约束所有单元“投入加权 ≥ 产出加权”（`a*u >= b*v`）且第 j 个单元投入加权 = 1，目标最大化第 j 个单元的产出加权。原 Python 用 `cvxpy`（`pos=True` 即非负）并以 `GLPK_MI` 求解；这里用 JuMP + HiGHS 求解同一 LP，打印各单元最优值与最优权重（各保留 4 位）。由于该 LP 在最优点处退化，不同求解器/单纯形路径可能返回不同的最优权重向量，但最优值（各单元效率值）唯一并与书中一致（0.2902, 0.2854, 0.2968, 0.3425, 0.4595, 0.7183, 0.9069, 1, 1, 1）。（源程序 ex14_5.py）
"""

# ╔═╡ cbd72a9e-f972-11f1-a425-af704b66a0a0
let
    d = readdlm(datapath("14_5.txt"))
    a = d[:, 1:3]
    b = d[:, 4:5]
    for j in 1:10
        model = Model(HiGHS.Optimizer)
        set_silent(model)
        @variable(model, u[1:3] >= 0)
        @variable(model, v[1:2] >= 0)
        @constraint(model, [i = 1:10], sum(a[i, k] * u[k] for k in 1:3) >= sum(b[i, l] * v[l] for l in 1:2))
        @constraint(model, sum(a[j, k] * u[k] for k in 1:3) == 1)
        @objective(model, Max, sum(b[j, l] * v[l] for l in 1:2))
        optimize!(model)
        println("第", j, "个对象最优值：", round(objective_value(model), digits=4))
        println("最优解：\n", round.(value.(u), digits=4), "\n", round.(value.(v), digits=4))
    end
end

# ╔═╡ Cell order:
# ╟─cbd72a9e-f972-11f1-9c7f-05e6dfabd261
# ╠═cbd72a9e-f972-11f1-bab5-35ca9da019aa
# ╟─cbd72a9e-f972-11f1-95be-15d6419238d2
# ╠═cbd72a9e-f972-11f1-9194-4fa4f78d8ed3
# ╟─cbd72a9e-f972-11f1-9a60-cdce00239126
# ╠═cbd72a9e-f972-11f1-bd39-9dbc41f8a57b
# ╟─cbd72a9e-f972-11f1-8a5e-fb888b183255
# ╠═cbd72a9e-f972-11f1-a689-292e71502414
# ╟─cbd72a9e-f972-11f1-b87b-57fdd3f0a4bb
# ╠═cbd72a9e-f972-11f1-97ae-ad8618435a1b
# ╟─cbd72a9e-f972-11f1-b7a9-6718d91ae4c2
# ╠═cbd72a9e-f972-11f1-a3e7-0f89e96a2416
# ╟─cbd72a9e-f972-11f1-8575-abde0e42c1cc
# ╠═cbd72a9e-f972-11f1-b778-c562eef6bb8e
# ╟─cbd72a9e-f972-11f1-8315-1dcbb0a3c133
# ╠═cbd72a9e-f972-11f1-8d2c-3b8af305c0be
# ╟─cbd72a9e-f972-11f1-bcbf-116c705735b8
# ╠═cbd72a9e-f972-11f1-a425-af704b66a0a0

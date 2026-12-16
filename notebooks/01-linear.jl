### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbbe9992-f972-11f1-9ef5-0d1edc5b9b61
md"""
## 依赖导入

本 notebook 汇总线性代数与线性规划建模的常用工具：`JuMP` + `HiGHS` 建立并求解线性（整数）规划模型；`LinearAlgebra` 提供矩阵运算与奇异值分解（`svd`）及特征值分解（`eigen`）；`Statistics` 提供相关系数（`cor`）；`DelimitedFiles.readdlm` 读取文本数据，`CSV`/`DataFrames`/`XLSX` 读写表格；`FileIO` + `Images.Gray` 读取图像并转灰度；`CairoMakie` 负责绘图。
"""

# ╔═╡ cbc4b410-f972-11f1-a971-c33a973d3332
begin
    using JuMP, HiGHS
    using LinearAlgebra, Statistics, DelimitedFiles
    using CairoMakie
    using FileIO
    using Images: Gray
    using DataFrames, CSV, XLSX

    # 数据文件定位：兼容“从仓库根 julia --project 运行”与“在 Pluto 中打开”两种工作目录
    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end
end

# ╔═╡ cbc6d6f0-f972-11f1-b5ee-fdeb32e11e74
md"""
## 全局绘图配置

设置全局字号 13，并指定中文字体 SimHei，保证后续 PageRank 柱状图、SVD 图像压缩图等的中文标题与标签正常显示。
"""

# ╔═╡ cbc8abb0-f972-11f1-afde-5911c34b0bb0
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize = 13, fonts = (; regular = cjk, bold = cjk))
    nothing
end

# ╔═╡ cbc99610-f972-11f1-9060-f5c33dfe472e
md"## 1.1"

# ╔═╡ cbc99610-f972-11f1-98fc-8f28175fb35e
md"""
## 1.2 整数线性规划：两种产品的最大利润

用 `JuMP` + `HiGHS` 建模两变量整数线性规划：产量 `x11=(x_1,x_2)` 为非负整数，单件利润 4000、3000，目标最大化 $4000x_1+3000x_2$；约束 $2x_1+x_2\le 10$、$x_1+x_2\le 8$、$x_2\le 7$。求解并输出最优值与最优解。
"""

# ╔═╡ cbc99610-f972-11f1-ab77-3dbddc2f023e
let
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x11[1:2] >= 0, Int)
    @objective(model, Max, 4000*x11[1] + 3000*x11[2])
    @constraint(model, 2*x11[1] + x11[2] <= 10)
    @constraint(model, x11[1] + x11[2] <= 8)
    @constraint(model, x11[2] <= 7)
    optimize!(model)
    println("Optimal value: ", objective_value(model))
    println("x = ", value.(x11))
end

# ╔═╡ cbc99610-f972-11f1-91fe-630defb8998a
md"""
## 1.3 三变量线性规划

三个非负连续变量 $x_1,x_2,x_3$，目标最大化 $2x_1+3x_2-5x_3$；约束 $x_1+x_2+x_3=7$、$2x_1-5x_2+x_3\ge 10$、$x_1+3x_2+x_3\le 12$。建模求解，输出保留 3 位小数的最优值与各变量取值。
"""

# ╔═╡ cbc99610-f972-11f1-8967-c7102a311957
let
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x1 >= 0)
    @variable(model, x2 >= 0)
    @variable(model, x3 >= 0)
    @objective(model, Max, 2*x1 + 3*x2 - 5*x3)
    @constraint(model, x1 + x2 + x3 == 7)
    @constraint(model, 2*x1 - 5*x2 + x3 >= 10)
    @constraint(model, x1 + 3*x2 + x3 <= 12)
    optimize!(model)
    println("Optimal value: ", round(objective_value(model); digits=3))
    println("x1 = ", round(value(x1); digits=3))
    println("x2 = ", round(value(x2); digits=3))
    println("x3 = ", round(value(x3); digits=3))
end

# ╔═╡ cbc99610-f972-11f1-851e-5195a3aec17b
md"""
## 1.4 整数规划：排班/采购安排

以 $4\times 4$ 非负整数矩阵 `x14` 表示各需求在各时段的安排量，目标最小化 $2800\sum x_{:,0}+4500\sum x_{:,1}+6000\sum x_{:,2}+7300\,x_{0,3}$；各时段累计需求给出若干 `>=` 覆盖约束，另有若干 `==0` 禁止项。求解，输出取整的最优值与解矩阵。Python 的 `x[i, j]` 切片改为 1 基索引（`x[i+1, j+1]`）。
"""

# ╔═╡ cbc99610-f972-11f1-a0e6-c7d92863919b
let
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x14[1:4, 1:4] >= 0, Int)
    @objective(model, Min,
        2800*sum(x14[1:4, 1]) +
        4500*sum(x14[1:3, 2]) +
        6000*sum(x14[1:2, 3]) +
        7300*x14[1, 4])
    @constraint(model, sum(x14[1, 1:4]) >= 15)
    @constraint(model, sum(x14[1, 2:4]) + sum(x14[2, 1:4]) >= 10)
    @constraint(model, sum(x14[1, 3:4]) + sum(x14[2, 2:3]) + sum(x14[3, 1:2]) >= 20)
    @constraint(model, x14[1, 4] + x14[2, 3] + x14[3, 2] + x14[4, 1] >= 12)
    @constraint(model, x14[2, 4] == 0)
    @constraint(model, x14[3, 3] == 0)
    @constraint(model, x14[3, 4] == 0)
    @constraint(model, x14[4, 2] == 0)
    @constraint(model, x14[4, 3] == 0)
    @constraint(model, x14[4, 4] == 0)
    optimize!(model)
    println("Optimal value: ", round(objective_value(model); digits=0))
    println("x = ", round.(Int, abs.(value.(x14))))
end

# ╔═╡ cbc99610-f972-11f1-84ef-6b65946ea166
md"""
## 1.5 读取并展示示例数据

用 `CSV.read` 读取 `data/data1_5.csv` 为 `DataFrame`，并在 notebook 末尾直接返回该 DataFrame 以表格形式展示，作为后续线性规划/数据建模示例的输入数据。
"""

# ╔═╡ cbc99610-f972-11f1-b69a-7f9ed4df351e
let
    # 该文件表头 9 列、数据行 10 列：pandas 把首列当行索引、其余 9 列当数据。
    # CSV.read 会按短表头丢弃末列，故改用 readdlm 读成 10 列，再还原为「标签 + 9 列数据」。
    raw = readdlm(datapath("data1_5.csv"), ',')
    data15 = DataFrame(raw[2:end, 2:10], ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "产量"])
    insertcols!(data15, 1, :标签 => raw[2:end, 1])
    data15
end

# ╔═╡ cbc99610-f972-11f1-89e1-05cc26eeaa3f
md"## 1.6"

# ╔═╡ cbc99610-f972-11f1-8d29-41ee4c0ec5aa
md"""
## 3.3 PageRank 迭代矩阵与稳态分布

给定有向图的边表 `L`，构造 $6\times 6$ 邻接矩阵 `w` 并按行归一化得到随机转移矩阵 `P`；用 `eigen(P')` 取主特征值对应的特征向量，取实部并归一化为各节点的 PageRank 稳态概率 `V`，打印结果并用柱状图展示 6 个节点的得分。
"""

# ╔═╡ cbc99610-f972-11f1-b308-cdd13447a5af
let
    L = [(1, 2), (2, 3), (2, 4), (3, 4), (3, 5), (3, 6), (4, 1), (5, 6), (6, 1)]
    w = zeros(6, 6)
    for (i, j) in L
        w[i, j] = 1
    end
    r = sum(w; dims=2)
    P = w ./ r
    F = eigen(P')
    idx = argmax(real.(F.values))
    V = real.(F.vectors[:, idx])
    V = V ./ sum(V)
    println("V=", V)
    fig = Figure()
    ax = Axis(fig[1, 1])
    barplot!(ax, 1:size(w, 1), V; width=0.6, color=:blue)
    fig
end

# ╔═╡ cbc99610-f972-11f1-9f26-0780e010395f
md"""
## 3.4 带阻尼系数的 PageRank

与 3.3 相同的图结构，在转移矩阵中加入阻尼系数 0.85：`P = (1-0.85)/n + 0.85·(w 按行归一)`，以缓解孤岛/悬挂节点导致的收敛问题；同样取 `P'` 的主特征向量实部并归一化得稳态分布 `V`，打印保留 4 位小数并用柱状图展示。
"""

# ╔═╡ cbc99610-f972-11f1-8570-89abd6601458
let
    L = [(1, 2), (2, 3), (2, 4), (3, 4), (3, 5), (3, 6), (4, 1), (5, 6), (6, 1)]
    w = zeros(6, 6)
    for (i, j) in L
        w[i, j] = 1
    end
    r = sum(w; dims=2)
    P = (1 - 0.85) / size(w, 1) .+ 0.85 .* (w ./ r)
    F = eigen(P')
    idx = argmax(real.(F.values))
    V = real.(F.vectors[:, idx])
    V = V ./ sum(V)
    println("V=", round.(V; digits=4))
    fig = Figure()
    ax = Axis(fig[1, 1])
    barplot!(ax, 1:size(w, 1), V; width=0.6, color=:blue)
    fig
end

# ╔═╡ cbc99610-f972-11f1-80d3-0f2dae7ae37f
md"""
## 3.5 奇异值分解重建矩阵

对 $3\times 3$ 矩阵 `a` 调用 `svd` 得到左奇异向量 `u`、奇异值 `s`、右奇异向量转置 `vt`，并用 `u * Diagonal(s) * vt` 验证可精确重建原矩阵，最后分别打印 `u`、`s`、`vt`。
"""

# ╔═╡ cbc99610-f972-11f1-b913-3b89b1419b98
let
    a = [1.0 0 1; 0 1 1; 0 0 0]
    F = svd(a)
    u, s, vt = F.U, F.S, F.Vt
    a = u * Diagonal(s) * vt
    println(u)
    println(s)
    println(vt)
end

# ╔═╡ cbc99610-f972-11f1-bb9b-cff8d1d957aa
md"""
## 3.6 基于相关系数的推荐系统

读取 `data/3_6_1.txt`（用户对物品的评分矩阵），用 `b = 0.5·cor(a) + 0.5` 把物品间相关系数归一化到 $[0,1]$ 得到相似度矩阵（`cor(a)` 等价于 Python 的 `np.corrcoef(a.T)`），并存为 `data/3_6_2.xlsx`。随后输入用户编号，找出其未评分项 `no` 与已评分项 `yb`，以相似度对已评分加权平均（`ys'*sim / sum(sim)`）预测未评分项的分数并打印。原 Python 用 `input()` 交互输入，Pluto 中改为直接修改 `user` 的值。
"""

# ╔═╡ cbc99610-f972-11f1-a0e1-f9e2f8a3dcd6
let
    a = readdlm(datapath("3_6_1.txt"))
    b = 0.5 .* cor(a) .+ 0.5
    c = DataFrame(b, :auto)
    XLSX.writetable(datapath("3_6_2.xlsx"), collect(eachcol(c)), string.(names(c)); overwrite=true)
    user = 1  # 原代码为 int(input())，此处改为要查询的用户编号（1-18）
    n = size(a, 2)
    no = findall(==(0), a[user, :])
    yb = setdiff(1:n, no)
    ys = a[user, yb]
    sc = zeros(length(no))
    for i in eachindex(no)
        sim = b[no[i], yb]
        sc[i] = dot(ys, sim) / sum(sim)
    end
    println("未评分项的编号为：", no)
    println("未评分项的分数为：", round.(sc; digits=4))
end

# ╔═╡ cbc99610-f972-11f1-9284-bdc5ec562d13
md"""
## 3.6 SVD 降维后再做基于相似度的推荐

同源数据的第二种做法：先对评分矩阵做 SVD，按奇异值平方累积贡献率达到 90% 选取前 `ind` 个主成分，得到降维表示 `b`；再用列范数构造归一化相似度 `d = 0.5·(b' b)/(c' c)+0.5` 存为 `data/3_6_3.xlsx`。同样查询用户编号，用降维后的相似度对已评分加权，预测未评分项分数。
"""

# ╔═╡ cbc99610-f972-11f1-8b98-1381843086c6
let
    a = readdlm(datapath("3_6_1.txt"))
    F = svd(a)
    sigma = F.S
    println(sigma)
    cs = cumsum(sigma .^ 2)
    rate = cs ./ cs[end]
    ind = findfirst(x -> x >= 0.9, rate)
    b = Diagonal(sigma[1:ind]) * F.U[:, 1:ind]' * a
    c = sqrt.(sum(b .^ 2; dims=1))
    d = 0.5 .* (b' * b) ./ (c' * c) .+ 0.5
    dd = DataFrame(d, :auto)
    XLSX.writetable(datapath("3_6_3.xlsx"), collect(eachcol(dd)), string.(names(dd)); overwrite=true)
    user = 1
    n = size(a, 2)
    no = findall(==(0), a[user, :])
    yb = setdiff(1:n, no)
    ys = a[user, yb]
    sc = zeros(length(no))
    for i in eachindex(no)
        sim = d[no[i], yb]
        sc[i] = dot(ys, sim) / sum(sim)
    end
    println("未评分项的编号为：", no)
    println("未评分项的分数为：", round.(sc; digits=4))
end

# ╔═╡ cbc99610-f972-11f1-a8db-039f91fe2042
md"""
## 3.7 用 SVD 做图像压缩

读取 `data/Lena.bmp` 并转为灰度浮点矩阵 `b`；对 `b` 做 SVD 得到 `p,d,q` 与矩阵秩 `R`。先绘制奇异值随序号的散点图；再取前 $K+1$ 个奇异值/奇异向量做低秩近似重建图像，用双子图（左原图、右重建图）逐档对比，并按压缩比 $1-K(m+n+1)/(mn)$ 统计 `CR`；最后绘制“奇异值个数—压缩比率”折线图。
"""

# ╔═╡ cbc99610-f972-11f1-ac5d-e3ac88d7cbdc
let
    img = load(datapath("Lena.bmp"))
    b = Float64.(Gray.(img))
    F = svd(b)
    p, d, q = F.U, F.S, F.Vt
    m, n = size(b)
    R = rank(b)
    fig = Figure()
    ax = Axis(fig[1, 1]; ylabel="奇异值", title="图像矩阵的奇异值")
    scatter!(ax, 1:length(d), d; color=:black)
    CR = Float64[]
    ks = 1:10:(div(R, 4) - 1)
    for K in ks
        recon = p[:, 1:(K+1)] * Diagonal(d[1:(K+1)]) * q[1:(K+1), :]
        src = m * n
        compress = K * (m + n + 1)
        ratio = (1 - compress / src) * 100
        push!(CR, ratio)
        println("Rank=", R, ":K=", K, "个：ratio=", round(ratio; digits=2), "%")
    end
    fig3 = Figure()
    ax4 = Axis(fig3[1, 1]; title="奇异值个数与压缩比率的关系", xlabel="奇异值个数", ylabel="压缩比率")
    lines!(ax4, collect(ks), CR; color=:blue)
    scatter!(ax4, collect(ks), CR; color=:blue, marker=:circle)
    fig3
end

# ╔═╡ Cell order:
# ╟─cbbe9992-f972-11f1-9ef5-0d1edc5b9b61
# ╠═cbc4b410-f972-11f1-a971-c33a973d3332
# ╟─cbc6d6f0-f972-11f1-b5ee-fdeb32e11e74
# ╠═cbc8abb0-f972-11f1-afde-5911c34b0bb0
# ╟─cbc99610-f972-11f1-9060-f5c33dfe472e
# ╟─cbc99610-f972-11f1-98fc-8f28175fb35e
# ╠═cbc99610-f972-11f1-ab77-3dbddc2f023e
# ╟─cbc99610-f972-11f1-91fe-630defb8998a
# ╠═cbc99610-f972-11f1-8967-c7102a311957
# ╟─cbc99610-f972-11f1-851e-5195a3aec17b
# ╠═cbc99610-f972-11f1-a0e6-c7d92863919b
# ╟─cbc99610-f972-11f1-84ef-6b65946ea166
# ╠═cbc99610-f972-11f1-b69a-7f9ed4df351e
# ╟─cbc99610-f972-11f1-89e1-05cc26eeaa3f
# ╟─cbc99610-f972-11f1-8d29-41ee4c0ec5aa
# ╠═cbc99610-f972-11f1-b308-cdd13447a5af
# ╟─cbc99610-f972-11f1-9f26-0780e010395f
# ╠═cbc99610-f972-11f1-8570-89abd6601458
# ╟─cbc99610-f972-11f1-80d3-0f2dae7ae37f
# ╠═cbc99610-f972-11f1-b913-3b89b1419b98
# ╟─cbc99610-f972-11f1-bb9b-cff8d1d957aa
# ╠═cbc99610-f972-11f1-a0e1-f9e2f8a3dcd6
# ╟─cbc99610-f972-11f1-9284-bdc5ec562d13
# ╠═cbc99610-f972-11f1-8b98-1381843086c6
# ╟─cbc99610-f972-11f1-a8db-039f91fe2042
# ╠═cbc99610-f972-11f1-ac5d-e3ac88d7cbdc

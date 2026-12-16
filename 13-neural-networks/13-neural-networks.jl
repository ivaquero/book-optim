### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd79fd0-f972-11f1-bcda-3f8427504a15
md"""
## 依赖导入

本 notebook 涉及灰色预测 GM(1,1)、马尔可夫链平稳分布与状态转移、转移频数统计，以及神经网络与感知器建模。
"""

# ╔═╡ cbd79fd0-f972-11f1-899b-35cd4f36bf25
begin
    using CairoMakie
    using LinearAlgebra, Statistics
    using DelimitedFiles
    using Ipopt
    using Random

    function datapath(name::AbstractString)
        for base in (pwd(), joinpath(pwd(), ".."), @__DIR__, joinpath(@__DIR__, ".."))
            p = joinpath(base, "data", name)
            isfile(p) && return p
        end
        return joinpath("data", name)
    end

    # 统计子串 c 在 s 中出现的次数（等价于原 mfind 的长度：s[x:x+2]==c 的 x 计数）
    function mfind_count(s::AbstractString, c::AbstractString)
        cnt = 0
        for x in firstindex(s):(lastindex(s)-1)
            if s[x] == c[1] && s[x+1] == c[2]
                cnt += 1
            end
        end
        return cnt
    end

    # numpy.random.RandomState(seed).permutation(n) 的 MT19937 兼容实现（用于复现
    # sklearn Perceptron 默认 random_state=0 时的样本洗牌顺序）
    function np_permutations(n::Int, seed::Integer, nepochs::Int)
        mt = zeros(UInt32, 624)
        mt[1] = UInt32(seed & 0xffffffff)
        for i in 2:624
            mt[i] = UInt32(1812433253) * (mt[i-1] ⊻ (mt[i-1] >> 30)) + UInt32(i - 1)
        end
        idx = 624
        function genrand()
            if idx >= 624
                for i in 1:624
                    y = (mt[i] & UInt32(0x80000000)) ⊻ (mt[i%624+1] & UInt32(0x7fffffff))
                    mt[i] = mt[(i+396)%624+1] ⊻ (y >> 1)
                    isodd(y) && (mt[i] ⊻= UInt32(0x9908b0df))
                end
                idx = 0
            end
            y = mt[idx+1]
            idx += 1
            y ⊻= y >> 11
            y ⊻= (y << 7) & UInt32(0x9d2c5680)
            y ⊻= (y << 15) & UInt32(0xefc60000)
            y ⊻= y >> 18
            return y
        end
        rk_interval(maxv::Int) = begin
            mask = UInt32(maxv)
            mask |= mask >> 1
            mask |= mask >> 2
            mask |= mask >> 4
            mask |= mask >> 8
            mask |= mask >> 16
            while true
                v = genrand() & mask
                v <= maxv && return Int(v)
            end
        end
        perms = Vector{Vector{Int}}()
        for _ in 1:nepochs
            a = collect(1:n)
            for i in (n-1):-1:1
                j = rk_interval(i)
                a[i+1], a[j+1] = a[j+1], a[i+1]
            end
            push!(perms, a)
        end
        return perms
    end

    # 单隐层 MLP（与 sklearn MLPClassifier/MLPRegressor 的 solver="lbfgs" 对应）：
    # 隐层/输出层激活 act ∈ (:logistic, :identity)；task=:cls 为二元交叉熵，task=:reg 为
    # 0.5*MSE；L2 正则只作用于权重（不含偏置），系数 alpha/n。用 Ipopt 的拟牛顿法迭代求解。
    function mlp_train(X, y, h; task=:cls, act=:logistic, alpha=1e-4, seed=3,
        maxiter=1000, fscale=1.0, tol=1e-8)
        n, d = size(X)
        yv = vec(y)
        rng = MersenneTwister(seed)
        factor = act == :logistic ? 2.0 : 6.0
        b1b = sqrt(factor / (d + h))
        b2b = sqrt(factor / (h + 1))
        W1 = (2 .* rand(rng, d, h) .- 1) .* b1b
        b1 = (2 .* rand(rng, h) .- 1) .* b1b
        W2 = (2 .* rand(rng, h, 1) .- 1) .* b2b
        b2 = (2 .* rand(rng, 1) .- 1) .* b2b
        nw1 = d * h
        nw2 = h
        θ0 = vcat(vec(W1), b1, vec(W2), b2)
        nθ = length(θ0)

        function unpack(θ)
            W1 = reshape(θ[1:nw1], d, h)
            b1 = view(θ, (nw1+1):(nw1+h))
            W2 = reshape(view(θ, (nw1+h+1):(nw1+h+nw2)), h, 1)
            b2 = θ[end]
            return W1, b1, W2, b2
        end

        log1pexp(z) = z > 0 ? z + log1p(exp(-z)) : log1p(exp(z))

        function fg(θ)
            W1, b1, W2, b2 = unpack(θ)
            Z1 = X * W1 .+ b1'
            A1 = act == :logistic ? 1 ./ (1 .+ exp.(-Z1)) : Z1
            z2 = vec(A1 * W2 .+ b2')
            reg = 0.5 * alpha / n * (sum(abs2, W1) + sum(abs2, W2))
            if task == :cls
                p = 1 ./ (1 .+ exp.(-z2))
                loss = mean(log1pexp.(z2) .- yv .* z2) + reg
                dZ2 = reshape((p .- yv) ./ n, n, 1)
            else
                loss = 0.5 * mean((z2 .- yv) .^ 2) + reg
                dZ2 = reshape((z2 .- yv) ./ n, n, 1)
            end
            dW2 = A1' * dZ2 .+ (alpha / n) .* W2
            db2 = vec(sum(dZ2, dims=1))
            dA1 = dZ2 * W2'
            dZ1 = act == :logistic ? dA1 .* (A1 .* (1 .- A1)) : dA1
            dW1 = X' * dZ1 .+ (alpha / n) .* W1
            db1 = vec(sum(dZ1, dims=1))
            g = vcat(vec(dW1), db1, vec(dW2), db2)
            return loss / fscale, g ./ fscale
        end

        prob = Ipopt.CreateIpoptProblem(nθ, fill(-1e19, nθ), fill(1e19, nθ), 0,
            Float64[], Float64[], 0, 0,
            θ -> fg(θ)[1], (θ, g) -> nothing,
            (θ, g) -> (g.=fg(θ)[2]; nothing),
            (θ, r, c, v) -> nothing, nothing)
        Ipopt.AddIpoptIntOption(prob, "print_level", 0)
        Ipopt.AddIpoptStrOption(prob, "sb", "yes")
        Ipopt.AddIpoptStrOption(prob, "hessian_approximation", "limited-memory")
        Ipopt.AddIpoptIntOption(prob, "limited_memory_max_history", 10)
        Ipopt.AddIpoptIntOption(prob, "max_iter", maxiter)
        Ipopt.AddIpoptNumOption(prob, "tol", tol)
        prob.x .= θ0
        status = Ipopt.IpoptSolve(prob)
        W1, b1, W2, b2 = unpack(copy(prob.x))
        predict = function (Xnew)
            Z1 = Xnew * W1 .+ b1'
            A1 = act == :logistic ? 1 ./ (1 .+ exp.(-Z1)) : Z1
            z2 = vec(A1 * W2 .+ b2')
            return task == :cls ? 1 ./ (1 .+ exp.(-z2)) : z2
        end
        return (; loss=prob.obj_val * fscale, status, predict)
    end
end

# ╔═╡ cbd79fd0-f972-11f1-beb4-7f524ad6a134
md"""
## 全局绘图配置

用 `set_theme!` 统一字号 15、指定中文字体（SimHei）为后续图形设置全局主题，保证 13.12 图中中文标签正常显示（对应 matplotlib 的 `font.size=15`、`font.family="SimHei"`）。
"""

# ╔═╡ cbd79fd0-f972-11f1-99b3-f98d425c5094
let
    cjk = isfile("C:/Windows/Fonts/simhei.ttf") ? "C:/Windows/Fonts/simhei.ttf" : "Arial"
    set_theme!(fontsize=15, fonts=(; regular=cjk, bold=cjk))
    nothing
end

# ╔═╡ cbd79fd0-f972-11f1-8273-5732b756c56b
md"""
## 13.4  灰色预测 GM(1,1) 模型

对原始序列 x0 作一次累加得 x1，用紧邻均值生成 z，构造背景矩阵 $B=[-z, z^2]$，以最小二乘 `pinv(B)*x0[1:]` 拟合参数 u（发展系数 a、grey 作用量 b）。再由解的闭式表达式定义 `x(t)`（累加预测序列），`diff` 还原得 xh0，计算预测残差 ea 与相对误差 er（%）。（源程序 ex15_4.py）
"""

# ╔═╡ cbd79fd0-f972-11f1-9789-65f8e2d1af65
let
    x0 = [4.93, 2.33, 3.87, 4.35, 6.63, 7.15, 5.37, 6.39, 7.81, 8.35]
    n = length(x0)
    x1 = cumsum(x0)
    z = (x1[2:end] .+ x1[1:(end-1)]) ./ 2
    B = hcat(-z, z .^ 2)
    u = pinv(B) * x0[2:end]
    println("参数 u：", round.(u, digits=4))
    xt(t) = u[1] * x0[1] / (u[2] * x0[1] + (u[1] - u[2] * x0[1]) * exp(u[1] * t))
    xh1 = xt.(0:(n-1))
    xh0 = vcat(x0[1], diff(xh1))
    ea = x0 .- xh0
    er = abs.(ea) ./ x0 .* 100
    nothing
end

# ╔═╡ cbd79fd0-f972-11f1-8f09-07cce3afe1a8
md"""
## 13.5  相邻状态转移频数统计（2 状态）

读取 `data/15_5.txt` 并去掉空白字符（换行/回车，等价于 Python `replace("\n","")` 且兼容文件 CRLF）得到状态序列字符串 s。`mfind_count(s,c)` 返回二字符子串 c 在 s 中所有（重叠）出现次数。遍历状态对 (i,j)，统计 “i 之后紧跟 j” 的出现次数填入转移频数矩阵 a，打印矩阵及各行之和。（源程序 ex15_5.py）
"""

# ╔═╡ cbd79fd0-f972-11f1-ae96-6396bfb4fc2c
let
    s = replace(read(datapath("15_5.txt"), String), r"\s+" => "")
    a = zeros(2, 2)
    for i in 0:1, j in 0:1
        a[i+1, j+1] = mfind_count(s, string(i) * string(j))
    end
    println("统计数据矩阵 a:\n", a)
    println("a 的行和：", vec(sum(a, dims=2)))
end

# ╔═╡ cbd79fd0-f972-11f1-88d8-b1e187aed0ec
md"""
## 13.6  相邻状态转移频数统计（4 状态）

与上一格方法相同，但先去掉空格与换行（正则 `\s+` 一次去除），状态编号 1~4，构造 4×4 转移频数矩阵 a，打印矩阵与各行之和。（源程序 ex15_6.py）
"""

# ╔═╡ cbd79fd0-f972-11f1-a94c-59847b703bd3
let
    s = replace(read(datapath("15_6.txt"), String), r"\s+" => "")
    a = zeros(4, 4)
    for i in 1:4, j in 1:4
        a[i, j] = mfind_count(s, string(i) * string(j))
    end
    println("统计数据矩阵 a:\n", a)
    println("a 的行和：", vec(sum(a, dims=2)))
end

# ╔═╡ cbd79fd0-f972-11f1-bf4d-15dd2b03fa1d
md"""
## 13.7  马尔可夫链多步状态转移

初始分布 P1（行向量 1×3）与一步转移矩阵 P（3×3）用普通矩阵表示，计算三步后分布 `P4 = P1 * P^3` 并打印。（源程序 ex15_7.py）
"""

# ╔═╡ cbd79fd0-f972-11f1-af50-63360c78f1a7
let
    P1 = [0.2 0.4 0.4]
    P = [0.8 0.1 0.1; 0.5 0.1 0.4; 0.5 0.3 0.2]
    P4 = P1 * P^3
    println("P4:", P4)
end

# ╔═╡ cbd79fd0-f972-11f1-b080-199d644cdfe8
md"""
## 13.8  马尔可夫链平稳分布

本节的 (1) 用线性方程组求解平稳分布（源程序 ex15_8_1.py）：把 πP=π 与 Σπ=1 联立，系数矩阵 `a = vcat(p' - I, ones(1,3))`、常数项 `b = vcat(zeros(3), 1)`，以 `pinv(a)*b` 求最小二乘数值解并保留 4 位打印。
"""

# ╔═╡ cbd79fd0-f972-11f1-b0df-659ece9be43e
let
    p = [0.8 0.1 0.1; 0.5 0.1 0.4; 0.5 0.3 0.2]
    a = vcat(p' .- Matrix{Float64}(I, 3, 3), ones(1, 3))
    b = vcat(zeros(3), 1.0)
    x = pinv(a) * b
    println("解为：", round.(x, digits=4))
end

# ╔═╡ cbd79fd0-f972-11f1-911a-67f7f28e8ea0
md"""
本节的 (2) 改用特征值法（源程序 ex15_8_2.py）：对 `p'` 作特征分解，取对应特征值 1 的特征向量并归一化（`s = v / sum(v)`）得平稳分布并打印。numpy 的 `eig` 按 LAPACK 输出顺序把 λ=1 放在第 0 列且结果为复数类型；Julia `eigen` 按特征值升序排列，故先按 `argmin(abs.(vals .- 1))` 找到 λ=1 的列再归一化，数值与 `[0.7143, 0.131, 0.1548]` 一致（虚部为 0）。
"""

# ╔═╡ cbd79fd0-f972-11f1-8179-07877b883a1c
let
    p = [0.8 0.1 0.1; 0.5 0.1 0.4; 0.5 0.3 0.2]
    F = eigen(p')
    idx = argmin(abs.(F.values .- 1.0))
    s = F.vectors[:, idx]
    s = s ./ sum(s)
    println("求得特征向量为：", round.(s, digits=4))
end

# ╔═╡ cbd79fd0-f972-11f1-a8a8-9ba960639384
md"""
## 13.9  马尔可夫链平稳分布（另一转移矩阵）

方法与 13.8(1) 相同（线性方程组 + 最小二乘），仅转移矩阵 p 换为另一矩阵；同样联立 πP=π 与 Σπ=1 求解。打印数值解（保留 4 位）。（源程序 ex15_9.py）
"""

# ╔═╡ cbd79fd0-f972-11f1-b556-e1c007f8a1cf
let
    p = [0.2 0.8 0.0; 0.8 0.0 0.2; 0.1 0.3 0.6]
    a = vcat(p' .- Matrix{Float64}(I, 3, 3), ones(1, 3))
    b = vcat(zeros(3), 1.0)
    x = pinv(a) * b
    println("解为：", round.(x, digits=4))
end

# ╔═╡ cbd79fd0-f972-11f1-835d-01af2796d65f
md"""
## 13.10  感知器分类模型

构造二维训练样本 x0 与标签 y0，用感知器算法拟合并打印系数 coef、截距 intercept、训练集分类精度，以及对样本 [-0.5,0.2] 的预测值。（源程序 ex15_10.py）

Julia 适配说明：sklearn `Perceptron()` 封装了 `SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1, penalty=None)`，默认 `shuffle=True, random_state=0`，逐样本以学习率 1 更新（当 $y_i(w^Tx_i+b)\le 0$ 时 $w\\leftarrow w+y_ix_i$、$b\\leftarrow b+y_i$），并因 `tol=1e-3` 提前停止。这里直接实现该更新规则；为复现默认 `random_state=0` 的样本顺序，`np_permutations` 按 numpy `RandomState` 的 MT19937 算法生成洗牌排列（sklearn 内部种子为 `RandomState(0).randint(2^31-1)=209652396`，首个 epoch 顺序为 0 起始的 [1,3,2,0]）。结果是 `coef = [-1.3 -0.5]`、`intercept = [0.0]`、精度 1.0、预测 [1]，与 sklearn 默认输出完全一致。
"""

# ╔═╡ cbd79fd0-f972-11f1-9e8e-2d924c73b7df
let
    x0 = [-0.5 -0.5; -0.5 0.5; 0.3 -0.5; 0.0 1.0]
    y0 = [1, 1, 0, 0]
    perms = np_permutations(4, 209652396, 100)
    w = zeros(2)
    b = 0.0
    ys = [y == 1 ? 1.0 : -1.0 for y in y0]
    for perm in perms
        changed = false
        for i in perm
            if ys[i] * (dot(@view(x0[i, :]), w) + b) <= 0
                w .+= ys[i] .* x0[i, :]
                b += ys[i]
                changed = true
            end
        end
        changed || break
    end
    coef = reshape(w, 1, 2)
    intercept = [b]
    score = mean(ifelse.(x0 * w .+ b .> 0, 1, 0) .== y0)
    pred_new = ifelse(dot([-0.5, 0.2], w) + b > 0, 1, 0)
    println("模型系数和常数项分别为：", coef, ",", intercept)
    println("模型精度：", float(score))
    println("预测值为：", [pred_new])
end

# ╔═╡ cbd79fd0-f972-11f1-9c77-fd4a6b7fe62a
md"""
## 13.11  MLP 分类器判别样本类别

读取 `data/15_11.txt`，前 10 行为训练样本 x0、其余为待判样本 x。对训练样本逐列取最大值 m1/最小值 m2 做极差标准化，其中第 2 列（x2）为逆向指标单独处理；标号 y0 取 5 个 0、5 个 1。用 `MLPClassifier(solver="lbfgs", activation="logistic", hidden_layer_sizes=30)` 拟合，对待判样本作同样标准化后预测类别、各类别概率与训练集准确率。（源程序 ex15_11.py）

Julia 适配说明：`mlp_train` 实现同结构的单隐层网络（8→30 logistic→1 logistic），目标为二元交叉熵加 L2 正则（alpha=1e-4，仅权重，按样本数平均），用 Ipopt 的有限内存拟牛顿法求解，权重按 sklearn 的 Glorot 均匀初始化（logistic 时 factor=2）并以固定种子生成。原 Python 代码未固定 `random_state`，sklearn 每次运行的随机初始化与 L-BFGS 路径不同，所得概率会有波动（例如第一个待判样本属类别 1 的概率约 0.94~0.99）；Julia 用确定性种子 3（目标按 1e3 缩放改善数值条件）收敛到损失 0.00155，输出待判类别仍为 [1, 0]、训练准确率 1.0，概率约为 [[0.0007, 0.9993], [1.0000, 4.9e-6]]，属于同类判别结果。
"""

# ╔═╡ cbd79fd0-f972-11f1-bc1a-8d53f1aaca45
let
    a = readdlm(datapath("15_11.txt"))
    x0 = a[1:10, :]
    x = a[11:end, :]
    m1 = vec(maximum(x0, dims=1))
    m2 = vec(minimum(x0, dims=1))
    bx0 = (x0 .- m2') ./ (m1' .- m2')
    bx0[:, 2] = (m1[2] .- x0[:, 2]) ./ (m1[2] - m2[2])
    y0 = vcat(zeros(5), ones(5))
    md = mlp_train(bx0, y0, 30; task=:cls, act=:logistic, seed=3, fscale=1000.0)
    bx = (x .- m2') ./ (m1' .- m2')
    bx[:, 2] = (m1[2] .- x[:, 2]) ./ (m1[2] - m2[2])
    p1 = md.predict(bx)
    yh = Int.(p1 .> 0.5)
    prob = hcat(1 .- p1, p1)
    println("待判样本类别：,", yh)
    println("属于各个类别的概率：\n", prob)
    println("训练样本的测试准确度：", mean((md.predict(bx0) .> 0.5) .== y0))
end

# ╔═╡ cbd79fd0-f972-11f1-9cde-5fad3478a4e2
md"""
## 13.12  MLP 回归器预测与拟合曲线

读取 `data/15_12.txt`，前三列为特征 x0、第四列为目标 y0。将 x0 极差标准化并映射到 [-1,1]（`2*(x0-m2)/(m1-m2)-1`）；用 `MLPRegressor(solver="lbfgs", activation="identity", hidden_layer_sizes=10)` 拟合。对新输入 x 作同样标准化后预测并打印；再对已知数据回测得相对误差，最后绘制 1990–2009 年原始数据与预测数据的对比曲线。（源程序 ex15_12.py）

Julia 适配说明：`mlp_train` 用相同结构（3→10 identity→1 identity，损失 0.5*MSE + L2 正则 alpha=1e-4，仅权重）与 Ipopt 拟牛顿法训练；原 sklearn 同样未固定 `random_state`，但该回归问题不同随机初始化的结果非常接近。Julia 固定种子 3（目标按 1e6 缩放）得到预测值 [54449.6164, 56573.6837]（原 Python 参考为 [54449.6163, 56573.6835]），20 个训练样本的相对误差保留 4 位后与参考逐项一致；曲线图改用 CairoMakie 绘制（虚线圆点=原始数据，实线星号=预测数据，横轴刻度旋转 55°）。
"""

# ╔═╡ cbd79fd0-f972-11f1-b6fc-6730b9926509
let
    a = readdlm(datapath("15_12.txt"))
    x0 = a[:, 1:3]
    y0 = a[:, 4]
    m1 = vec(maximum(x0, dims=1))
    m2 = vec(minimum(x0, dims=1))
    bx0 = 2 .* (x0 .- m2') ./ (m1' .- m2') .- 1
    md = mlp_train(bx0, y0, 10; task=:reg, act=:identity, seed=3, fscale=1e6)
    x = [73.39 3.9635 0.9880; 75.55 4.0975 1.0268]
    bx = 2 .* (x .- m2') ./ (m1' .- m2') .- 1
    yh = md.predict(bx)
    println("预测值为：,", round.(yh, digits=4))
    yh0 = md.predict(bx0)
    delta = abs.(yh0 .- y0) ./ y0 .* 100
    println("已知数据预测的相对误差：", round.(delta, digits=4))
    t = collect(1990:2009)
    fig = Figure(size=(800, 480))
    ax = Axis(fig[1, 1]; xticks=(t, string.(t)), xticklabelrotation=55π / 180)
    c1 = RGBf(0.122, 0.467, 0.706)
    c2 = RGBf(1.0, 0.498, 0.055)
    lines!(ax, t, y0; linestyle=:dash, color=c1, label="原始数据")
    scatter!(ax, t, y0; marker=:circle, color=c1)
    lines!(ax, t, yh0; color=c2, label="预测数据")
    scatter!(ax, t, yh0; marker=:star5, color=c2)
    axislegend(ax)
    fig
end

# ╔═╡ Cell order:
# ╟─cbd79fd0-f972-11f1-bcda-3f8427504a15
# ╠═cbd79fd0-f972-11f1-899b-35cd4f36bf25
# ╟─cbd79fd0-f972-11f1-beb4-7f524ad6a134
# ╠═cbd79fd0-f972-11f1-99b3-f98d425c5094
# ╟─cbd79fd0-f972-11f1-8273-5732b756c56b
# ╠═cbd79fd0-f972-11f1-9789-65f8e2d1af65
# ╟─cbd79fd0-f972-11f1-8f09-07cce3afe1a8
# ╠═cbd79fd0-f972-11f1-ae96-6396bfb4fc2c
# ╟─cbd79fd0-f972-11f1-88d8-b1e187aed0ec
# ╠═cbd79fd0-f972-11f1-a94c-59847b703bd3
# ╟─cbd79fd0-f972-11f1-bf4d-15dd2b03fa1d
# ╠═cbd79fd0-f972-11f1-af50-63360c78f1a7
# ╟─cbd79fd0-f972-11f1-b080-199d644cdfe8
# ╠═cbd79fd0-f972-11f1-b0df-659ece9be43e
# ╟─cbd79fd0-f972-11f1-911a-67f7f28e8ea0
# ╠═cbd79fd0-f972-11f1-8179-07877b883a1c
# ╟─cbd79fd0-f972-11f1-a8a8-9ba960639384
# ╠═cbd79fd0-f972-11f1-b556-e1c007f8a1cf
# ╟─cbd79fd0-f972-11f1-835d-01af2796d65f
# ╠═cbd79fd0-f972-11f1-9e8e-2d924c73b7df
# ╟─cbd79fd0-f972-11f1-9c77-fd4a6b7fe62a
# ╠═cbd79fd0-f972-11f1-bc1a-8d53f1aaca45
# ╟─cbd79fd0-f972-11f1-9cde-5fad3478a4e2
# ╠═cbd79fd0-f972-11f1-b6fc-6730b9926509

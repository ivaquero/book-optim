### A Pluto.jl notebook ###
# v0.20.28

using Markdown
using InteractiveUtils

# ╔═╡ cbd86320-f972-11f1-91b9-09c598482322
md"""
## 依赖导入

数值方法一节：二维 Poisson 方程五点格式差分（4×4 小网格直接解线性方程组、50×50 大网格用稀疏矩阵组装并求解）与一维反应-扩散方程的隐式格式时间推进；解以 3D 曲面展示。用 `LinearAlgebra` 解线性方程组、`SparseArrays` 组装五点格式与三对角系数矩阵、`CairoMakie` 绘制 3D 曲面。
"""

# ╔═╡ cbd86320-f972-11f1-9094-9727aea60ea8
begin
    using CairoMakie, LinearAlgebra, SparseArrays
end

# ╔═╡ cbd86320-f972-11f1-8e9d-afbe999f93d5
md"""
## 全局绘图配置

设置全局绘图的字号为 15，使后续曲面图的坐标标签正常显示。
"""

# ╔═╡ cbd86320-f972-11f1-b62d-c31282f2c025
let
    set_theme!(fontsize=15)
    nothing
end

# ╔═╡ cbd86320-f972-11f1-a633-2f2fed068017
md"""
## 15.4  五点差分格式的直接线性求解（4×4 例）

定解函数 $f(x,y)=\ln((1+x)^2+y^2)$ 给出边界值：单位正方形步长 $h=1/3$，4×4 节点网格 `u = zeros(4, 4)`（m=n=4），u[1,:]、u[end,:] 两行与 u[:,1]、u[:,end] 两列分别在 x=0/1、y=0/1 边界上采样 f。内部 4 个节点满足五点方程 $-4u+\text{四邻和}=\text{边界贡献的相反数}$：按顺序 [u(2,1)+u(1,2), u(4,2)+u(3,1), u(2,4)+u(1,3), u(3,4)+u(4,3)] 取负得常数项 b，五点系数矩阵 a 主对角 -4、邻点 1，`inv(a) * b` 解出内部节点值并 round 4 位打印（源程序 ex17_4.py）。
"""

# ╔═╡ cbd86320-f972-11f1-bdcc-a32e0c42077c
let
    f(x, y) = log.((1 .+ x) .^ 2 .+ y .^ 2)
    u = zeros(4, 4)
    m = 4
    n = 4
    h = 1 / 3
    u[1, :] = f(0, (0:(m-1)) .* h)
    u[end, :] = f(1, (0:(m-1)) .* h)
    u[:, 1] = f((0:(n-1)) .* h, 0)
    u[:, end] = f((0:(n-1)) .* h, 1)
    b = -[u[2, 1] + u[1, 2], u[4, 2] + u[3, 1], u[2, 4] + u[1, 3], u[3, 4] + u[4, 3]]
    a = [-4.0 1 1 0; 1 -4 0 1; 1 0 -4 1; 0 1 1 -4]
    x = inv(a) * b
    println("解 x: ", round.(x, digits=4))
end

# ╔═╡ cbd86320-f972-11f1-8a69-27e932e08380
md"""
## 15.5  五点格式解 Poisson 方程的稀疏组装与曲面

$M=50$，把 $[0,1]^2$ 等分（hx=hy=1/(M-1)），构造网格坐标矩阵 `X, Y`（X 沿行不变、Y 沿列不变，对应 `np.meshgrid(x1, y1)`）。三个函数：`rhs_func` 取源项 $20\cos(3\pi x)\sin(2\pi y)$ 在内部节点的值，先按行展开再按 `g[i::M-2]` 重排后展平（其内部直接引用全局 X、Y 而非形参）；`bc_dirichlet` 构造四条 Dirichlet 边界（左 $y^2$、右 1、顶 $x^3$、底 1），上下边界写入 g1 的固定位置，左右边界并入右端向量 g，返回 g 与四段边界值；`generate_lhs_matrix` 用 `spdiagm` 与 `kron` 组装五点格式系数矩阵：主对角 $2(1+\alpha)$（$\alpha=h_x^2/h_y^2$）、上下对角 -1，块间耦合 $-I$ 由 Kronecker 积实现。右端项 `rhs = frhs·hx² + g`，`A \ rhs` 解出内部值，reshape 填回 U 并补齐四边边界，打印数值解。最后用 `Axis3` 与 `surface!`（coolwarm 色图）展示曲面（源程序 ex17_5.py）。
"""

# ╔═╡ cbd86320-f972-11f1-a524-33e2b0d49087
let
    M = 50
    (x0, xf) = (0.0, 1.0)
    (y0, yf) = (0.0, 1.0)
    hx = (xf - x0) / (M - 1)
    hy = (yf - y0) / (M - 1)
    x1 = collect(range(x0, xf, length=M))
    y1 = collect(range(y0, yf, length=M))
    X = repeat(reshape(x1, 1, M), M, 1)
    Y = repeat(reshape(y1, M, 1), 1, M)

    function rhs_func(x, y, M; X=X, Y=Y)
        g = vec(permutedims(20 .* cos.(3π .* X[2:(M-1), 2:(M-1)]) .* sin.(2π .* Y[2:(M-1), 2:(M-1)])))
        n = M - 2
        f = [g[i:n:end] for i in 1:n]
        return reduce(vcat, f)
    end

    function bc_dirichlet(x, y, M)
        lBC = y[:, 1] .^ 2
        leftBC = lBC[2:(M-1)]
        rBC = ones(M)
        rightBC = rBC[2:(M-1)]
        tBC = x[1, :] .^ 3
        topBC = tBC[2:(M-1)]
        bBC = ones(M)
        bottomBC = bBC[2:(M-1)]
        n = M - 2
        g1 = zeros(n^2)
        for i in 1:n
            g1[n*(i-1)+1] = topBC[i]
        end
        for j in 1:n
            g1[n*j] = bottomBC[j]
        end
        leftBCk = vcat(leftBC, zeros(n^2 - n))
        rightBCk = vcat(zeros(n^2 - n), rightBC)
        g = g1 .+ leftBCk .+ rightBCk
        return [g, lBC, tBC, rBC, bBC]
    end

    function generate_lhs_matrix(M, hx, hy)
        alpha = hx^2 / hy^2
        n = M - 2
        main_diag = fill(2 * (1 + alpha), n)
        off_diag = fill(-1.0, n)
        B = spdiagm(0 => main_diag, -1 => off_diag[1:(n-1)], 1 => off_diag[1:(n-1)])
        C = spdiagm(0 => fill(-1.0, n))
        e1 = sparse(1.0I, n, n)
        A1 = kron(e1, B)
        e2 = spdiagm(-1 => ones(n - 1), 1 => ones(n - 1))
        A2 = kron(e2, C)
        return A1 + A2
    end

    frhs = rhs_func(X, Y, M)
    fbc = bc_dirichlet(X, Y, M)
    rhs = frhs .* (hx^2) .+ fbc[1]
    A = generate_lhs_matrix(M, hx, hy)
    V = A \ rhs
    V = reshape(V, M - 2, M - 2)
    U = zeros(M, M)
    U[2:(M-1), 2:(M-1)] .= V
    U[:, 1] .= fbc[2]
    U[1, :] .= fbc[3]
    U[:, M] .= fbc[4]
    U[M, :] .= fbc[5]
    println("所求的数值解为：\n", U)

    fig = Figure(size=(700, 550))
    ax = Axis3(fig[1, 1]; xlabel="x", ylabel="y", zlabel="u",
        elevation=20π/180, azimuth=-106π/180)
    surface!(ax, x1, y1, permutedims(U); colormap=:coolwarm)
    fig
end

# ╔═╡ cbd86320-f972-11f1-9c6d-472af7d2f9ac
md"""
## 15.6  一维反应-扩散方程的隐式差分格式

空间 M=50、时间 N=60 个节点；dx、dt 为空间/时间步长，扩散系数 D=0.1、反应率 $\alpha=-3$，网格比 $r=dt\,D/dx^2$、$s=dt\,\alpha$。隐式格式的系数矩阵 A 为三对角（主对角 $1+2r-s$、上下对角 $-r$），由 `spdiagm` 构造。初值 $U[:,1]=4x-4x^2$，边界 $U[1,:]=U[end,:]=0$。对每个时间层 k=2…N：把上一时刻层内值 b2 与边界贡献 [r·U[1,k-1], r·U[end,k-1]]（中间插入零向量补成三对角相邻项）相加得常数项 b，`A \ b` 解出当前层内部值。最后用 `Axis3` 与 `surface!`（coolwarm 色图、无描边线宽、t 刻度 0~0.2）绘制解曲面（源程序 ex17_6.py）。
"""

# ╔═╡ cbd86320-f972-11f1-abc4-cf42a327bd2b
let
    M = 50
    N = 60
    x0 = 0
    xL = 1
    dx = (xL - x0) / (M - 1)
    t0 = 0
    tF = 0.2
    dt = (tF - t0) / (N - 1)
    D = 0.1
    alpha = -3
    r = dt * D / dx^2
    s = dt * alpha
    xspan = collect(range(x0, xL, length=M))
    tspan = collect(range(t0, tF, length=N))
    n = M - 2
    main_diag = (1 + 2r - s) .* ones(n)
    off_diag = -r .* ones(M - 3)
    A = spdiagm(0 => main_diag, -1 => off_diag, 1 => off_diag)

    U = zeros(M, N)
    U[:, 1] .= 4 .* xspan .- 4 .* xspan .^ 2
    U[1, :] .= 0.0
    U[end, :] .= 0.0
    for k in 2:N
        c = zeros(M - 4)
        b1 = [r * U[1, k-1], r * U[end, k-1]]
        b1 = vcat(b1[1], c, b1[2])
        b2 = U[2:(M-1), k-1]
        b = b1 .+ b2
        U[2:(M-1), k] .= A \ b
    end

    fig = Figure(size=(700, 550))
    ax = Axis3(fig[1, 1]; xlabel="t", ylabel="x", zlabel="u",
        xticks=([0, 0.05, 0.1, 0.15, 0.2], ["0", "0.05", "0.1", "0.15", "0.2"]))
    surface!(ax, tspan, xspan, permutedims(U); colormap=:coolwarm)
    fig
end

# ╔═╡ Cell order:
# ╟─cbd86320-f972-11f1-91b9-09c598482322
# ╠═cbd86320-f972-11f1-9094-9727aea60ea8
# ╟─cbd86320-f972-11f1-8e9d-afbe999f93d5
# ╠═cbd86320-f972-11f1-b62d-c31282f2c025
# ╟─cbd86320-f972-11f1-a633-2f2fed068017
# ╠═cbd86320-f972-11f1-bdcc-a32e0c42077c
# ╟─cbd86320-f972-11f1-8a69-27e932e08380
# ╠═cbd86320-f972-11f1-a524-33e2b0d49087
# ╟─cbd86320-f972-11f1-9c6d-472af7d2f9ac
# ╠═cbd86320-f972-11f1-abc4-cf42a327bd2b

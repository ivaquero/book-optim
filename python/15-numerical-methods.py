import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 依赖导入

    数值方法一节：二维 Poisson 方程五点格式差分（4×4 小网格直接解线性方程组、50×50 大网格用 scipy.sparse 组装并 `spsolve` 求解）与一维反应-扩散方程的隐式格式时间推进；解以 3D 曲面展示。导入 matplotlib、numpy 与 scipy.sparse。
    """)


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    return np, plt, sparse, spsolve


@app.cell
def _(plt):
    plt.rc("font", size=15)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 15.4  五点差分格式的直接线性求解（4×4 例）

    定解函数 $f(x,y)=\ln((1+x)^2+y^2)$ 给出边界值：单位正方形步长 $h=1/3$，4×4 节点网格 `u = np.zeros((4, 4))`（m=n=4），u[0,:]、u[-1,:] 两行与 u[:,0]、u[:,-1] 两列分别在 x=0/1、y=0/1 边界上采样 f。内部 4 个节点满足五点方程 $-4u+\text{四邻和}=\text{边界贡献的相反数}$：按顺序 [u(1,0)+u(0,1), u(3,1)+u(2,0), u(1,3)+u(0,2), u(2,3)+u(3,2)] 取负得常数项 b，五点系数矩阵 a 主对角 -4、邻点 1，`np.linalg.solve(a, b)` 解出内部节点值并 round 4 位打印（源程序 ex17_4.py）。
    """)


@app.cell
def _(np):
    def f(x, y):
        return np.log((1 + x) ** 2 + y**2)

    u = np.zeros((4, 4))
    m = 4
    n_2 = 4
    h = 1 / 3
    u[0, :] = f(0, np.arange(m) * h)
    u[-1, :] = f(1, np.arange(m) * h)
    u[:, 0] = f(np.arange(n_2) * h, 0)
    u[:, -1] = f(np.arange(n_2) * h, 1)
    b = -np.array(
        [u[1, 0] + u[0, 1], u[3, 1] + u[2, 0], u[1, 3] + u[0, 2], u[2, 3] + u[3, 2]]
    )
    a = np.array([[-4, 1, 1, 0], [1, -4, 0, 1], [1, 0, -4, 1], [0, 1, 1, -4]])
    x = np.linalg.solve(a, b)
    print("解 x:", np.round(x, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 15.5  五点格式解 Poisson 方程的稀疏组装与曲面

    $M=50$，把 $[0,1]^2$ 等分（hx=hy=1/(M-1)），`X, Y = np.meshgrid(x1, y1)` 生成网格数据。三个函数：`rhs_func` 取源项 $20\cos(3\pi x)\sin(2\pi y)$ 在内部节点的值并按列优先（`order="F"`）展成 $((M-2)^2,)$ 的右端项；`bc_dirichlet` 构造四条 Dirichlet 边界（左 $y^2$、右 1、顶 $x^3$、底 1），把四条边界写入内部网格矩阵的固定行列，再按列优先展平得 `g`，返回 `g` 与四段边界值；`generate_lhs_matrix` 用 `sparse.diags` 组装五点格式系数矩阵：主对角 $2(1+\alpha)$（$\alpha=h_x^2/h_y^2$）、上下对角 -1，块间耦合 $-I$ 由 `sparse.kron` 实现，直接返回稀疏矩阵。右端项 `rhs = frhs·hx² + g`，用 `spsolve(A, rhs)` 解出内部值，按 `order="F"` reshape 填回 U 并补齐四边边界，打印数值解。最后 `projection="3d"` 的 `plot_surface`（coolwarm 色图）配合 `tight_layout`、`view_init(20, -106)` 展示曲面（源程序 ex17_5.py）。
    """)


@app.cell
def _(np, plt, sparse, spsolve):
    def rhs_func(X, Y):
        interior = (
            20 * np.cos(3 * np.pi * X[1:-1, 1:-1]) * np.sin(2 * np.pi * Y[1:-1, 1:-1])
        )
        return interior.ravel(order="F")

    def bc_dirichlet(X, Y):
        M = X.shape[0]
        lBC = Y[:, 0] ** 2
        rBC = np.ones(M)
        tBC = X[0, :] ** 3
        bBC = np.ones(M)
        G = np.zeros((M - 2, M - 2))
        G[0, :] = tBC[1 : M - 1]
        G[-1, :] = bBC[1 : M - 1]
        G[:, 0] = lBC[1 : M - 1]
        G[:, -1] = rBC[1 : M - 1]
        return [G.ravel(order="F"), lBC, tBC, rBC, bBC]

    def generate_lhs_matrix(M, hx, hy):
        alpha = hx**2 / hy**2
        n = M - 2
        main_diag = 2 * (1 + alpha) * np.ones(n)
        off_diag = -np.ones(n - 1)
        T = sparse.diags([off_diag, main_diag, off_diag], [-1, 0, 1], format="csc")
        E = sparse.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1], format="csc")
        I = sparse.eye(n, format="csc")
        return sparse.kron(I, T, format="csc") - sparse.kron(E, I, format="csc")

    M_2 = 50
    x0, xf = (0.0, 1.0)
    y0, yf = (0.0, 1.0)
    hx = (xf - x0) / (M_2 - 1)
    hy = (yf - y0) / (M_2 - 1)
    x1 = np.linspace(x0, xf, M_2)
    y1 = np.linspace(y0, yf, M_2)
    X, Y = np.meshgrid(x1, y1)
    frhs = rhs_func(X, Y)
    fbc = bc_dirichlet(X, Y)
    rhs = frhs * hx**2 + fbc[0]
    A = generate_lhs_matrix(M_2, hx, hy)
    V = spsolve(A, rhs)
    U = np.zeros((M_2, M_2))
    U[1 : M_2 - 1, 1 : M_2 - 1] = V.reshape((M_2 - 2, M_2 - 2), order="F")
    U[:, 0] = fbc[1]
    U[0, :] = fbc[2]
    U[:, M_2 - 1] = fbc[3]
    U[M_2 - 1, :] = fbc[4]
    print("所求的数值解为：\n", U)
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, U, cmap=plt.cm.coolwarm)
    ax.set(xlabel="$x$", ylabel="$y$", zlabel="$u$")
    fig.tight_layout()
    ax.view_init(20, -106)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 15.6  一维反应-扩散方程的隐式差分格式

    空间 M=50、时间 N=60 个节点；dx、dt 为空间/时间步长，扩散系数 D=0.1、反应率 $\alpha=-3$，网格比 $r=dt\,D/dx^2$、$s=dt\,\alpha$。隐式格式的系数矩阵 A 为三对角（主对角 $1+2r-s$、上下对角 $-r$），由 `sparse.diags` 直接构造为稀疏矩阵。初值 $U[:,0]=4x-4x^2$，边界 $U[0,:]=U[-1,:]=0$。对每个时间层 k=1…N-1：取上一时刻层内值 `U[1:M-1, k-1]`，把首末分量分别加上边界贡献 $rU_{0,k}$、$rU_{M-1,k}$ 得常数项 b，`spsolve(A, b)` 解出当前层内部值并写回。最后 `X, T = np.meshgrid(tspan, xspan)`，`projection="3d"` 的 `plot_surface` 绘制解曲面（coolwarm、无描边线宽、x 刻度 0~0.2）并 tight_layout（源程序 ex17_6.py）。
    """)


@app.cell
def _(np, plt, sparse, spsolve):
    M_3 = 50
    N = 60
    x0_2 = 0
    xL = 1
    dx = (xL - x0_2) / (M_3 - 1)
    t0 = 0
    tF = 0.2
    dt = (tF - t0) / (N - 1)
    D = 0.1
    alpha = -3
    r = dt * D / dx**2
    s = dt * alpha
    xspan = np.linspace(x0_2, xL, M_3)
    tspan = np.linspace(t0, tF, N)
    main_diag = (1 + 2 * r - s) * np.ones(M_3 - 2)
    off_diag = -r * np.ones(M_3 - 3)
    n_3 = M_3 - 2
    A_2 = sparse.diags(
        [main_diag, off_diag, off_diag], [0, -1, 1], shape=(n_3, n_3), format="csc"
    )
    U_2 = np.zeros((M_3, N))
    U_2[:, 0] = 4 * xspan - 4 * xspan**2
    U_2[0, :] = 0.0
    U_2[-1, :] = 0.0
    for k in range(1, N):
        b_2 = U_2[1 : M_3 - 1, k - 1].copy()
        b_2[0] += r * U_2[0, k]
        b_2[-1] += r * U_2[-1, k]
        U_2[1 : M_3 - 1, k] = spsolve(A_2, b_2)
    X_2, T = np.meshgrid(tspan, xspan)
    fig_2 = plt.figure()
    ax_2 = fig_2.add_subplot(projection="3d")
    ax_2.plot_surface(X_2, T, U_2, linewidth=0, cmap=plt.cm.coolwarm)
    ax_2.set(xticks=[0, 0.05, 0.1, 0.15, 0.2], xlabel="$t$", ylabel="$x$", zlabel="$u$")
    fig_2.tight_layout()
    plt.show()


if __name__ == "__main__":
    app.run()

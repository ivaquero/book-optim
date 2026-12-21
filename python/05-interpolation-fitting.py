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

    本例集合覆盖插值与拟合两大类的数值实现：一维插值（Vandermonde 行列式与拉格朗日多项式、分段线性、三次样条、UnivariateSpline 积分）、二维插值（interp2d 网格插值、griddata 散点插值）、曲线拟合（最小二乘公式、伪逆、curve_fit、least_squares、leastsq）以及用 cvxpy 求解带约束的最小二乘。统一导入 cvxpy、matplotlib、numpy 与 scipy.interpolate、scipy.optimize 的相关函数。
    """)


@app.cell
def _():
    import cvxpy as cp
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from numpy.linalg import norm
    from scipy.interpolate import (
        BarycentricInterpolator,
        RegularGridInterpolator,
        UnivariateSpline,
        griddata,
        interp1d,
    )
    from scipy.optimize import curve_fit, least_squares, leastsq

    def interp2d(x, y, z, kind="linear"):
        """Compatibility shim for the removed scipy.interpolate.interp2d."""
        grid = RegularGridInterpolator(
            (y, x), z, method=kind, bounds_error=False, fill_value=None
        )

        def evaluate(xi, yi):
            gx, gy = np.meshgrid(xi, yi)
            return grid(np.stack([gy, gx], axis=-1))

        return evaluate

    return (
        BarycentricInterpolator,
        UnivariateSpline,
        cp,
        curve_fit,
        griddata,
        interp1d,
        interp2d,
        least_squares,
        leastsq,
        norm,
        np,
        pd,
        plt,
    )


@app.cell
def _(plt):
    from matplotlib import font_manager

    installed_fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk_fonts = ["SimHei", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"]
    plt.rc("font", size=16, family=[f for f in cjk_fonts if f in installed_fonts])
    plt.rc("axes", unicode_minus=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.1  Vandermonde 矩阵的多项式插值

    给定 6 个数据点 $x=1,\dots,6$ 与对应值 [16,18,21,17,15,12]：用 `np.vander(x0)` 构造 Vandermonde 矩阵，`np.linalg.inv(A) @ y0` 解出插值多项式从高次幂到低次幂的系数 p（即解 $Ap=y_0$），打印 4 位小数；`np.polyval(p, [1.5, 2.6])` 计算多项式在两点处的预测函数值。图中以 `'o'` 散点标出已知数据点，并在 `np.linspace(1, 6, 100)` 的加密节点上叠加插值曲线（源程序 ex7_1.py）。
    """)


@app.cell
def _(np, plt):
    x0 = np.arange(1, 7)
    y0 = np.array([16, 18, 21, 17, 15, 12])
    A = np.vander(x0)
    p = np.linalg.inv(A) @ y0
    print("从高次幂到低次幂的系数为：", np.round(p, 4))
    yh = np.polyval(p, [1.5, 2.6])
    print("预测值为：", np.round(yh, 4))
    _fig, ax = plt.subplots()
    ax.plot(x0, y0, "o")
    xt = np.linspace(1, 6, 100)
    ax.plot(xt, np.polyval(p, xt))
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.2  拉格朗日插值多项式的系数

    对同样 6 个数据点，`scipy.interpolate.BarycentricInterpolator(x0, y0)` 以重心形式构造过全点的插值多项式（数值稳定，不直接保存幂基系数）。利用 $p(x)=\sum_k p^{(k)}(0)x^k/k!$，由 `derivatives(0, der=len(x0))` 取 $x=0$ 处各阶导数换算出从高次幂到低次幂的系数，打印系数并用 `np.polyval` 计算 $x=1.5,\;2.6$ 处的预测函数值，结果与 5.1 的 Vandermonde 求逆法一致（源程序 ex7_2.py）。
    """)


@app.cell
def _(BarycentricInterpolator, np):
    from math import factorial

    x0_2 = np.arange(1, 7)
    y0_2 = np.array([16, 18, 21, 17, 15, 12])
    p_2 = BarycentricInterpolator(x0_2, y0_2)
    derivatives_2 = p_2.derivatives(0, der=len(x0_2))
    coefficients_2 = np.array(
        [derivatives_2[k] / factorial(k) for k in range(len(x0_2) - 1, -1, -1)]
    )
    print("从高次幂到低次幂的系数为：", np.round(coefficients_2, 4))
    yh_2 = np.polyval(coefficients_2, [1.5, 2.6])
    print("预测值为：", np.round(yh_2, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.3  等距拉格朗日插值与 Runge 现象

    对 Runge 函数 $f(x)=\frac{1}{1+x^2}$，在 $[-5,5]$ 的等距节点 `np.linspace(-5, 5, n+1)` 上分别作 $n=6,8,10$ 的拉格朗日插值：`fun(n)` 返回 $n$ 次 `BarycentricInterpolator` 插值多项式对象。循环中每个 $n$ 新建一个画布绘制对应插值曲线（线型取 `s=["--*b", "-.", "-p"]`），循环结束后在最后一个子图的坐标轴上叠加真实曲线 $1/(1+x^2)$，图例依次为 $n=6$、$n=8$、$n=10$ 与真实函数，演示等距高次插值在区间端部附近显著偏离真函数的 Runge 现象（源程序 ex7_3.py）。
    """)


@app.cell
def _(BarycentricInterpolator, np, plt):
    def yx(x):
        return 1 / (1 + x**2)

    def fun(n):
        x = np.linspace(-5, 5, n + 1)
        return BarycentricInterpolator(x, yx(x))

    x0_3 = np.linspace(-5, 5, 100)
    N = [6, 8, 10]
    s_2 = ["--*b", "-.", "-p"]
    for k in range(len(N)):
        p_3 = fun(N[k])
        _fig, ax_2 = plt.subplots()
        ax_2.plot(x0_3, p_3(x0_3), s_2[k])
    ax_2.plot(x0_3, yx(x0_3))
    ax_2.legend(["$n=6$", "$n=8$", "$n=10$", "$1/(1+x^2)$"])
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.4  一维三种插值方法的比较

    读取 `data/interpolation_sample_points.csv`（第 1 行横坐标 x0、第 2 行纵坐标 y0），在 `np.linspace(0, 15, 151)` 上做三种插值：`interp1d(x0, y0)` 分段线性插值、`BarycentricInterpolator(x0, y0)` 多项式插值、`interp1d(..., "cubic")` 三次样条插值。对三次样条结果以差分商 `dy/dx` 的首个分量作为 $x=0$ 处斜率的数值解 dyx0；在尾段 `y3[130:]` 中找最小值 ymin 及其对应横坐标列表 xmin，三者均打印。最后 `plt.subplots(1, 3)` 并排三个子图分别绘制三种插值曲线，标题依次为“分段线性插值”“Lagrange 插值”“三次样条插值”（源程序 ex7_4.py）。
    """)


@app.cell
def _(BarycentricInterpolator, interp1d, np, pd, plt):
    a_2 = pd.read_csv(
        "data/interpolation_sample_points.csv", header=None, dtype=float
    ).to_numpy()
    x0_4 = a_2[0]
    y0_3 = a_2[1]
    x_2 = np.linspace(0, 15, 151)
    yx1 = interp1d(x0_4, y0_3)
    y1 = yx1(x_2)
    p2 = BarycentricInterpolator(x0_4, y0_3)
    y2 = p2(x_2)
    yx3 = interp1d(x0_4, y0_3, "cubic")
    y3 = yx3(x_2)
    dx = np.diff(x_2)
    dy = np.diff(y3)
    dyx = dy / dx
    dyx0 = dyx[0]
    xt_2 = x_2[130:]
    yt = y3[130:]
    ymin = min(yt)
    xmin = [xt_2[ind] for ind, v in enumerate(yt) if v == ymin]
    print("x=0 处斜率的数值解为：", dyx0)
    print("xmin=", xmin)
    print("ymin=", ymin)
    _fig, (ax_3, ax2, ax3) = plt.subplots(1, 3)
    ax_3.plot(x_2, y1)
    ax_3.set(title="分段线性插值")
    ax2.plot(x_2, y2)
    ax2.set(title="Lagrange 插值")
    ax3.plot(x_2, y3)
    ax3.set(title="三次样条插值")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.5  三次样条的定积分（两种方法）

    给定 4 对数据 (t0, v0)。第 1 种方法：`UnivariateSpline(t0, v0)` 拟合三次样条函数，打印其系数 `get_coeffs()`，并调用自带的 `integral(0.15, 0.18)` 求样条函数在区间上的定积分；第 2 种方法：`interp1d(t0, v0, "cubic")` 得到样条求值函数，在 $[0.15,0.18]$ 的 200 个等距节点上取值后用 `np.trapezoid` 作梯形数值积分。打印两种方法的积分值（源程序 ex7_5.py）。
    """)


@app.cell
def _(UnivariateSpline, interp1d, np):
    t0 = np.linspace(0.15, 0.18, 4)
    v0 = np.array([3.5, 1.5, 2.5, 2.8])
    sp1 = UnivariateSpline(t0, v0)
    print(sp1.get_coeffs())
    print("第 1 种方法的积分值：", sp1.integral(0.15, 0.18))
    sp2 = interp1d(t0, v0, "cubic")
    tn = np.linspace(0.15, 0.18, 200)
    vn = sp2(tn)
    I2 = np.trapezoid(vn, tn)
    print("第 2 种方法的积分值：", I2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.6  地块边界曲线的周长与面积（方法一：UnivariateSpline）

    读取 `data/interpolation_region_bounds.csv`，每 3 个数一组：`a[::3]`、`a[1::3]`、`a[2::3]` 分别取出横坐标 x0、下边界纵坐标 y1、上边界纵坐标 y2（展平后以 `*-`、`.-` 描点绘图）。对两个边界分别用 `UnivariateSpline` 作三次样条 f1/f2，`derivative(1)` 求导函数，在 1000 个密集节点 x 上对弧长元素 $\sqrt{1+y'^2}$（两边界相加）与高度差 $f_2-f_1$ 分别作 `np.trapezoid` 积分得周长与面积；按水平方向 18 对应实际 40 换算（周长乘 $40/18$、面积乘 $1600/18^2$），打印周长 L、面积 S（round 4 位）及 S 相对 41288 的相对误差 delta（源程序 ex7_6_1.py）。
    """)


@app.cell
def _(UnivariateSpline, np, pd, plt):
    a_3 = pd.read_csv(
        "data/interpolation_region_bounds.csv", header=None, dtype=float
    ).to_numpy()
    x0_5 = a_3[::3].flatten()
    y1_2 = a_3[1::3].flatten()
    y2_2 = a_3[2::3].flatten()
    _fig, ax_4 = plt.subplots()
    ax_4.plot(x0_5, y1_2, "*-")
    ax_4.plot(x0_5, y2_2, ".-")
    f1 = UnivariateSpline(x0_5, y1_2)
    f2 = UnivariateSpline(x0_5, y2_2)
    d1 = f1.derivative(1)
    d2 = f2.derivative(1)
    x_3 = np.linspace(x0_5[0], x0_5[-1], 1000)
    d10 = d1(x_3)
    d20 = d2(x_3)
    L = np.trapezoid(np.sqrt(1 + d10**2) + np.sqrt(1 + d20**2), x_3)
    L = L / 18 * 40
    print("周长 L=", round(L, 4))
    S = np.trapezoid(f2(x_3) - f1(x_3), x_3)
    S = S / 18**2 * 1600
    print("面积 S=", round(S, 4))
    delta = (S - 41288) / 41288
    print("相对误差 delta=", round(delta, 4))
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    方法二（源程序 ex7_6_2.py）：同样的数据（x0、下边界 y1、上边界 y2 按每 3 个数一组取出并展平），不构造样条——直接用 `np.gradient(y1, x0)`、`np.gradient(y2, x0)` 以中心差商近似两边界导数，代入弧长元素 $\sqrt{1+y'^2}$ 后对 x0 作 `np.trapezoid` 积分得周长，面积直接对 $y_2-y_1$ 积分；$40/18$、$1600/18^2$ 的换算系数与打印输出同方法一。
    """)


@app.cell
def _(np, pd):
    a_4 = pd.read_csv(
        "data/interpolation_region_bounds.csv", header=None, dtype=float
    ).to_numpy()
    x0_6 = a_4[::3].flatten()
    y1_3 = a_4[1::3].flatten()
    y2_3 = a_4[2::3].flatten()
    L_2 = np.trapezoid(
        np.sqrt(1 + np.gradient(y1_3, x0_6) ** 2)
        + np.sqrt(1 + np.gradient(y2_3, x0_6) ** 2),
        x0_6,
    )
    L_2 = L_2 / 18 * 40
    print("周长 L=", round(L_2, 4))
    S_2 = np.trapezoid(y2_3 - y1_3, x0_6)
    S_2 = S_2 / 18**2 * 1600
    print("面积 S=", round(S_2, 4))
    delta_2 = (S_2 - 41288) / 41288
    print("相对误差 delta=", round(delta_2, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.7  高程网格的双线性插值与曲面面积

    `pd.read_csv("data/terrain_elevation_grid.csv", header=None, dtype=float).to_numpy()` 读入高程矩阵 z（列对应 $x=0,100,\dots,1400$，行对应 $y=1200,1100,\dots,0$），`interp2d(x, y, z)` 作双线性插值，在加密网格 xn=linspace(0,1400,141)、yn=linspace(0,1200,121) 上计算插值点的函数值 zn。对每个网格小方格用对角线 p1–p3 分成两个三角形：`norm`（numpy.linalg）计算三边长，Heron 公式 $\sqrt{L(L-a)(L-b)(L-c)}$ 求两个三角形面积并累加为曲面总面积 s（打印）。左子图 `contour` 等高线并加标签，右子图 `projection="3d"` 用 `plot_surface` 绘制地形曲面（viridis 色图）（源程序 ex7_7.py）。
    """)


@app.cell
def _(interp2d, norm, np, pd, plt):
    z_2 = pd.read_csv(
        "data/terrain_elevation_grid.csv", header=None, dtype=float
    ).to_numpy()
    x_4 = np.arange(0, 1500, 100)
    y_2 = np.arange(1200, -100, -100)
    f_2 = interp2d(x_4, y_2, z_2)
    xn = np.linspace(0, 1400, 141)
    yn = np.linspace(0, 1200, 121)
    zn = f_2(xn, yn)
    m_2 = len(xn)
    n_2 = len(yn)
    s_3 = 0
    for i in np.arange(m_2 - 1):
        for j in np.arange(n_2 - 1):
            p1 = np.array([xn[i], yn[j], zn[j, i]])
            p2_2 = np.array([xn[i + 1], yn[j], zn[j, i + 1]])
            p3 = np.array([xn[i + 1], yn[j + 1], zn[j + 1, i + 1]])
            p4 = np.array([xn[i], yn[j + 1], zn[j + 1, i]])
            p12 = norm(p1 - p2_2)
            p23 = norm(p3 - p2_2)
            p13 = norm(p3 - p1)
            p14 = norm(p4 - p1)
            p34 = norm(p4 - p3)
            L1 = (p12 + p23 + p13) / 2
            s1 = np.sqrt(L1 * (L1 - p12) * (L1 - p23) * (L1 - p13))
            L2 = (p13 + p14 + p34) / 2
            s2 = np.sqrt(L2 * (L2 - p13) * (L2 - p14) * (L2 - p34))
            s_3 = s_3 + s1 + s2
    print("区域的面积为：", s_3)
    fig = plt.figure()
    ax2_2 = fig.add_subplot(1, 2, 1)
    contr = ax2_2.contour(xn, yn, zn)
    ax2_2.clabel(contr)
    ax2_2.set(xlabel="$x$")
    ax2_2.set_ylabel("$y$", rotation=0)
    ax_5 = fig.add_subplot(1, 2, 2, projection="3d")
    X, Y = np.meshgrid(xn, yn)
    ax_5.plot_surface(X, Y, zn, cmap="viridis")
    ax_5.set(xlabel="$x$", ylabel="$y$", zlabel="$z$")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.8  双三次样条插值求最大高程

    读入 `data/elevation_grid_sample.csv` 的 5×4 高程矩阵 z0，对应节点 x0=linspace(100, 500, 5)、y0=linspace(100, 400, 4)，`interp2d(x0, y0, z0, "cubic")` 作双三次样条插值，在加密网格 xn（41 点）、yn（31 点）上求插值函数值 zn。`zn.max()` 得矩阵元素最大值 zm，`np.where(zn == zm)` 定位行列下标，打印对应的 $x=x_n[i_x]$、$y=y_n[i_y]$ 与最大高程（round 4 位）（源程序 ex7_8.py）。
    """)


@app.cell
def _(interp2d, np, pd):
    z0 = pd.read_csv(
        "data/elevation_grid_sample.csv", header=None, dtype=float
    ).to_numpy()
    x0_7 = np.linspace(100, 500, 5)
    y0_4 = np.linspace(100, 400, 4)
    f_3 = interp2d(x0_7, y0_4, z0, "cubic")
    xn_2 = np.linspace(100, 500, 41)
    yn_2 = np.linspace(100, 400, 31)
    zn_2 = f_3(xn_2, yn_2)
    zm = zn_2.max()
    iy, ix = np.where(zn_2 == zm)
    print("x=", xn_2[ix])
    print("y=", yn_2[iy])
    print("最大高程为：", round(zm, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.9  散点数据的 griddata 插值与曲面绘制

    读入 `data/scattered_surface_points.csv`：第 1 行 x、第 2 行 y、第 3 行取负后的 z。`xy=vstack([x, y]).T` 为散点坐标，在 x、y 各自 min–max 范围的 100×100 `meshgrid` 节点上，`griddata` 分别作 `method="cubic"` 三次样条插值得 zn1、`method="nearest"` 最近邻插值得 zn2，并把 zn1 中的 NaN 用 zn2 对应值替换掉。左子图 `projection="3d"` 绘制 `plot_surface` 曲面（viridis），右子图 `contour` 等高线加标签，图保存为 `data/scattered_surface_interpolation.png`（源程序 ex7_9.py）。
    """)


@app.cell
def _(griddata, np, pd, plt):
    a_5 = pd.read_csv(
        "data/scattered_surface_points.csv", header=None, dtype=float
    ).to_numpy()
    x_5 = a_5[0]
    y_3 = a_5[1]
    z_3 = -a_5[2]
    xy = np.vstack([x_5, y_3]).T
    xn_3 = np.linspace(x_5.min(), x_5.max(), 100)
    yn_3 = np.linspace(y_3.min(), y_3.max(), 100)
    xng, yng = np.meshgrid(xn_3, yn_3)
    zn1 = griddata(xy, z_3, (xng, yng), method="cubic")
    zn2 = griddata(xy, z_3, (xng, yng), method="nearest")
    zn1[np.isnan(zn1)] = zn2[np.isnan(zn1)]
    fig_2 = plt.figure()
    ax_6 = fig_2.add_subplot(1, 2, 1, projection="3d")
    ax_6.plot_surface(xng, yng, zn1, cmap="viridis")
    ax_6.set(xlabel="$x$", ylabel="$y$", zlabel="$z$")
    ax2_3 = fig_2.add_subplot(1, 2, 2)
    c_2 = ax2_3.contour(xn_3, yn_3, zn1)
    ax2_3.clabel(c_2)
    fig_2.savefig("data/scattered_surface_interpolation.png", dpi=500)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.10  线性最小二乘拟合的两种解法

    $t=0,\dots,7$（`np.arange(8)`）与降温数据 y。第 1 种：回归公式 $a_1=\sum(t-\bar t)(y-\bar y)/\sum(t-\bar t)^2$、$b_1=\bar y-a_1\bar t$，其中求和用 ndarray 的 `.sum()`；第 2 种：设计矩阵 `A = vstack([t, ones]).T`，`np.linalg.pinv(A) @ y` 伪逆解法向量。分别打印两种方法的拟合系数（源程序 ex7_10.py）。
    """)


@app.cell
def _(np):
    t_2 = np.arange(8)
    y_4 = np.array([27.0, 26.8, 26.5, 26.3, 26.1, 25.7, 25.3, 24.8])
    tb = t_2.mean()
    yb = y_4.mean()
    a1 = ((t_2 - tb) * (y_4 - yb)).sum() / ((t_2 - tb) ** 2).sum()
    b1 = yb - a1 * tb
    print("拟合的多项式系数：", [a1, b1])
    A_2 = np.vstack([t_2, np.ones(len(t_2))]).T
    p_4 = np.linalg.pinv(A_2) @ y_4
    print("拟合的多项式系数：", p_4)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.11  五点拟合二次隐式曲线

    读 `data/conic_curve_points.csv`（5 个点的 x、y 两行），代入二次方程 $c_0x^2+c_1xy+c_2y^2+c_3x+c_4y+1=0$：按列堆叠 [x², xy, y², x, y] 得 5×5 系数矩阵 A，常数项 b 为 -1 向量，`np.linalg.inv(A) @ b` 解出拟合参数 c（round 4 位打印）。在 x∈[3,8]、y∈[-1,5] 的 `meshgrid` 网格上计算 $f(x,y)=c_0x^2+c_1xy+c_2y^2+c_3x+c_4y$，绘制高度为 -1 的等高线 `contour(..., [-1])`，即过这五点的二次曲线（源程序 ex7_11.py）。
    """)


@app.cell
def _(np, pd, plt):
    a_6 = pd.read_csv(
        "data/conic_curve_points.csv", header=None, dtype=float
    ).to_numpy()
    x_6 = a_6[0]
    y_5 = a_6[1]
    A_3 = np.vstack([x_6**2, x_6 * y_5, y_5**2, x_6, y_5]).T
    b = -np.ones(5)
    c_3 = np.linalg.inv(A_3) @ b
    print("拟合的系数为：\n", np.round(c_3, 4))

    def f_4(x, y):
        return c_3[0] * x**2 + c_3[1] * x * y + c_3[2] * y**2 + c_3[3] * x + c_3[4] * y

    x_6 = np.linspace(3, 8, 100)
    y_5 = np.linspace(-1, 5, 100)
    x_6, y_5 = np.meshgrid(x_6, y_5)
    z_4 = f_4(x_6, y_5)
    _fig, ax_7 = plt.subplots()
    ax_7.contour(x_6, y_5, z_4, [-1])
    ax_7.set(xlabel="$x$")
    ax_7.set_ylabel("$y$", rotation=0)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.12  cvxpy 约束最小二乘拟合（指数加对数模型）

    读 `data/exp_log_curve_points.csv`（第 1 行 x、第 2 行 y），拟合 $y=ae^{x}+b\ln x$：决策变量 `t = cp.Variable(2, pos=True)`（t[0]=a、t[1]=b，带正性约束），设计矩阵 `c = vstack([exp(x0), log(x0)]).T`，目标 `cp.Minimize(cp.sum_squares(c @ t - y0))`，约束 `sum(t) <= 1`（此处 sum 作用于 cvxpy 表达式，保持原写法），用 CVXOPT 求解并打印最优解 t.value（源程序 ex7_12.py）。
    """)


@app.cell
def _(cp, np, pd):
    a_7 = pd.read_csv(
        "data/exp_log_curve_points.csv", header=None, dtype=float
    ).to_numpy()
    x0_8 = a_7[0]
    y0_5 = a_7[1]
    t_3 = cp.Variable(2, pos=True)
    c_4 = np.vstack([np.exp(x0_8), np.log(x0_8)]).T
    obj = cp.Minimize(cp.sum_squares(c_4 @ t_3 - y0_5))
    con = [sum(t_3) <= 1]
    prob = cp.Problem(obj, con)
    prob.solve(solver="CVXOPT")
    print("最优解为：\n", t_3.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.13  指数模型线性化（取对数后 polyfit）

    读 `data/exponential_growth_points.csv` 第 1 行 t、第 2 行 y。对模型 $y=ke^{mt}$ 两边取对数化为线性关系，`np.polyfit(t, np.log(y), 1)` 拟合一次多项式：斜率 p[0] 即 m、$k=e^{p[1]}$，分别打印多项式系数与 round 4 位后的 m、k（源程序 ex7_13.py）。
    """)


@app.cell
def _(np, pd):
    a_8 = pd.read_csv(
        "data/exponential_growth_points.csv", header=None, dtype=float
    ).to_numpy()
    t_4 = a_8[0]
    y_6 = np.log(a_8[1])
    p_5 = np.polyfit(t_4, y_6, 1)
    print("多项式的系数为：", p_5)
    print("m=", round(p_5[0], 4))
    print("k=", round(np.exp(p_5[1]), 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.14  curve_fit 直接非线性拟合指数模型

    同一组数据（`data/exponential_growth_points.csv` 的 t0、y0），写模型函数 $y(t;k,m)=ke^{mt}$，`curve_fit(y, t0, y0)` 直接做非线性最小二乘（与 5.13 的线性化途径互为对照），打印 round 4 位的拟合参数 p，并用拟合结果预测 t=5、8 处的函数值（源程序 ex7_14.py）。
    """)


@app.cell
def _(curve_fit, np, pd):
    a_9 = pd.read_csv(
        "data/exponential_growth_points.csv", header=None, dtype=float
    ).to_numpy()
    t0_2 = a_9[0]
    y0_6 = a_9[1]

    def y_7(t, k, m):
        return k * np.exp(m * t)

    p_6, _pcov = curve_fit(y_7, t0_2, y0_6)
    print("拟合的参数为：", np.round(p_6, 4))
    yh_3 = y_7(np.array([5, 8]), *p_6)
    print("预测值为：", np.round(yh_3, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.15  curve_fit 拟合双变量模型

    给定自变量两行组成的 xy0（2×8）与观测向量 z0（长 8），模型 $z=a e^{t_0}+c t_1^{2}$（函数 z(t, a, b, c) 中 t[0]、t[1] 分别是两个自变量分量），`curve_fit(z, xy0, z0)` 后打印 a、b、c 的拟合值（源程序 ex7_15.py）。
    """)


@app.cell
def _(curve_fit, np):
    xy0 = np.array([[6, 2, 6, 7, 4, 2, 5, 9], [4, 9, 5, 3, 8, 5, 8, 2]])
    z0_2 = np.array([5, 2, 1, 9, 7, 4, 3, 3])

    def z_5(t, a, b, c):
        return a * np.exp(b * t[0]) + c * t[1] ** 2

    p_7, _pcov = curve_fit(z_5, xy0, z0_2)
    print("a，b，c 的拟合值为：", p_7)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.16  二维高斯曲面拟合（curve_fit / least_squares / leastsq 三种方法）

    `np.random.seed(1)` 保证随机数可一致比较。在 x∈[-6,6]（m=200）、y∈[-8,8]（n=300）的 `meshgrid` 上取无噪声函数值 $z=e^{-((x-m_1)^2+(y-m_2)^2)/(2s^2)}$（真参数 m1=1、m2=4、s=6），展平为散点 xy 并加 0.2 倍标准正态噪声得 zr。方法一：`curve_fit(zxy, xy, zr)` 直接拟合三个参数并打印，`zxy(xy, *p1)` 求拟合函数值、reshape 回网格后用 `projection="3d"` 的 `plot_surface` 绘制（gist_rainbow 色图），图保存为 `data/gaussian_surface_fit.png`。方法二、三：以 `p0 = np.random.randn(3)` 为初值，对误差向量 `err = 模型 - z` 分别用 `least_squares`、`leastsq` 迭代并打印结果 p2、p3（源程序 ex7_16.py）。
    """)


@app.cell
def _(curve_fit, least_squares, leastsq, np, plt):
    np.random.seed(1)
    m_3 = 200
    n_3 = 300
    x_7 = np.linspace(-6, 6, m_3)
    y_8 = np.linspace(-8, 8, n_3)
    x2, y2_4 = np.meshgrid(x_7, y_8)
    x3 = x2.flatten()
    y3_2 = y2_4.flatten()
    xy_2 = np.vstack([x3, y3_2])

    def zxy(t, m1, m2, s):
        return np.exp(-((t[0] - m1) ** 2 + (t[1] - m2) ** 2) / (2 * s**2))

    z_6 = zxy(xy_2, 1, 4, 6)
    zr = z_6 + 0.2 * np.random.normal(size=z_6.shape)
    p1_2 = curve_fit(zxy, xy_2, zr)[0]
    print("三个参数的拟合值分别为：", p1_2)
    zn_3 = zxy(xy_2, *p1_2)
    zn2_2 = np.reshape(zn_3, x2.shape)
    fig_3 = plt.figure()
    ax_8 = fig_3.add_subplot(projection="3d")
    ax_8.plot_surface(x2, y2_4, zn2_2, cmap="gist_rainbow")
    p0 = np.random.randn(3)

    def fun_2(t, x, y):
        return np.exp(-((x - t[0]) ** 2 + (y - t[1]) ** 2) / (2 * t[2] ** 2))

    def err(t, x, y, z):
        return fun_2(t, x, y) - z

    p2_3 = least_squares(err, p0, args=(x3, y3_2, zr))
    print("p2:", p2_3)
    p3_2 = leastsq(err, p0, args=(x3, y3_2, zr))
    print("p3:", p3_2)
    fig_3.savefig("data/gaussian_surface_fit.png", dpi=500)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.17  含未知分段点的分段线性拟合

    13 对 (x0, y0) 数据，模型在分界点 k 两侧分别为 $a+bx$（$x<k$）与 $c+dx$（$x\geq k$），用布尔因子 `(x < k)`、`(x >= k)` 拼接成单一函数。`curve_fit(..., bounds=(LB, UB))`：前 4 个参数上下界为 $\mp\infty$，k 限定在 $[\min(x_0), \max(x_0)]$（取 ndarray 的 `.min()/.max()`），打印拟合参数；在 `np.linspace(x0.min(), x0.max(), 100)` 上画已知数据的 `'*'` 散点与拟合函数曲线，图例 data/fitted（源程序 ex7_17.py）。
    """)


@app.cell
def _(curve_fit, np, plt):
    x0_9 = np.array(
        [0.81, 0.91, 0.13, 0.91, 0.63, 0.098, 0.28, 0.55, 0.96, 0.96, 0.16, 0.97, 0.96]
    )
    y0_7 = np.array(
        [
            0.17,
            0.12,
            0.16,
            0.0035,
            0.37,
            0.082,
            0.34,
            0.56,
            0.15,
            -0.046,
            0.17,
            -0.091,
            -0.071,
        ]
    )

    def y_9(x, a, b, c, d, k):
        return (a + b * x) * (x < k) + (c + d * x) * (x >= k)

    LB = [-np.inf] * 4
    LB.append(x0_9.min())
    UB = [np.inf] * 4
    UB.append(x0_9.max())
    p_8 = curve_fit(y_9, x0_9, y0_7, bounds=(LB, UB))[0]
    print("拟合参数为:", p_8)
    x_8 = np.linspace(x0_9.min(), x0_9.max(), 100)
    _fig, ax_9 = plt.subplots()
    ax_9.plot(x0_9, y0_7, "*", label="data")
    ax_9.plot(x_8, y_9(x_8, *p_8), label="fitted")
    ax_9.legend()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.19  三次样条求总排沙量与两阶段多项式拟合

    读 `data/water_flow_sediment.csv`（相邻两行分别为水流量与含沙量），`a[::2, :]`、`a[1::2, :]` 取出并按顺序展平成 liu 与 sha，乘积 y=sha·liu 为排沙量；时刻 $t=(12i-4)\cdot 3600$ 秒（i=1…24）。`interp1d(t, y, "cubic")` 作三次样条插值，在 $[t_1, t_2]$ 取 10000 个节点后用 `np.trapezoid` 数值积分得总含沙量 TL（打印）。左右子图分别画第一阶段前 11 个点与第二阶段其余点的 `'*'` 散点，x 轴标题“第一阶段”“第二阶段”。随后对两阶段分别 `np.polyfit` 拟合 1、2 次多项式，预测值 `np.polyval` 与观测的误差平方和（内置 sum 累加）除以自由度 $n-i$ 开方得剩余标准差 rmse，打印各次系数与 rmse 数组（源程序 ex7_19.py）。
    """)


@app.cell
def _(interp1d, np, pd, plt):
    a_10 = pd.read_csv(
        "data/water_flow_sediment.csv", header=None, dtype=float
    ).to_numpy()
    liu = a_10[::2, :].flatten()
    sha = a_10[1::2, :].flatten()
    y_10 = sha * liu
    i_2 = np.arange(1, 25)
    t_5 = (12 * i_2 - 4) * 3600
    t1 = t_5[0]
    t2 = t_5[-1]
    f_5 = interp1d(t_5, y_10, "cubic")
    tt = np.linspace(t1, t2, 10000)
    TL = np.trapezoid(f_5(tt), tt)
    print("总含沙量为：", TL)
    _fig, (ax_10, ax2_4) = plt.subplots(1, 2)
    ax_10.plot(liu[:11], y_10[:11], "*")
    ax_10.set(xlabel="第一阶段")
    ax2_4.plot(liu[11:], y_10[11:], "*")
    ax2_4.set(xlabel="第二阶段")
    rmse1 = np.zeros(2)
    rmse2 = np.zeros(2)
    for i_2 in range(1, 3):
        nh1 = np.polyfit(liu[:11], y_10[:11], i_2)
        print("第一阶段，", i_2, "次多项式系数:", nh1)
        yh1 = np.polyval(nh1, liu[:11])
        cha1 = sum((y_10[:11] - yh1) ** 2)
        rmse1[i_2 - 1] = np.sqrt(cha1 / (10 - i_2))
    print("剩余标准差分别为：", rmse1)
    for i_2 in range(1, 3):
        nh2 = np.polyfit(liu[11:], y_10[11:], i_2)
        print("第二阶段，", i_2, "次多项式系数:", nh2)
        yh2 = np.polyval(nh2, liu[11:])
        cha2 = sum((y_10[11:] - yh2) ** 2)
        rmse2[i_2 - 1] = np.sqrt(cha2 / (12 - i_2))
    print("剩余标准差分别为：", rmse2)
    plt.show()


if __name__ == "__main__":
    app.run()

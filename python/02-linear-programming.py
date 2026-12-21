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

    本 notebook 聚焦线性规划建模与求解：`cvxpy` 建立并求解（整数）线性规划问题，`numpy` 及 `from numpy import array` 提供向量/矩阵运算，`pandas` 读写数据与结果，`matplotlib.pyplot` 绘制收益-风险等曲线。
    """)


@app.cell
def _():
    import cvxpy as cp
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from numpy import array

    return array, cp, np, pd, plt


@app.cell
def _(plt):
    from matplotlib import font_manager

    installed_fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk_fonts = ["SimHei", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"]
    plt.rc("font", size=15, family=[f for f in cjk_fonts if f in installed_fonts])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.2 三变量线性规划（利润最大化）

    目标系数 `c=[70,50,60]`、约束矩阵 `a`、右端项 `b=[150,160,200]`（源程序 ex4_2.py）。用 `cvxpy` 定义 3 个非负决策变量（`pos=True`），目标 `cp.Maximize(c @ x)`，约束 `a @ x <= b`，指定 `solver="GLPK_MI"` 求解并打印最优解与最优值。
    """)


@app.cell
def _(array, cp):
    c = array([70, 50, 60])
    a = array([[2, 4, 3], [3, 1, 5], [7, 3, 5]])
    b = array([150, 160, 200])
    x = cp.Variable(3, pos=True)
    obj_2 = cp.Maximize(c @ x)
    cons = [a @ x <= b]
    prob_2 = cp.Problem(obj_2, cons)
    prob_2.solve(solver="GLPK_MI")
    print("最优解为：", x.value)
    print("最优值为：", prob_2.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.3 多期投资线性规划

    `x` 为 $5\times 4$ 非负决策矩阵，表示各期资金在不同项目间的分配（源程序 ex4_3.py）；目标最大化末期复合收益 $1.15x_{3,0}+1.40x_{1,2}+1.25x_{2,1}+1.06x_{4,3}$，各期资金守恒（含 1.06、1.15 等增长率）构成等式约束，另有两个项目的额度上限约束。用 `GLPK_MI` 求解并打印最优值与最优解。
    """)


@app.cell
def _(cp):
    x_2 = cp.Variable((5, 4), pos=True)
    obj_3 = cp.Maximize(
        1.15 * x_2[3, 0] + 1.4 * x_2[1, 2] + 1.25 * x_2[2, 1] + 1.06 * x_2[4, 3]
    )
    cons_2 = [
        x_2[0, 0] + x_2[0, 3] == 100000,
        x_2[1, 0] + x_2[1, 2] + x_2[1, 3] == 1.06 * x_2[0, 3],
        x_2[2, 0] + x_2[2, 1] + x_2[2, 3] == 1.15 * x_2[0, 0] + 1.06 * x_2[1, 3],
        x_2[3, 0] + x_2[3, 3] == 1.15 * x_2[1, 0] + 1.06 * x_2[2, 3],
        x_2[4, 3] == 1.15 * x_2[2, 0] + 1.06 * x_2[3, 3],
        x_2[2, 1] <= 40000,
        x_2[1, 2] <= 30000,
    ]
    prob_3 = cp.Problem(obj_3, cons_2)
    prob_3.solve(solver="GLPK_MI")
    print("最优值为：", prob_3.value)
    print("最优解为：", x_2.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.4 排班/采购整数规划（4×4 决策矩阵）

    `x` 为 $4\times 4$ 非负决策矩阵（源程序 ex4_4.py）。目标最小化各列成本加权和 $2800\sum x_{:,0}+4500\sum x_{:,1}+6000\sum x_{:,2}+7300\,x_{0,3}$；约束给出若干累计需求下限。为忠实保留原建模，切片求和 `sum(...)` 与全部约束表达式均按原样保留。用 `GLPK_MI` 求解并打印最优值与解矩阵。
    """)


@app.cell
def _(cp):
    x_3 = cp.Variable((4, 4), pos=True)
    obj_4 = cp.Minimize(
        2800 * sum(x_3[:, 0])
        + 4500 * sum(x_3[:3, 1])
        + 6000 * sum(x_3[:2, 2])
        + 7300 * x_3[0, 3]
    )
    cons_3 = [
        sum(x_3[0, :]) >= 15,
        sum(x_3[0, 1:]) + sum(x_3[2, :3]) >= 10,
        sum(x_3[0, 2:4]) + sum(x_3[1, 1:3]) + sum(x_3[2, :2]) >= 20,
        x_3[0, 3] + x_3[1, 2] + x_3[2, 1] + [3, 0] >= 12,
    ]
    prob_4 = cp.Problem(obj_4, cons_3)
    prob_4.solve(solver="GLPK_MI")
    print("最优值为：", prob_4.value)
    print("最优解为：\n", x_3.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.5 运输问题的整数规划（从文本读入）

    从 `data/transport_cost_supply_demand.csv` 分三段读入：单位成本矩阵 `c`（前 6 行、前 8 列）、供应上限向量 `e`（前 6 行末列）、需求向量 `d`（第 6 行之后）（源程序 ex4_5_1.py）。`x` 为 $6\times 8$ 非负整数变量，目标最小化 `cp.sum(cp.multiply(c, x))`；约束为各列销量等于需求 `d`、各行发货不超过上限 `e`。用 `GLPK_MI` 求解，打印最优值与解矩阵，并把解写入 `data/transport_solution_from_text.csv`。
    """)


@app.cell
def _(cp, np, pd):
    c_2 = pd.read_csv(
        "data/transport_cost_supply_demand.csv",
        header=None,
        usecols=range(8),
        nrows=6,
        dtype=float,
    ).to_numpy()
    e = (
        pd.read_csv(
            "data/transport_cost_supply_demand.csv",
            header=None,
            usecols=[8],
            nrows=6,
            dtype=float,
        )
        .to_numpy()
        .ravel()
    )
    d = (
        pd.read_csv(
            "data/transport_cost_supply_demand.csv",
            header=None,
            skiprows=6,
            dtype=float,
        )
        .to_numpy()
        .ravel()
    )
    x_4 = cp.Variable((6, 8), pos=True)
    obj_5 = cp.Minimize(cp.sum(cp.multiply(c_2, x_4)))
    con_2 = [cp.sum(x_4, axis=0) == d, cp.sum(x_4, axis=1) <= e]
    prob_5 = cp.Problem(obj_5, con_2)
    prob_5.solve(solver="GLPK_MI")
    print("最优值为:", prob_5.value)
    print("最优解为：\n", x_4.value)
    xd = pd.DataFrame(x_4.value)
    xd.to_csv("data/transport_solution_from_text.csv")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.5 运输问题的整数规划（从 Excel 读入）

    同一运输问题的第二种数据读取方式（源程序 data4_5_2.py）：从 `data/transport_cost_table.csv` 读入整张表，手工切分为成本矩阵 `c`、需求向量 `d`（末行）、供应向量 `e`（末列）。目标与约束同上，用 `GLPK_MI` 求解后把解矩阵写入 `data/transport_solution_from_table.csv`。
    """)


@app.cell
def _(cp, pd):
    data = pd.read_csv("data/transport_cost_table.csv", header=None)
    data = data.values
    c_3 = data[:-1, :-1]
    d_2 = data[-1, :-1]
    e_2 = data[:-1, -1]
    x_5 = cp.Variable((6, 8), pos=True)
    obj_6 = cp.Minimize(cp.sum(cp.multiply(c_3, x_5)))
    con_3 = [cp.sum(x_5, axis=0) == d_2, cp.sum(x_5, axis=1) <= e_2]
    prob_6 = cp.Problem(obj_6, con_3)
    prob_6.solve(solver="GLPK_MI")
    print("最优值为:", prob_6.value)
    print("最优解为：\n", x_5.value)
    xd_2 = pd.DataFrame(x_5.value)
    xd_2.to_csv("data/transport_solution_from_table.csv")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.9 分段值班人数优化（显式约束）

    `x` 为 6 个整数变量（源程序 ex4_9_1.py），表示各时段安排的值班人数，目标最小化总人数 `sum(x)`。约束逐条列出相邻两个时段之和不低于该时段需求（35/40/50/45/55/30），并要求非负。用 `GLPK_MI` 求解并打印最优值与最优解。
    """)


@app.cell
def _(cp):
    x_6 = cp.Variable(6, integer=True)
    obj_7 = cp.Minimize(sum(x_6))
    cons_4 = [
        x_6[0] + x_6[5] >= 35,
        x_6[0] + x_6[1] >= 40,
        x_6[1] + x_6[2] >= 50,
        x_6[2] + x_6[3] >= 45,
        x_6[3] + x_6[4] >= 55,
        x_6[4] + x_6[5] >= 30,
        x_6 >= 0,
    ]
    prob_7 = cp.Problem(obj_7, cons_4)
    prob_7.solve(solver="GLPK_MI")
    print("最优值为：", prob_7.value)
    print("最优解为：", x_6.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.9 循环生成约束的等价写法

    与上一单元同一问题的简洁重写（源程序 ex4_9_2.py）：把需求放入数组 `a`，用 `for i in range(6)` 配合 `x[(i-1)%6] + x[i] >= a[i]` 循环生成 6 条相邻时段覆盖约束（环形索引 `(i-1)%6` 实现首尾相接），目标与求解方式不变。
    """)


@app.cell
def _(cp, np):
    a_2 = np.array([35, 40, 50, 45, 55, 30])
    x_7 = cp.Variable(6, integer=True)
    obj_8 = cp.Minimize(sum(x_7))
    cons_5 = [x_7 >= 0]
    cons_5.extend(x_7[(i_2 - 1) % 6] + x_7[i_2] >= a_2[i_2] for i_2 in range(6))
    prob_8 = cp.Problem(obj_8, cons_5)
    prob_8.solve(solver="GLPK_MI")
    print("最优值为：", prob_8.value)
    print("最优解为：", x_7.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.10 0-1 指派问题

    读取成本矩阵 `data/assignment_cost_matrix.csv`（源程序 ex4_10.py）；`x` 为 $4\times 5$ 的 0-1 整数变量，目标最小化 `cp.sum(cp.multiply(c, x))`。约束：变量在 $[0,1]$、每列恰被指派一次（`cp.sum(x, axis=0)==1`）、每行至多指派 2 次（`cp.sum(x, axis=1)<=2`）。用 `GLPK_MI` 求解并打印最优解矩阵与最优值。
    """)


@app.cell
def _(cp, np, pd):
    c_4 = pd.read_csv(
        "data/assignment_cost_matrix.csv", header=None, dtype=float
    ).to_numpy()
    x_8 = cp.Variable((4, 5), integer=True)
    obj_9 = cp.Minimize(cp.sum(cp.multiply(c_4, x_8)))
    cons_6 = [x_8 >= 0, x_8 <= 1, cp.sum(x_8, axis=0) == 1, cp.sum(x_8, axis=1) <= 2]
    prob_9 = cp.Problem(obj_9, cons_6)
    prob_9.solve(solver="GLPK_MI")
    print("最优解为：\n", x_8.value)
    print("最优值为：", prob_9.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.11 覆盖/选址型整数规划

    读取 `data/candidate_site_coordinates.csv`（源程序 ex4_11.py），先用两点欧氏距离 `np.linalg.norm` 构造 $10\times 10$ 距离矩阵 `d`。`x`（被选中的点）与 `y`（点对覆盖）均为 0-1 整数变量，目标最小化 `sum(x)`。约束含：至少覆盖一个点对 `sum(y)>=1`、每个点服务不超过 5 个邻居、以及 linking 约束 `x[i]==y[i,i]`、`d[i,j]*y[i,j]<=10*x[i]`（半径 10 内才可覆盖）、`x[i]>=y[i,j]`。用 `GLPK_MI` 求解并打印最优值、`x` 与 `y`。
    """)


@app.cell
def _(cp, np, pd):
    a_3 = pd.read_csv(
        "data/candidate_site_coordinates.csv", header=None, dtype=float
    ).to_numpy()
    d_3 = np.zeros((10, 10))
    for i_3 in range(10):
        for j in range(10):
            d_3[i_3, j] = np.linalg.norm(a_3[:, i_3] - a_3[:, j])
    x_9 = cp.Variable(10, integer=True)
    y = cp.Variable((10, 10), integer=True)
    obj_10 = cp.Minimize(sum(x_9))
    con_4 = [sum(y) >= 1, cp.sum(y, axis=1) <= 5, x_9 >= 0, x_9 <= 1, y >= 0, y <= 1]
    for i_3 in range(10):
        con_4.append(x_9[i_3] == y[i_3, i_3])
        for j in range(10):
            con_4.append(d_3[i_3, j] * y[i_3, j] <= 10 * x_9[i_3])
            con_4.append(x_9[i_3] >= y[i_3, j])
    prob_10 = cp.Problem(obj_10, con_4)
    prob_10.solve(solver="GLPK_MI")
    print("最优值为:", prob_10.value)
    print("最优解为：\n", x_9.value)
    print("----------\n", y.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.12 投资组合收益随风险上限的变化

    资产风险系数 `b`、收益系数 `c`、到期价值系数 `aeq`（源程序 ex4_12_1.py）。`x` 为 5 个非负投资额，目标最大化收益 `c @ x`；约束为投资总额折算后等于 $M=10000$（`aeq @ x == M`），且各风险资产的风险额 `b·x[1:]` 不超过风险上限 `a*M`。用 `while` 让风险上限 `a` 从 0 以 0.001 步长增至 0.05，逐次用 `GLPK_MI` 求解并记录 `(aa, Q)`，最后绘制收益 $Q$ 随 $a$ 变化的散点折线图。
    """)


@app.cell
def _(cp, np, plt):
    b_2 = np.array([0.025, 0.015, 0.055, 0.026])
    c_5 = np.array([0.05, 0.27, 0.19, 0.185, 0.185])
    x_10 = cp.Variable(5, pos=True)
    aeq = np.array([1, 1.01, 1.02, 1.045, 1.065])
    obj_11 = cp.Maximize(c_5 @ x_10)
    a_4 = 0
    aa = []
    Q = []
    X_2 = []
    M = 10000
    while a_4 < 0.05:
        con_5 = [aeq @ x_10 == M, cp.multiply(b_2, x_10[1:]) <= a_4 * M]
        prob_11 = cp.Problem(obj_11, con_5)
        prob_11.solve(solver="GLPK_MI")
        aa.append(a_4)
        Q.append(prob_11.value)
        X_2.append(x_10.value)
        a_4 = a_4 + 0.001
    _fig, ax = plt.subplots()
    ax.plot(aa, Q, "r*")
    ax.set(xlabel="$a$")
    ax.set_ylabel("$Q$", rotation=0)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.12 风险-收益双目标线性规划前沿

    多目标组合模型的第二种写法（源程序 ex4_12_2.py）。6 个非负变量中前 5 个为各资产投资额、`x[5]` 为风险变量；`LP(w)` 对每个权重 `w[i]` 求解 `cp.Minimize(w[i]*x[5]-(1-w[i])*净收益)`，约束为投资总额=10000 与 `q·x[1:5] <= x[5]`，收集风险 `V=max(q*xx[:-1])`、收益 `Q`，绘制风险-收益折线。分别用等距权重 `w1=np.arange(0,1.1,0.1)` 与重点权重 `w2` 调用两次并打印结果。
    """)


@app.cell
def _(cp, np, plt):
    x_11 = cp.Variable(6, pos=True)
    r = np.array([0.05, 0.28, 0.21, 0.23, 0.25])
    p = np.array([0, 0.01, 0.02, 0.045, 0.065])
    q = np.array([0, 0.025, 0.015, 0.055, 0.026])

    def LP(w):
        V = []
        Q = []
        X = []
        con = [(1 + p) @ x_11[:-1] == 10000, cp.multiply(q[1:], x_11[1:5]) <= x_11[5]]
        for i in range(len(w)):
            obj = cp.Minimize(w[i] * x_11[5] - (1 - w[i]) * ((r - p) @ x_11[:-1]))
            prob = cp.Problem(obj, con)
            prob.solve(solver="GLPK_MI")
            xx = x_11.value
            V.append(max(q * xx[:-1]))
            Q.append((r - p) @ xx[:-1])
            X.append(xx)
        print("w=", w)
        print("V=", np.round(V, 2))
        print("Q=", np.round(Q, 2))
        _fig, ax = plt.subplots()
        ax.plot(V, Q, "*-")
        ax.grid("on")
        ax.set(xlabel="风险（元）", ylabel="收益（元）")
        return X

    w1 = np.arange(0, 1.1, 0.1)
    LP(w1)
    print("--------------")
    w2 = np.array([0.766, 0.767, 0.81, 0.811, 0.824, 0.825, 0.962, 0.963, 1.0])
    X_3 = LP(w2)
    print(X_3[-3])
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.13 旅行商问题（TSP）整数规划

    读取关联矩阵 `data/tsp_incidence_matrix.csv`，将空值置 0（源程序 ex4_13.py）。按列构造加权邻接矩阵 `w`（$w_{ij}=\sum_k a_{ki}a_{kj}$，对角及虚拟点置 0），并存为 `data/tsp_weighted_adjacency.csv`。以 `x`（0-1 边选择矩阵）与 `u`（MTZ 子序变量）建立 TSP：目标最小化 `cp.sum(cp.multiply(w, x))`，约束为每行每列度均为 1（构成哈密顿回路）以及 MTZ 消子回路约束 `u[i]-u[j]+(n+1)*x[i,j]<=n`。用 `GLPK_MI` 求解后打印最优值、解矩阵及所有 `x_ij=1` 的位置。
    """)


@app.cell
def _(cp, np, pd):
    a_5 = pd.read_csv("data/tsp_incidence_matrix.csv", header=None)
    a_5 = a_5.values
    a_5[np.isnan(a_5)] = 0
    _m, n = a_5.shape
    w = np.ones((n + 1, n + 1)) * 10000000
    for i_4 in range(n):
        for j_2 in range(n):
            if i_4 != j_2:
                w[i_4, j_2] = sum(a_5[:, i_4] * a_5[:, j_2])
    for i_4 in range(n):
        w[i_4, n] = 0
        w[n, i_4] = 0
    wd = pd.DataFrame(w)
    wd.to_csv("data/tsp_weighted_adjacency.csv")
    x_12 = cp.Variable((n + 1, n + 1), integer=True)
    u = cp.Variable(n + 1, integer=True)
    obj_12 = cp.Minimize(cp.sum(cp.multiply(w, x_12)))
    con_6 = [
        cp.sum(x_12, axis=0) == 1,
        cp.sum(x_12, axis=1) == 1,
        x_12 >= 0,
        x_12 <= 1,
        u[0] == 0,
        u[1:] >= 1,
        u[1:] <= n,
    ]
    con_6.extend(
        u[i_4] - u[j_2] + (n + 1) * x_12[i_4, j_2] <= n
        for i_4 in range(n + 1)
        for j_2 in range(1, n + 1)
    )
    prob_12 = cp.Problem(obj_12, con_6)
    prob_12.solve(solver="GLPK_MI")
    print("最优值为:", prob_12.value)
    print("最优解为：\n", x_12.value)
    i_4, j_2 = np.nonzero(x_12.value)
    print("xij=1 对应的行列位置如下：")
    print(i_4 + 1)
    print(j_2 + 1)


if __name__ == "__main__":
    app.run()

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

    本 notebook 汇总综合评价方法：指标数据的归一化/标准化预处理、Logistic 增长型隶属函数标定、人岗匹配的 0-1 整数规划（`cvxpy`）、灰色关联分析、TOPSIS 熵权与秩和比（`scipy.stats.rankdata`）、模糊集合贴近度、隶属度函数加权综合以及 DEA 数据包络分析。统一引入 `cvxpy`、`numpy`、`pandas`、`matplotlib` 与 `scipy`。
    """)


@app.cell
def _():
    import cvxpy as cp
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.optimize import fsolve
    from scipy.stats import rankdata

    return cp, fsolve, np, pd, plt, rankdata


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12.1  指标数据的归一化与标准化预处理

    读取 `data/evaluation_indicator_matrix.csv` 的指标矩阵 a，逐列计算 2 范数 b、列最大值 m1、列最小值 m2，据此生成三种规范化矩阵：R1 = a/b 为列向量归一化，R2 = a/m1 为比例变换，R3 = (a-m2)/(m1-m2) 为极差变换。第 4 列为成本型（越小越好）指标，故分别取 1-a/b、m2/a、(m1-a)/(m1-m2) 作逆向处理。结果 R1 以 `%.4f` 写入 `data/evaluation_normalized_matrix.csv`，三种矩阵再写入 `data/evaluation_normalization_sheets.xlsx` 的三个 Sheet 便于后续制表。（源程序 ex14_1.py）
    """)


@app.cell
def _(np, pd):
    a = pd.read_csv("data/evaluation_indicator_matrix.csv", dtype=float).to_numpy()
    b = np.linalg.norm(a, axis=0)
    m1 = a.max(axis=0)
    m2 = a.min(axis=0)
    R1 = a / b
    R2 = a / m1
    R3 = (a - m2) / (m1 - m2)
    R1[:, 3] = 1 - a[:, 3] / b[3]
    R2[:, 3] = m2[3] / a[:, 3]
    R3[:, 3] = (m1[3] - a[:, 3]) / (m1[3] - m2[3])
    np.savetxt(
        "data/evaluation_normalized_matrix.csv",
        R1,
        fmt="%.4f",
        delimiter=",",
        header="indicator_1,indicator_2,indicator_3,indicator_4,indicator_5,indicator_6",
        comments="",
    )
    f = pd.ExcelWriter("data/evaluation_normalization_sheets.xlsx")
    pd.DataFrame(R1).to_excel(f, index=None)
    pd.DataFrame(R2).to_excel(f, sheet_name="Sheet2", index=None)
    pd.DataFrame(R3).to_excel(f, sheet_name="Sheet3", index=None)
    f.close()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    综合测评隶属度标定示例（源程序 anli14_1_1.py）。用 `fsolve` 解出 Logistic 型隶属函数的待定参数：
    对增长型部分 `f1` 由 f(1)=0.01、f(3)=0.8 定出 c1（alpha、beta）；对饱和型部分 `f2` 由对数直线在 x=3、x=5 处取值 0.8、1 定出 c2（a、b）。`fx(x)` 将两段按 x∈[1,3]、x∈(3,5] 拼接成分段隶属函数，并绘出曲线（x0=np.linspace(1,5,100)）。
    随后读 `data/evaluation_indicator_matrix.csv`：第 0 列为初试成绩 d1，第 3 列起为复试指标 d2，经 `fx` 打分后按行取均值再极差标准化得复试成绩 e2，初试成绩同样标准化得 e1，综合得分 f=(e1+e2)/2；    `np.argsort(-f)` 从大到小取逆序、再映射为 1..n 的名次，打印得分与名次并把 f 写入 `data/evaluation_composite_scores.csv`，避免覆盖后续综合评价使用的规范化矩阵 `data/evaluation_normalized_matrix.csv`。（原代码中 `f2=fx(2)`、`f4=fx(4)` 为演示标定值的死变量，已删。）
    """)


@app.cell
def _(fsolve, np, pd, plt):
    def f1(t):
        return [
            1 / (1 + t[0] / (1 - t[1]) ** 2) - 0.01,
            1 / (1 + t[0] / (3 - t[1]) ** 2) - 0.8,
        ]

    c1 = fsolve(f1, [0.5, 0.5])

    def f2(t):
        return [t[0] * np.log(3) + t[1] - 0.8, t[0] * np.log(5) + t[1] - 1]

    c2 = fsolve(f2, [0.5, 0.5])

    def fx(x):
        return 1 / (1 + c1[0] / (x - c1[1]) ** 2) * ((x >= 1) & (x <= 3)) + (
            c2[0] * np.log(x) + c2[1]
        ) * ((x > 3) & (x <= 5))

    x0 = np.linspace(1, 5, 100)
    _fig, ax = plt.subplots()
    ax.plot(x0, fx(x0))
    d0 = pd.read_csv("data/evaluation_indicator_matrix.csv", dtype=float).to_numpy()
    d1 = d0[:, 0]
    d2 = d0[:, 3:]
    e20 = fx(d2)
    e21 = e20.mean(1)
    e2 = (e21 - min(e21)) / (max(e21) - min(e21))
    e1 = (d1 - min(d1)) / (max(d1) - min(d1))
    f_2 = (e1 + e2) / 2
    ind = np.argsort(-f_2)
    ind[ind] = np.arange(1, len(ind) + 1)
    print("综合得分：\n", f_2)
    print("综合得分排序：\n", ind)
    np.savetxt(
        "data/evaluation_composite_scores.csv",
        f_2,
        delimiter=",",
        header="composite_score",
        comments="",
    )
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    人岗匹配 0-1 整数规划（源程序 anli14_1_2.py）。方法与上一格类似，但增长段端点改为 f(1)=0.01、f(4)=0.8，饱和段对数直线过 (4,0.8)、(7,1)，得隶属函数 f(x)。`g(x)` 把评分差值映射为等级分（差 0→4、-1→5、…、≥3→1），对每位应聘者 i 与每个部门 j，用 `f(g(b_j-a_i)).mean()` 得到部门对应聘者的评分矩阵 s。
    读取 16 名应聘者的指标 `data/applicant_profiles.csv`、综合得分 `data/applicant_composite_scores.csv` 与 7 个部门的指标 `data/department_indicator_data.csv`。用 `cvxpy` 构造 0-1 整数变量 x（n 名应聘者 × m 个部门），目标 `Maximize` 综合得分与匹配评分之和，约束：总录用 8 人、每人至多 1 部门、每部门 1~2 人。以 `GLPK_MI` 求解后打印最优值与最优解，提取非零匹配 `np.nonzero`，按部门序号排序后与评分矩阵 s 一起写入 `data/job_matching_scores.xlsx`。（原代码中 `f17=f(np.arange(1,8))` 为演示死变量，已删。）
    """)


@app.cell
def _(cp, fsolve, np, pd):
    def f1_2(t):
        return [
            1 / (1 + t[0] / (1 - t[1]) ** 2) - 0.01,
            1 / (1 + t[0] / (4 - t[1]) ** 2) - 0.8,
        ]

    c1_2 = fsolve(f1_2, [0.5, 0.5])

    def f2_2(t):
        return [t[0] * np.log(4) + t[1] - 0.8, t[0] * np.log(7) + t[1] - 1]

    c2_2 = fsolve(f2_2, [0.5, 0.5])

    def f_3(x):
        return 1 / (1 + c1_2[0] / (x - c1_2[1]) ** 2) * ((x >= 1) & (x <= 4)) + (
            c2_2[0] * np.log(x) + c2_2[1]
        ) * ((x > 4) & (x <= 7))

    d1_2 = pd.read_csv("data/applicant_profiles.csv", dtype=float).to_numpy()
    d2_2 = pd.read_csv("data/department_indicator_data.csv", dtype=float).to_numpy()
    a_2 = d1_2[:, 3:]
    b_2 = d2_2[:, 6:]

    def g(x):
        return (
            4 * (x == 0)
            + 5 * (x == -1)
            + 6 * (x == -2)
            + 7 * (x == -3)
            + 3 * (x == 1)
            + 2 * (x == 2)
            + (x >= 3)
        )

    m = b_2.shape[0]
    n = a_2.shape[0]
    s = np.zeros((n, m))
    for i_2 in range(n):
        for j in range(m):
            t1 = g(b_2[j, :] - a_2[i_2, :])
            t2 = f_3(t1)
            s[i_2, j] = t2.mean()
    d = (
        pd.read_csv("data/applicant_composite_scores.csv", dtype=float)
        .to_numpy()
        .ravel()
    )
    x_2 = cp.Variable((n, m), integer=True)
    obj = cp.Maximize(
        cp.sum(cp.multiply(d, cp.sum(x_2, axis=1))) + cp.sum(cp.multiply(s, x_2))
    )
    con = [
        cp.sum(x_2) == 8,
        cp.sum(x_2, axis=1) <= 1,
        cp.sum(x_2, axis=0) >= 1,
        cp.sum(x_2, axis=0) <= 2,
        x_2 >= 0,
        x_2 <= 1,
    ]
    prob = cp.Problem(obj, con)
    prob.solve(solver="GLPK_MI")
    print("最优值：", prob.value)
    print("最优解：\n", x_2.value)
    i_2, j = np.nonzero(x_2.value)
    pf0 = s * x_2.value
    pf = pf0[np.nonzero(pf0)]
    out = np.vstack([j + 1, i_2 + 1, d[i_2], pf])
    ind_2 = np.argsort(j)
    out = out[:, ind_2]
    fid = pd.ExcelWriter("data/job_matching_scores.xlsx")
    pd.DataFrame(s).to_excel(fid, index=None)
    pd.DataFrame(out).to_excel(fid, sheet_name="Sheet2", index=None)
    fid.close()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    基于相互满意度的人岗匹配（源程序 anli14_1_3.py）。`fx(x)=log(4-x)/log(3)` 在 x=1,2,3 处取值得到权重向量 w，用于部门满意度的分档加权。    读取 `data/applicant_profiles.csv` 的志愿类别列 a（第 1、2 列）与 `data/department_indicator_data.csv` 的部门客观评分列，`g(x)` 把志愿类别映射到部门编号。构造权重矩阵 wij（第一志愿权重 1、第二志愿权重 w[1]），与部门客观均值相乘得应聘者对部门的满意度 t；读取上一步结果 `data/job_matching_scores.xlsx` 得部门对应聘者的评分 s，相互满意度 `r=sqrt(s*t)`。再用 `cvxpy` 求与上一格相同约束的 0-1 最大匹配，打印最优值/最优解、提取非零满意度并按部门排序，写入 `data/mutual_satisfaction_matching.csv`。
    """)


@app.cell
def _(cp, np, pd):
    def fx_2(x):
        return np.log(4 - x) / np.log(3)

    w = fx_2(np.arange(1, 4))
    d1_3 = pd.read_csv("data/applicant_profiles.csv", dtype=float).to_numpy()
    d2_3 = pd.read_csv("data/department_indicator_data.csv", dtype=float).to_numpy()
    a_3 = d1_3[:, [1, 2]]

    def g_2(x):
        return (
            0 * (x == 1)
            + np.array([1, 2]) * (x == 2)
            + np.array([3, 4]) * (x == 3)
            + np.array([5, 6]) * (x == 4)
        )

    wij = np.zeros((16, 7))
    for i_3 in range(16):
        wij[i_3, g_2(a_3[i_3, 0])] = 1
        wij[i_3, g_2(a_3[i_3, 1])] = w[1]
    tj = d2_3[:, 1:6]
    t = wij * tj.mean(axis=1)
    s_2 = pd.read_excel("data/job_matching_scores.xlsx").values
    r = np.sqrt(s_2 * t)
    x_3 = cp.Variable((16, 7), integer=True)
    obj_2 = cp.Maximize(cp.sum(cp.multiply(r, x_3)))
    con_2 = [
        cp.sum(x_3) == 8,
        cp.sum(x_3, axis=1) <= 1,
        cp.sum(x_3, axis=0) >= 1,
        cp.sum(x_3, axis=0) <= 2,
        x_3 >= 0,
        x_3 <= 1,
    ]
    prob_2 = cp.Problem(obj_2, con_2)
    prob_2.solve(solver="GLPK_MI")
    print("最优值：", prob_2.value)
    xx = x_3.value
    print("最优解：\n", xx)
    i_3, j_2 = np.nonzero(xx)
    fc0 = r * xx
    fc = fc0[np.nonzero(fc0)]
    out_2 = np.vstack([j_2 + 1, i_3 + 1, fc])
    ind_3 = np.argsort(j_2)
    out_2 = out_2[:, ind_3]
    pd.DataFrame(
        out_2, columns=[f"match_{i}" for i in range(1, out_2.shape[1] + 1)]
    ).to_csv("data/mutual_satisfaction_matching.csv", index=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12.2  TOPSIS、灰色关联、熵权与秩和比综合评价

    读取 `data/evaluation_normalized_matrix.csv` 的规范化矩阵 a，用四种方法分别给对象打分：①TOPSIS——以列最大/最小为正、负理想解 bp/bm，算欧氏距离 d1、d2，贴近度 f1=d2/(d1+d2)；②灰色关联——参考序列与各行之差 c，取最大差 m1、最小差 m2，分辨系数 r=0.5，关联系数 xs 后按行求均值 f2；③熵权法——特征比重 P=a/a.sum(axis=0)，信息熵 e 求出差异系数 g=1-e，权重 `w=g/g.sum()`（g 为 ndarray，`.sum()` 与原 `sum(g)` 完全等价），评价值 f3=P@w；④秩和比——`rankdata(a,axis=0)` 逐列编秩后取行均值除以对象数 n 得 RSR。分别打印四类评价值（灰色关联、熵权、秩和比保留 4 位）。（源程序 ex14_2.py）
    """)


@app.cell
def _(np, pd, rankdata):
    a_4 = pd.read_csv("data/evaluation_normalized_matrix.csv", dtype=float).to_numpy()
    bp = a_4.max(axis=0)
    bm = a_4.min(axis=0)
    d1_4 = np.linalg.norm(a_4 - bp, axis=1)
    d2_4 = np.linalg.norm(a_4 - bm, axis=1)
    f1_3 = d2_4 / (d1_4 + d2_4)
    print("TOPSIS 评价值：", f1_3)
    c = bp - a_4
    m1_2 = c.max()
    m2_2 = c.min()
    r_2 = 0.5
    xs = (m2_2 + r_2 * m1_2) / (c + r_2 * m1_2)
    f2_3 = xs.mean(axis=1)
    print("灰色关联度：", np.round(f2_3, 4))
    n_2 = a_4.shape[0]
    s_3 = a_4.sum(axis=0)
    P = a_4 / s_3
    e = -(P * np.log(P)).sum(axis=0) / np.log(n_2)
    g_3 = 1 - e
    w_2 = g_3 / g_3.sum()
    f3 = P @ w_2
    print("评价值：", np.round(f3, 4))
    R = rankdata(a_4, axis=0)
    RSR = R.mean(axis=1) / n_2
    print("秩和比：", np.round(RSR, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12.3  模糊集合的贴近度

    给定三个隶属函数向量 a 与目标向量 b，对每个 e 计算贴近度 $1-\sum|e-b|/3$（$\sum|e-b|$ 即 `abs(e-b).sum()`，与内置 `sum` 等价），结果保留 4 位打印。原逐行 append 循环已改写为列表推导式，数值不变。（源程序 ex14_3.py）
    """)


@app.cell
def _(np):
    a_5 = np.array([[0.4, 0.3, 0.5, 0.3], [0.3, 0.3, 0.4, 0.4], [0.2, 0.3, 0.3, 0.3]])
    b_3 = np.array([0.2, 0.3, 0.4, 0.3])
    N = np.array([1 - abs(e - b_3).sum() / 3 for e in a_5])
    print("贴近度为：", np.round(N, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12.4  隶属度函数加权综合评值

    读取 `data/fuzzy_evaluation_data.csv`（5 行指标），为第 i 行定义隶属度函数 f1..f5（分别为线性型、负线性型、梯形/降半型等）。原代码用 `eval("f{i+1}(a[i])")` 动态调用，存在安全隐患（S307），现改为安全等价写法：把函数放入列表 `funcs=[f1,f2,f3,f4,f5]`，用 `R=np.array([funcs[i](a[i]) for i in range(len(a))])` 逐行调用对应函数——已用 kaggle 环境断言新旧结果数组完全一致（byte-identical）。再以权重 w 求综合评价值 B=w@R，保留 4 位打印。（源程序 ex14_4.py）
    """)


@app.cell
def _(np, pd):
    a_6 = pd.read_csv("data/fuzzy_evaluation_data.csv", dtype=float).to_numpy()

    def f1_4(x):
        return x / 8800

    def f2_4(x):
        return 1 - x / 8000

    def f3_2(x):
        return (x <= 5.5) + (8 - x) / (8 - 5.5) * ((x > 5.5) & (x < 8))

    def f4(x):
        return 1 - x / 200

    def f5(x):
        return (x - 50) / (1500 - 50)

    funcs = [f1_4, f2_4, f3_2, f4, f5]
    R_2 = np.array([funcs[i](a_6[i]) for i in range(len(a_6))])
    w_3 = np.array([0.25, 0.2, 0.2, 0.1, 0.25])
    B = w_3 @ R_2
    print("评价值：", np.round(B, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12.5  DEA 数据包络分析

    读取 `data/dea_input_output_data.csv`，前三列为投入 a、后两列为产出 b。对每个决策单元 j，用 `cvxpy` 求权重变量 u（投入权，pos=True）、v（产出权，pos=True）：约束所有单元“产出加权 ≥ 投入加权”且第 j 个单元投入加权=1，目标最大化第 j 个单元的产出加权。以 `GLPK_MI` 求解后打印各单元最优值与最优权重（各保留 4 位）。（源程序 ex14_5.py）
    """)


@app.cell
def _(cp, np, pd):
    d_2 = pd.read_csv("data/dea_input_output_data.csv", dtype=float).to_numpy()
    a_7 = d_2[:, :3]
    b_4 = d_2[:, 3:]
    u = cp.Variable(3, pos=True)
    v = cp.Variable(2, pos=True)
    for j_3 in range(10):
        con_3 = [a_7 @ u >= b_4 @ v, a_7[j_3] @ u == 1]
        obj_3 = cp.Maximize(b_4[j_3] @ v)
        prob_3 = cp.Problem(obj_3, con_3)
        prob_3.solve(solver="GLPK_MI")
        print("第", str(j_3 + 1), "个对象最优值：", round(prob_3.value, 4))
        print("最优解：\n", np.round(u.value, 4), "\n", np.round(v.value, 4))


if __name__ == "__main__":
    app.run()

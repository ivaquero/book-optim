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

    本例集合覆盖概率论与数理统计的常用计算：分布的密度/概率、数字特征、描述性统计、QQ 图与直方图、置信区间、假设检验（Z 检验、单样本/双样本 t 检验、卡方拟合优度、K-S 正态性检验）以及单因素/双因素方差分析。统一从 `scipy.stats`、`statsmodels` 引入。
    """)


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy.stats as ss
    import statsmodels.api as sm
    from scipy.optimize import fsolve
    from scipy.stats import binom, expon, f, gamma, norm, probplot, sem, t
    from statsmodels.stats.weightstats import ttest_ind, ztest

    return (
        binom,
        expon,
        f,
        fsolve,
        gamma,
        norm,
        np,
        pd,
        plt,
        probplot,
        sem,
        sm,
        ss,
        t,
        ttest_ind,
        ztest,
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
    ## 7.1  Gamma 与指数分布的概率密度

    在同一画布并排绘制尺度参数 $\theta$ 取 $\frac{1}{3},1,2$ 时的 Gamma(1, $\theta$) 与 Exponential($\theta$) 概率密度曲线（源程序 ex9_1.py）。两个子图各用三种线型区分三种尺度。
    """)


@app.cell
def _(expon, gamma, np, plt):
    x = np.linspace(0, 3, 100)
    scales = [1 / 3, 1, 2]
    styles = ["*-", ".-", "o-"]
    labels = ["$\\theta=\\frac{1}{3}$", "$\\theta=1$", "$\\theta=2$"]
    _fig, (ax, ax2) = plt.subplots(1, 2)
    for sc, st, lb in zip(scales, styles, labels):
        ax.plot(x, gamma.pdf(x, 1, scale=sc), st, label=lb)
        ax2.plot(x, expon.pdf(x, scale=sc), st, label=lb)
    for a in (ax, ax2):
        a.set(xlabel="$x$", ylabel="$f(x)$")
        a.legend()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.2  二项分布的概率质量函数

    计算 $B(6,\,0.3)$ 各取值的概率质量并绘图（源程序 ex9_2.py）。左子图用红色圆点标出概率、并以竖线（`vlines`，线宽 `lw=2`、透明度 `alpha=0.5`）连接横轴；右子图用火柴图 `stem` 呈现同一分布，结果保存为 `data/binomial_pmf_plot.png`。
    """)


@app.cell
def _(binom, np, plt):
    n, p = (6, 0.3)
    x_2 = np.arange(7)
    y = binom.pmf(x_2, n, p)
    fig, (ax_2, ax2_2) = plt.subplots(1, 2)
    ax_2.plot(x_2, y, "ro")
    ax_2.vlines(x_2, 0, y, "k", lw=2, alpha=0.5)
    ax2_2.stem(x_2, y)
    fig.savefig("data/binomial_pmf_plot.png", dpi=500)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.3  正态分布分位数与方程求根

    先求 $N(3,2^2)$ 的 0.25 分位数 `c1`；再以 `fsolve` 从初值 1 出发求 $1-\Phi(c)-3\Phi(c)=0$ 的零点 `c2`（源程序 ex9_3.py）。
    """)


@app.cell
def _(fsolve, norm):
    c1 = norm.ppf(0.25, loc=3, scale=2)

    def fc(c):
        return 1 - norm.cdf(c, loc=3, scale=2) - 3 * norm.cdf(c, loc=3, scale=2)

    c2 = fsolve(fc, 1)
    print("c1=", c1)
    print("c2=", c2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.4  指数分布的数字特征

    用 `expon.stats` 一次性返回尺度参数为 3 的指数分布的均值、方差、偏度、峰度（mvsk，源程序 ex9_4.py）。
    """)


@app.cell
def _(expon):
    print(expon.stats(scale=3, moments="mvsk"))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.5  按行计算多种描述统计量

    读取 `data/two_group_scores.csv`（无表头，行表示甲、乙两组成绩）转为数组后，按行（`axis=1`）分别计算均值、中位数、极差、样本方差（`ddof=1`）、样本标准差，并对整个矩阵计算协方差矩阵与相关系数矩阵（源程序 ex9_5.py）。
    """)


@app.cell
def _(np, pd):
    a_2 = pd.read_csv("data/two_group_scores.csv", header=None)
    b = a_2.values
    _mu = np.mean(b, axis=1)
    _zw = np.median(b, axis=1)
    _jc = np.ptp(b, axis=1)
    _fc = np.var(b, axis=1, ddof=1)
    _bz = np.std(b, axis=1, ddof=1)
    _xf = np.cov(b)
    _xs = np.corrcoef(b)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.6  转置后用 pandas 汇总描述统计

    读取同一数据并转置（列变组、行为样本），用 `describe` 输出计数/均值/标准差/分位数等，再分别输出偏度 `skew`、峰度 `kurt` 与 90% 分位数 `quantile(0.9)`（源程序 ex9_6.py）。
    """)


@app.cell
def _(pd):
    df_2 = pd.read_csv("data/two_group_scores.csv", header=None).T
    print(df_2.describe())
    print("-----\n偏度：\n", df_2.skew())
    print("-----\n峰度：\n", df_2.kurt())
    print("-----\n90% 分位数：\n", df_2.quantile(0.9))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.7  直方图的两种画法

    转置数据后用 `ax.hist` 分列绘制两组的 5 桶直方图并打印第一组的分组结果；随后用 `df.hist(bins=5)` 演示 pandas 自带的分面直方图（另一种画法，源程序 ex9_7.py）。
    """)


@app.cell
def _(pd, plt):
    df_3 = pd.read_csv("data/two_group_scores.csv", header=None).T
    _fig, (ax_3, ax2_3) = plt.subplots(1, 2)
    h1 = ax_3.hist(df_3[0], 5)
    print(h1)
    ax2_3.hist(df_3[1], 5)
    df_3.hist(bins=5)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.8  箱线图对比两组

    转置数据后用 `ax.boxplot` 绘制甲、乙两班成绩的箱线图，横轴标签为“甲班”“乙班”（源程序 ex9_8.py）。
    """)


@app.cell
def _(pd, plt):
    df_4 = pd.read_csv("data/two_group_scores.csv", header=None).T
    _fig, ax_4 = plt.subplots()
    ax_4.boxplot(df_4, tick_labels=["甲班", "乙班"])
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.9  累积频率直方图

    提取甲班成绩（转置后第 0 列），以 `density=True, histtype="step", cumulative=True` 绘制累积分布阶梯直方图并打印分组结果，加网格（源程序 ex9_9.py）。
    """)


@app.cell
def _(pd, plt):
    df_5 = pd.read_csv("data/two_group_scores.csv", header=None)
    d = df_5.T[0]
    _fig, ax_5 = plt.subplots()
    h = ax_5.hist(d, density=True, histtype="step", cumulative=True)
    print(h)
    ax_5.grid()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.10  QQ 图与正态概率图

    提取甲班成绩，排序后用理论正态分位数作横轴、样本排序值作纵轴画 QQ 图，并叠加对角参照直线判断正态性；右子图用 `probplot` 直接绘制正态概率图（源程序 ex9_10.py）。
    """)


@app.cell
def _(norm, np, pd, plt, probplot):
    df_6 = pd.read_csv("data/two_group_scores.csv", header=None)
    d_2 = df_6.values[0]
    mu, s = (d_2.mean(), d_2.std())
    sd = np.sort(d_2)
    n_2 = len(d_2)
    x_3 = (np.arange(n_2) + 0.5) / n_2
    yi = norm.ppf(x_3, mu, s)
    _fig, (ax_6, _ax2) = plt.subplots(1, 2)
    ax_6.plot(yi, sd, "o", label="QQ 图")
    ax_6.plot(sd, sd, label="参照直线")
    ax_6.legend()
    probplot(d_2, plot=plt)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.11  均值的 t 置信区间

    读取 `data/sample_mean_ci_data.csv` 展平，计算样本均值与标准误 `sem`，用自由度 $n-1$ 的双侧 95% t 分位数构造均值的置信区间并保留 4 位小数（源程序 ex9_11.py）。
    """)


@app.cell
def _(np, pd, sem, t):
    d_3 = (
        pd.read_csv("data/sample_mean_ci_data.csv", header=None, dtype=float)
        .to_numpy()
        .flatten()
    )
    n_3 = len(d_3)
    xb = d_3.mean()
    se = sem(d_3)
    a_3 = 0.05
    ta = t.ppf(1 - a_3 / 2, n_3 - 1)
    L = [xb - se * ta, xb + se * ta]
    print(np.round(L, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.12  已知方差的双侧 Z 检验

    样本标准差未知但总体标准差 $\sigma=4.2$ 已知，用 `ztest` 检验均值是否为 26；将返回的 z 统计量记为 `tstat`（避免覆盖 t 分布），再结合样本标准差换算，并与双侧 $\alpha/2$ 分位数比较（源程序 ex9_12.py）。
    """)


@app.cell
def _(norm, np, ztest):
    alpha = 0.05
    sigma = 4.2
    a_4 = np.array(
        [26.01, 26.0, 25.98, 25.86, 26.32, 25.58, 25.32, 25.89, 26.32, 26.18]
    )
    tstat, p_2 = ztest(a_4, value=26)
    z = tstat * a_4.std(ddof=1) / sigma
    za = norm.ppf(1 - alpha / 2)
    print("z 统计量：", z)
    print("p 值：", p_2)
    print("分位数：", za)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.13  单样本右尾 Z 检验

    读取 `data/z_test_sample.csv` 展平，用 `ztest` 做大样本右尾（`alternative="larger"`）检验 $H_0:\mu=225$，打印检验统计量（源程序 ex9_13.py）。
    """)


@app.cell
def _(np, pd, ztest):
    a_5 = (
        pd.read_csv("data/z_test_sample.csv", header=None, dtype=float)
        .to_numpy()
        .flatten()
    )
    ts, _ = ztest(a_5, value=225, alternative="larger")
    print("t 统计量值：", ts)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.14  两独立样本 t 检验（库函数 + 手写）

    读取 `data/two_sample_t_test_data.csv` 两行数据为 a、b，先用 `ttest_ind` 做右尾两样本 t 检验，打印统计量、p 值与自由度；随后不依赖库函数，按合并方差公式$t=\dfrac{\bar{x}_a-\bar{x}_b}{s_p\sqrt{1/n_1+1/n_2}}$ 手写复现同一统计量（源程序 ex9_14.py）。
    """)


@app.cell
def _(np, pd, ttest_ind):
    two_sample_df = pd.read_csv(
        "data/two_sample_t_test_data.csv", header=None, dtype=float
    )
    a_6 = two_sample_df.iloc[0].dropna().to_numpy()
    b_2 = two_sample_df.iloc[1].dropna().to_numpy()
    tstat_2, p_3, dof = ttest_ind(a_6, b_2, alternative="larger")
    print("检验统计量为：", tstat_2)
    print("p 值为:", p_3)
    print("自由度为：", dof)
    n1, n2 = (len(a_6), len(b_2))
    xa, xb_2 = (a_6.mean(), b_2.mean())
    sa2, sb2 = (a_6.var(ddof=1), b_2.var(ddof=1))
    sp = np.sqrt(((n1 - 1) * sa2 + (n2 - 1) * sb2) / (n1 + n2 - 2))
    ts_2 = (xa - xb_2) / (sp * np.sqrt(1 / n1 + 1 / n2))
    print("检验统计量为：", ts_2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.15  泊松分布的卡方拟合优度检验

    给定观测频数（次数 0~6），以样本均值估计泊松参数 $\lambda$，计算 0、1、2 及“$\ge 3$”合并组的期望频数与观测频数；分别用 `chisquare`（`ddof=1`）和$\sum O^2/E-n$ 两种公式计算统计量并比较（源程序 ex9_15.py）。
    """)


@app.cell
def _(np, ss):
    obs = np.array([36, 40, 19, 2, 0, 2, 1])
    vals = np.arange(7)
    n_4 = obs.sum()
    lamda = obs @ vals / n_4
    p0 = ss.poisson.pmf(range(3), lamda)
    p_4 = np.hstack([p0, 1 - p0.sum()])
    ex = n_4 * p_4
    ob = np.hstack([obs[:3], obs[3:].sum()])
    kf1 = ss.chisquare(ob, ex, ddof=1).statistic
    kf2 = (ob**2 / ex).sum() - n_4
    print(kf1)
    print(kf2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.16  指数分布的卡方拟合优度检验

    以 100、200、300、$\infty$ 为分点，用 Exponential(scale=200) 的 CDF 求各区间概率，与四段观测频数比较；用 `chisquare` 计算统计量与 p 值，输出统计量（保留 4 位，源程序 ex9_16.py）。
    """)


@app.cell
def _(np, ss):
    edges = np.array([100, 200, 300, np.inf])
    cdf_vals = ss.expon.cdf(edges, scale=200)
    p_5 = np.hstack([cdf_vals[0], np.diff(cdf_vals)])
    ob_2 = np.array([121, 78, 43, 58])
    n_5 = ob_2.sum()
    ex_2 = n_5 * p_5
    kf, _pv = ss.chisquare(ob_2, ex_2)
    print("检验统计量的值：", round(kf, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.17  K-S 正态性检验

    读取 `data/normality_test_sample.csv` 所有数值，以样本均值、样本标准差为参数，用 `kstest` 做正态性Kolmogorov–Smirnov 检验，打印统计量与 p 值（各保留 4 位，源程序 ex9_17.py）。
    """)


@app.cell
def _(np, pd, ss):
    d_4 = (
        pd.read_csv("data/normality_test_sample.csv", header=None, dtype=float)
        .to_numpy()
        .ravel()
    )
    b_3 = d_4[~np.isnan(d_4)]
    xb_3, s_2 = (b_3.mean(), b_3.std(ddof=1))
    st_2, p_6 = ss.kstest(b_3, ss.norm(loc=xb_3, scale=s_2).cdf)
    print("统计量：", round(st_2, 4))
    print("p 值", round(p_6, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.18  单因素方差分析（含缺失值）

    读取 `data/one_way_anova_groups.csv`，转置后剔除 NaN 得到观测值 y，并按组构造因子 x（4 组、各组样本数分别为 5、4、4、3）；用 `ols("y~C(x)")` 建模后 `anova_lm` 输出方差分析表（源程序 ex9_18.py）。
    """)


@app.cell
def _(np, pd, sm):
    a_7 = pd.read_csv("data/one_way_anova_groups.csv", header=None)
    b_4 = a_7.values.T
    y_2 = b_4[~np.isnan(b_4)]
    x_4 = np.hstack([np.ones(5), np.full(4, 2), np.full(4, 3), np.full(3, 4)])
    data = {"x": x_4, "y": y_2}
    model = sm.formula.ols("y~C(x)", data).fit()
    anovat = sm.stats.anova_lm(model)
    print(anovat)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.19  单因素方差分析（F 临界值与总偏差平方和）

    读取 `data/one_way_anova_data.csv`，展平观测值并按处理（4 行）与水平（1~5）构造因子 x（`np.repeat` 即每水平重复 4 次）；`ols`+`anova_lm` 得到方差表后，用 F 分布求$\alpha=0.05$ 上侧临界值，并给出总的偏差平方和（源程序 ex9_19.py）。
    """)


@app.cell
def _(f, np, pd, sm):
    arr = pd.read_csv(
        "data/one_way_anova_data.csv", header=None, dtype=float
    ).to_numpy()
    y_3 = arr.flatten()
    x_5 = np.repeat(np.arange(1, 6), 4)
    data_2 = {"x": x_5, "y": y_3}
    m = sm.formula.ols("y~C(x)", data_2).fit()
    s_3 = sm.stats.anova_lm(m)
    fa = f.ppf(0.95, s_3.df.iloc[0], s_3.df.iloc[1])
    ts_3 = s_3.sum_sq.sum()
    print(s_3)
    print("临界值：", round(fa, 4))
    print("总的偏差平方和：", round(ts_3, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.20  双因素无交互方差分析

    读取 `data/two_way_anova_additive_data.csv`（4×3 矩阵），行因子 x1 取 1~4（每个重复 3 次）、列因子 x2 取 1~3（循环 4 次）；用可加模型 `y~C(x1)+C(x2)` 做双因素方差分析并输出方差表（源程序 ex9_20.py）。
    """)


@app.cell
def _(np, pd, sm):
    a_8 = pd.read_csv(
        "data/two_way_anova_additive_data.csv", header=None, dtype=float
    ).to_numpy()
    x1 = np.repeat(np.arange(1, 5), 3)
    x2 = np.tile(np.arange(1, 4), 4)
    data_3 = {"x1": x1, "x2": x2, "y": a_8.flatten()}
    m_2 = sm.formula.ols("y~C(x1)+C(x2)", data_3).fit()
    s_4 = sm.stats.anova_lm(m_2)
    print(s_4)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.21  双因素含交互方差分析

    读取 `data/two_way_anova_interaction_data.csv`（4×6 矩阵），行因子 x1 取 1~4（每个重复 6 次）、列因子 x2 按 [1,1,2,2,3,3] 循环 4 次；用带交互项的模型 `y~C(x1)*C(x2)` 做双因素方差分析并输出方差表（源程序 ex9_21.py）。
    """)


@app.cell
def _(np, pd, sm):
    a_9 = pd.read_csv(
        "data/two_way_anova_interaction_data.csv", header=None, dtype=float
    ).to_numpy()
    x1_2 = np.repeat(np.arange(1, 5), 6)
    x2_2 = np.tile([1, 1, 2, 2, 3, 3], 4)
    data_4 = {"x1": x1_2, "x2": x2_2, "y": a_9.flatten()}
    m_3 = sm.formula.ols("y~C(x1)*C(x2)", data_4).fit()
    s_5 = sm.stats.anova_lm(m_3)
    print(s_5)


if __name__ == "__main__":
    app.run()

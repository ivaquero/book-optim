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

    本例演示聚类与判别分析：系统聚类（`scipy.cluster.hierarchy`：`linkage`/`dendrogram`/`fcluster`，含马氏距离法）、K 均值聚类（`sklearn.cluster.KMeans`）、用轮廓系数与肘部法则选 K、判别分析（马氏距离判别、`sklearn` 的 `LinearDiscriminantAnalysis` 及交叉验证）。矩阵求逆用 `numpy.linalg.inv`；9.3 中读取用户输入的类数用 `int(input(...))` 安全解析为整数（替代 `eval`）。
    """)


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy.cluster.hierarchy as sch
    from numpy.linalg import inv
    from sklearn.cluster import KMeans
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import cross_val_score

    return (KMeans, LDA, cross_val_score, inv, np, pd, plt, sch, silhouette_score)


@app.cell
def _(plt):
    plt.rc("font", size=16)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.1  系统聚类谱系图（原始数据）

    将一维数据 $\{2,3,3.5,7,9\}$ 转为列向量，用 `sch.linkage` 做系统聚类，并以 $\omega_1..\omega_5$ 为标签绘制谱系图（dendrogram）（源程序 ex11_1_1.py）。
    """)


@app.cell
def _(np, plt, sch):
    a = np.array([[2, 3, 3.5, 7, 9]]).T
    c = sch.linkage(a)
    s = ["$\\omega_" + str(i + 1) + "$" for i in range(5)]
    sch.dendrogram(c, labels=s)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.1  系统聚类谱系图（距离向量输入）

    改为直接由数据两两绝对差 `d` 构成 condensed 距离向量，再用 `sch.linkage(d)` 聚类，并以 $\omega_1..\omega_n$ 为标签绘制谱系图，作为与列向量输入方式的等价对照（源程序 ex11_1_2.py）。
    """)


@app.cell
def _(plt, sch):
    a_2 = [2, 3, 3.5, 7, 9]
    n = len(a_2)
    d = [abs(a_2[i] - a_2[j]) for i in range(n - 1) for j in range(i + 1, n)]
    c_2 = sch.linkage(d)
    s_2 = ["$\\omega_" + str(i + 1) + "$" for i in range(n)]
    sch.dendrogram(c_2, labels=s_2)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.2  标准化后的系统聚类

    读取 `data/clustering_indicator_samples.csv`，对每一列做 0-1 标准化 `(a - a.min(axis=0)) / (a.max(axis=0) - a.min(axis=0))` 以消除量纲差异，再调用 `sch.linkage` 聚类，并以 $\omega_1..\omega_n$ 为标签绘制谱系图（源程序 ex11_2.py）。
    """)


@app.cell
def _(np, pd, plt, sch):
    a_3 = pd.read_csv(
        "data/clustering_indicator_samples.csv", header=None, dtype=float
    ).to_numpy()
    n_2 = a_3.shape[0]
    b = (a_3 - a_3.min(axis=0)) / (a_3.max(axis=0) - a_3.min(axis=0))
    z = sch.linkage(b)
    s_3 = ["$\\omega_" + str(i + 1) + "$" for i in range(n_2)]
    sch.dendrogram(z, labels=s_3)
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.3  马氏距离系统聚类与类数选择

    对 $\{2,3,3.5,7,9\}$ 用 `sch.linkage(a, 'complete', 'mahalanobis')`（最长距离法 + 马氏距离）聚类并绘制谱系图；随后由键盘输入类数 n0（用 `int(input(...))` 把键入的整数类数安全解析（替代不安全的 `eval`）），再用 `sch.fcluster(c, t=n0, criterion='maxclust')` 按最大类数切割，打印各样本的聚类结果（源程序 ex11_3.py）。
    """)


@app.cell
def _(np, plt, sch):
    a_4 = np.array([[2, 3, 3.5, 7, 9]]).T
    n_3 = len(a_4)
    c_3 = sch.linkage(a_4, "complete", "mahalanobis")
    s_4 = ["$\\omega_" + str(i + 1) + "$" for i in range(n_3)]
    sch.dendrogram(c_3, labels=s_4)
    plt.show()
    n0 = 3  # 静态构建时使用固定示例值，避免 input() 阻塞
    cluster = sch.fcluster(c_3, t=n0, criterion="maxclust")
    print("聚类的结果为：", cluster)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.4  K 均值聚类（二维点集）

    对二维点集 $\{(1,3),(1.5,3.2),(1.3,2.8),(3,1)\}$ 用 `KMeans(2).fit(a)` 构建并求解 2 类聚类模型，提取各样本的聚类标签 `labels_` 与聚类中心 `cluster_centers_`（每一行是一个聚类中心）并打印（源程序 ex11_4.py）。
    """)


@app.cell
def _(KMeans, np):
    a_5 = np.array([[1, 3], [1.5, 3.2], [1.3, 2.8], [3, 1]])
    md_2 = KMeans(2).fit(a_5)
    labels_2 = md_2.labels_
    centers = md_2.cluster_centers_
    print(labels_2, "\n-----------\n", centers)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.5  K 均值聚类（一维数据）

    将一维数据 $\{2,3,3.5,7,9\}$ 转为列向量后用 `KMeans(2).fit(a)` 构造并求解 2 类聚类，打印聚类标签与聚类中心（每行一个中心），与 9.1 的系统聚类结果相互对照（源程序 ex11_5.py）。
    """)


@app.cell
def _(KMeans, np):
    a_6 = np.array([[2, 3, 3.5, 7, 9]]).T
    md_3 = KMeans(2).fit(a_6)
    labels_3 = md_3.labels_
    centers_2 = md_3.cluster_centers_
    print(labels_3, "\n-----------\n", centers_2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.6  肘部法则（SSE 随类数 K 变化）

    读取并标准化 `data/clustering_indicator_samples.csv`，对类数 $K=1..\ n$ 依次做 `KMeans(K).fit(b)`，记录每个模型的惯性（组内平方和 `inertia_`）到 SSE，再绘制 SSE-K 折线，用“肘部”位置判断合适的聚类数（源程序 ex11_6.py）。
    """)


@app.cell
def _(KMeans, np, pd, plt):
    a_7 = pd.read_csv(
        "data/clustering_indicator_samples.csv", header=None, dtype=float
    ).to_numpy()
    b_2 = (a_7 - a_7.min(axis=0)) / (a_7.max(axis=0) - a_7.min(axis=0))
    SSE = []
    K = range(1, len(a_7) + 1)
    for i_2 in K:
        md_4 = KMeans(i_2).fit(b_2)
        SSE.append(md_4.inertia_)
    _fig, ax = plt.subplots()
    ax.plot(K, SSE, "*-")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.7  轮廓系数选择类数

    标准化 `data/clustering_indicator_samples.csv` 后，对 $K=2..n-1$ 依次做 KMeans 并取标签，计算每个 K 的轮廓系数 `silhouette_score(b, labels)`，绘制轮廓系数-K 折线，取轮廓系数最大者为最佳聚类数（源程序 ex11_7.py）。
    """)


@app.cell
def _(KMeans, np, pd, plt, silhouette_score):
    a_8 = pd.read_csv(
        "data/clustering_indicator_samples.csv", header=None, dtype=float
    ).to_numpy()
    b_3 = (a_8 - a_8.min(axis=0)) / (a_8.max(axis=0) - a_8.min(axis=0))
    S = []
    K_2 = range(2, len(a_8))
    for i_3 in K_2:
        md_5 = KMeans(i_3).fit(b_3)
        labels_4 = md_5.labels_
        S.append(silhouette_score(b_3, labels_4))
    _fig, ax_2 = plt.subplots()
    ax_2.plot(K_2, S, "*-")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.8  按相关系数做变量聚类

    读取 `data/variable_correlation_matrix.csv` 的（相关系数）矩阵并转置，用 `np.triu(b, k=1)` 取对角线上方元素 $r$，以距离 $d=1-|r|$ 做最长距离法系统聚类 `sch.linkage(d,'complete')`，并以 `range(1,15)` 作为变量标签绘制谱系图，实现变量聚类（源程序 ex11_8.py）。
    """)


@app.cell
def _(np, pd, plt, sch):
    a_9 = pd.read_csv("data/variable_correlation_matrix.csv", header=None)
    b_4 = a_9.values.T
    b_4 = np.triu(b_4, k=1)
    r = b_4[np.nonzero(b_4)]
    d_2 = 1 - abs(r)
    z_2 = sch.linkage(d_2, "complete")
    sch.dendrogram(z_2, labels=range(1, 15))
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.10  马氏距离判别分析

    读取 `data/discriminant_mahalanobis_samples.csv`：前段为已知样本观测 $x_0$ 及其真实类别 $y_0$，末两行为待判样本 $x$（均转为 float）。以前 10 个已知样本为第 1 类、其余为第 2 类，分别求均值 mu1/mu2 与协方差阵 s1/s2；对待判样本与已知样本各计算到两类的马氏距离 $d=\sqrt{(x-\mu)^T s^{-1}(x-\mu)}$，按 `argmin+1` 取最近类判类。打印待判样本分类与已知样本回判结果，并计算已知样本的误判率 rate（真实类别与回判类别之差的比例）（源程序 ex11_10.py）。
    """)


@app.cell
def _(inv, np, pd):
    a_10 = pd.read_csv("data/discriminant_mahalanobis_samples.csv", header=None)
    b_5 = a_10.values
    x0 = b_5[:-2, :-1].astype(float)
    y0 = b_5[:-2, -1].astype(float)
    x = b_5[-2:, :-1].astype(float)
    A1 = x0[:10, :]
    A2 = x0[10:16, :]
    mu1 = A1.mean(axis=0)
    mu2 = A2.mean(axis=0)
    s1 = np.cov(A1.T, ddof=1)
    s2 = np.cov(A2.T, ddof=1)
    D = []
    for i_4 in x:
        d1 = np.sqrt((i_4 - mu1) @ inv(s1) @ (i_4 - mu1))
        d2 = np.sqrt((i_4 - mu2) @ inv(s2) @ (i_4 - mu2))
        D.append([d1, d2])
    ind = np.argmin(D, axis=1) + 1
    check = []
    for i_4 in x0:
        d1 = np.sqrt((i_4 - mu1) @ inv(s1) @ (i_4 - mu1))
        d2 = np.sqrt((i_4 - mu2) @ inv(s2) @ (i_4 - mu2))
        check.append([d1, d2])
    ind2 = np.argmin(check, axis=1) + 1
    _rate = (y0 - ind2).sum() / len(y0)
    print("待判样本的分类：", ind)
    print("已知样本的检验：", ind2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.11  两总体线性判别（Fisher/LDA）

    读取 `data/fisher_discriminant_samples.csv`：前 5 行为 A 类、次 5 行为 B 类已知样本，其余为待判样本 x。计算合并协方差阵 $V$（`np.cov(ddof=1)`）及其逆阵 $V^{-1}$，直接构造判别函数 $w(x)=k^Tx+b$，其中系数向量 $k=V^{-1}(\mu_1-\mu_2)$、常数项 $b=-\tfrac12(\mu_1+\mu_2)^TV^{-1}(\mu_1-\mu_2)$；由判别值 val 的正负判类。再用 `sklearn` 的 `LDA` 库函数拟合并取出 coef_、intercept_，验证其与手算 k、b 成同一比例 c（即两法等价），打印两法判别结果、k/b、k2/b2、c 及已知样本误判率（源程序 ex11_11.py）。
    """)


@app.cell
def _(LDA, inv, np, pd):
    a_11 = pd.read_csv(
        "data/fisher_discriminant_samples.csv", header=None, dtype=float
    ).to_numpy()
    a1 = a_11[:5, :]
    a2 = a_11[5:10, :]
    x_2 = a_11[10:, :]
    V = np.cov(a_11[:10, :].T, ddof=1)
    VI = inv(V)
    mu1_2 = a1.mean(axis=0)
    mu2_2 = a2.mean(axis=0)
    k = VI @ (mu1_2 - mu2_2)
    b_6 = -(mu1_2 + mu2_2) @ VI @ (mu1_2 - mu2_2) / 2
    val = x_2 @ k + b_6
    print("判别函数的值：", val)
    d_3 = {0: "B", 1: "A"}
    print("直接计算结果：", [d_3[e > 0] for e in val])
    y0_2 = np.hstack([np.ones(5), np.zeros(5)])
    md_6 = LDA().fit(a_11[:10, :], y0_2)
    k2 = md_6.coef_
    b2 = md_6.intercept_
    c_4 = b2 / b_6
    _check = k * c_4
    val2 = md_6.predict(x_2)
    print("库函数结果：  ", [d_3[e] for e in val2])
    print("k=", k, ",b=", b_6)
    print("k2=", k2, ",b2=", b2)
    print("比例 c=", c_4)
    print("已知样本误判率为：", 1 - md_6.score(a_11[:10, :], y0_2))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9.12  判别分析的交叉验证

    读取 `data/discriminant_mahalanobis_samples.csv` 已知样本的特征 $x_0$ 与类别 $y_0$，用 `sklearn` 的 `LinearDiscriminantAnalysis` 配合 `cross_val_score(md, x0, y0, cv=2)` 做 2 折交叉验证，输出各折的准确率以评估判别模型的泛化能力（源程序 ex11_12.py）。
    """)


@app.cell
def _(LDA, cross_val_score, pd):
    a_12 = pd.read_csv("data/discriminant_mahalanobis_samples.csv", header=None)
    b_7 = a_12.values
    x0_2 = b_7[:-2, :-1].astype(float)
    y0_3 = b_7[:-2, -1].astype(float)
    md_7 = LDA()
    print(cross_val_score(md_7, x0_2, y0_3, cv=2))


if __name__ == "__main__":
    app.run()

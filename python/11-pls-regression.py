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

    本例演示偏最小二乘（PLS）回归：读取原始数据矩阵、用 `zscore` 标准化、以交叉验证均方误差选择成分个数，再输出成分得分、载荷以及标准化/原始尺度的回归系数。依赖 `scipy.stats.zscore` 与 `sklearn` 的 `PLSRegression`、`cross_val_predict`、`mean_squared_error`。
    """)
    return


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import zscore
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import cross_val_predict

    return (
        PLSRegression,
        cross_val_predict,
        mean_squared_error,
        np,
        plt,
        zscore,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 全局绘图配置

    设置全局 `plt.rc`：中文字体 SimHei、字号 15、关闭坐标轴负号的 Unicode 显示，保证后续回归系数柱状图与“预测—观测”散点图的中文标签正常显示。
    """)
    return


@app.cell
def _(plt):
    plt.rc("font", family=["SimHei", "Noto Sans CJK SC", "DejaVu Sans"])
    plt.rc("axes", unicode_minus=False)
    plt.rc("font", size=15)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11.1  偏最小二乘回归的成分数选择与回归系数

    读取 `data/13_1.txt`，先求均值 `mu`、标准差 `s`，再用 `zscore` 标准化得 `d`，前三列为自变量 $X$、后三列为因变量 $Y$。对成分数 $1\sim n$ 逐一做交叉验证计算均方误差 `rmse`，取其最小值给出建议成分数（源程序 ex13_1.py）。随后拟合两成分 PLS 模型 `md`，输出 $X/Y$ 的成分得分 `xd/yd`、用 `pinv` 求得的自变量与因变量成分系数 `zx/zy`、主成分载荷 `xzh/yzh` 及标准化回归系数 `beta2`（保留 4 位）；再按均值/标准差把标准化系数换算成原始尺度的回归系数矩阵 `beta3`（首行为截距项），构造设计矩阵 `aa` 求出预测值 `yh`。最后绘制一幅按三个成分分组的回归系数柱状图（横轴标注“单杠/弯曲/跳高”），并用三幅子图分别给出各因变量的“预测—观测”散点及 $y=x$ 对角参照线。
    """)
    return


@app.cell
def _(PLSRegression, cross_val_predict, mean_squared_error, np, plt, zscore):
    _d0 = np.loadtxt('data/13_1.txt')
    N = _d0.shape[0]
    _mu = _d0.mean(axis=0)
    _s = _d0.std(axis=0, ddof=1)
    _d = zscore(_d0, ddof=1)
    _a = _d[:, :3]
    _b = _d[:, 3:]
    _n = _a.shape[1]
    _m = _b.shape[1]
    rmse = []
    for _i in range(1, _n + 1):
        _pls = PLSRegression(_i)
        _y_cv = cross_val_predict(_pls, _a, _b)
        rmse.append(mean_squared_error(_b, _y_cv))
    _nmin = np.argmin(rmse)
    print('均方误差：\n', rmse)
    print('建议的成分个数: ', _nmin + 1)
    _md = PLSRegression(2).fit(_a, _b)
    xd = _md.x_scores_
    yd = _md.y_scores_
    zx = np.linalg.pinv(_a) @ xd
    print('自变量的成分系数 (列）：\n', zx)
    zy = np.linalg.pinv(_b) @ yd
    print('因变量的成分系数 (列)：\n', zy)
    xzh = _md.x_loadings_
    yzh = _md.y_loadings_
    print('x 主成分回归 (行)：\n', xzh)
    print('\n------')
    print('y 主成分回归 (行)：\n', yzh)
    print('\n------')
    beta2 = _md.coef_
    print('（标准化）y 关于 x 回归系数 (列)：\n', np.round(beta2, 4))
    beta3 = np.zeros((_n + 1, _m))
    beta3[0, :] = _mu[_n:] - _mu[:_n] / _s[:_n] @ beta2 * _s[_n:]
    for _i in range(_m):
        beta3[1:, _i] = _s[_n + _i] / _s[:_n] * beta2[:, _i]
    print('(原始数据)y 关于 x 回归系数 (列):\n', beta3)
    aa = np.hstack([np.ones((N, 1)), _d0[:, :_n]])
    yh = aa @ beta3
    x0 = np.arange(1, 4)
    fig, ax = plt.subplots()
    ax.bar(x0, beta2[0, :], 0.1)
    ax.bar(x0 + 0.1, beta2[1, :], 0.1)
    ax.bar(x0 + 0.2, beta2[2, :], 0.1)
    ax.set_xticks(x0 + 0.1, labels=['单杠', '弯曲', '跳高'])
    _b0 = _d0[:, 3:]
    mb = np.max(_b0, axis=0)
    fig2, (ax2, ax3, ax4) = plt.subplots(1, 3)
    ax2.plot(yh[:, 0], _d0[:, 3], 'o', [0, mb[0]], [0, mb[0]])
    ax2.set(xlabel='预测数据', ylabel='观测数据')
    ax3.plot(yh[:, 1], _d0[:, 4], '*', [0, mb[1]], [0, mb[1]])
    ax3.set(xlabel='预测数据', ylabel='观测数据')
    ax4.plot(yh[:, 2], _d0[:, 5], 'p', [0, mb[2]], [0, mb[2]])
    ax4.set(xlabel='预测数据', ylabel='观测数据')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11.2  偏最小二乘回归系数（标准化与原始尺度）

    读取 `data/13_2.txt`，求均值、标准差并用 `zscore` 标准化；前七列为自变量、其后为因变量。用交叉验证均方误差在 $1\sim n$ 个成分中选择并给出建议成分数（源程序 ex13_2.py）。拟合两成分 PLS 后输出标准化数据的回归系数 `coef_`，并按均值/标准差换算为原始尺度的回归系数 `b0`（首行为截距项）。
    """)
    return


@app.cell
def _(PLSRegression, cross_val_predict, mean_squared_error, np, zscore):
    _d0 = np.loadtxt('data/13_2.txt')
    _mu = _d0.mean(axis=0)
    _s = _d0.std(axis=0, ddof=1)
    _d = zscore(_d0, ddof=1)
    _a = _d[:, :7]
    _b = _d[:, 7:]
    _n = _a.shape[1]
    _m = _b.shape[1]
    mse = []
    for _i in range(1, _n + 1):
        _pls = PLSRegression(_i)
        _y_cv = cross_val_predict(_pls, _a, _b)
        mse.append(mean_squared_error(_b, _y_cv))
    _nmin = np.argmin(mse)
    print('均方误差：\n', mse)
    print('建议的成分个数: ', _nmin + 1)
    _md = PLSRegression(2).fit(_a, _b)
    # sklearn 1.10 的 coef_ 形状为 (目标数, 特征数)；换算回原始尺度需要 (特征数, 目标数)。
    _b = _md.coef_.T
    print('标准化数据的回归系数 (列)：\n', _b)
    _b0 = np.zeros((_n + 1, _m))
    _b0[0, :] = _mu[_n:] - _mu[:_n] / _s[:_n] @ _b * _s[_n:]
    for _i in range(_m):
        _b0[1:, _i] = _s[_n + _i] / _s[:_n] * _b[:, _i]
    print('(原始数据)y 关于 x 回归系数 (列):\n', _b0)
    return


if __name__ == "__main__":
    app.run()

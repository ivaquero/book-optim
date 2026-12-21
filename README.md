# 数学建模与网络科学

本仓库将原先的 Jupyter notebook 与 Typst 章节统一迁移为 [marimo](https://marimo.io/) notebook，并用 [marimo-book](https://marimobook.org/) 构建为可搜索的静态书籍。

## 内容结构

- **优化方法**：线性代数、线性与整数规划、非线性规划、网络优化。
- **网络科学专题**：随机图与全网分析、节点分析与群分析（由四个 Typst 章节整合为两篇）。
- **数据与统计建模**：插值拟合、微分方程、概率统计、回归、聚类与判别、降维、偏最小二乘、综合评价、神经网络、博弈论、数值方法。

## 快速开始

```bash
uv sync                       # 安装依赖
uv run marimo edit python/01-linear.py   # 交互式运行某一章
uv run marimo-book serve      # 本地预览（http://127.0.0.1:8000/）
uv run marimo-book build      # 构建静态站点到 _site/
```

书籍目录与主题配置见 `book.yml`；所有章节 notebook 位于 `python/`，数据与图片分别位于 `data/` 与 `images/`。

## 全局绘图配置

各 notebook 在依赖导入后均以一段 `plt.rc` 代码设置 Matplotlib 全局绘图参数，正文中不再单列“全局绘图配置”小节。中文字体不硬编码单一字族，而是从本机已安装字体中按优先级筛选，避免缺失字族触发 `findfont` 警告：

```python
from matplotlib import font_manager

installed_fonts = {f.name for f in font_manager.fontManager.ttflist}
cjk_fonts = ["SimHei", "Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei"]
plt.rc("font", family=[f for f in cjk_fonts if f in installed_fonts] or ["DejaVu Sans"])
```

- 字体命中顺序：Windows 通常为 `SimHei`，预装 `fonts-noto-cjk` 的 Ubuntu 为 `Noto Sans CJK SC`，均缺失时退回 `DejaVu Sans`。
- 字号：`01` 为 13；`02`、`11`、`13`、`15` 为 15；`04`、`07`、`08`、`09` 为 16；`05` 由 15 调至 16；`06` 由 18 依次调至 15。
- 公式统一使用 Matplotlib 内置 mathtext（`text.usetex=False`）；`05`、`07`、`11` 关闭 `axes.unicode_minus` 以正常显示负号。

## 构建说明

- 在 Windows 上构建时需设置 `MPLBACKEND=Agg`，以使用无界面 Matplotlib 后端。
- `marimo-book` 的导出 runner 在 Windows 上存在事件循环死锁，当前虚拟环境中已改用 marimo 的 `asyncio_run`；重建虚拟环境后需重新应用该补丁。
- `scikit-learn` 固定为 `1.7.x`，以兼容 `factor_analyzer 0.5.1` 的 `check_array` 参数；无需再手动修改 site-packages。
- CI 使用 Ubuntu 并预装 `fonts-noto-cjk`；中文字体的运行时选取方式见上文“全局绘图配置”。
- 静态页面中的代码与输出在构建时预先计算；每页提供 `.py` 源文件下载按钮，便于本地交互修改。

## CI 发布

`.github/workflows/deploy-pages.yml` 在 `master` 分支推送或手动触发时自动执行 `uv sync --frozen` 与 `marimo-book build --clean`，并把 `_site/` 发布到 GitHub Pages。发布地址为 `https://ivaquero.github.io/book-optim/`。

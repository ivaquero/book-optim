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

## 构建说明

- 在 Windows 上构建时需设置 `MPLBACKEND=Agg`，以使用无界面 Matplotlib 后端。
- `marimo-book` 的导出 runner 在 Windows 上存在事件循环死锁，当前虚拟环境中已改用 marimo 的 `asyncio_run`；重建虚拟环境后需重新应用该补丁。
- `scikit-learn` 固定为 `1.7.x`，以兼容 `factor_analyzer 0.5.1` 的 `check_array` 参数；无需再手动修改 site-packages。
- CI 使用 Ubuntu 并预装 `fonts-noto-cjk`，Matplotlib 字体回退顺序为 SimHei → Noto Sans CJK SC → DejaVu Sans。
- 静态页面中的代码与输出在构建时预先计算；每页提供 `.py` 源文件下载按钮，便于本地交互修改。

## CI 发布

`.github/workflows/deploy-pages.yml` 在 `master` 分支推送或手动触发时自动执行 `uv sync --frozen` 与 `marimo-book build --clean`，并把 `_site/` 发布到 GitHub Pages。发布地址为 `https://ivaquero.github.io/book-optim/`。

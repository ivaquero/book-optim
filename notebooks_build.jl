cd(@__DIR__)

import Pkg

Pkg.activate(joinpath(@__DIR__))
Pkg.instantiate()

import PlutoSliderServer

const ROOT = @__DIR__
const INPUT_DIR = joinpath(ROOT, "notebooks")
const OUTPUT_DIR = joinpath(ROOT, "_site")
const CACHE_DIR = joinpath(ROOT, "_cache")

isdir(OUTPUT_DIR) && rm(OUTPUT_DIR; recursive=true, force=true)
mkpath(OUTPUT_DIR)
mkpath(CACHE_DIR)

# 章节标题与简介（与 notebooks/ 下的文件名一一对应）
const CHAPTER_INFO = Dict(
    "01-linear" => ("线性规划", "JuMP + HiGHS 求解线性与整数规划，含矩阵运算与灵敏度分析。"),
    "02-linear-programming" => ("线性规划专题", "多变量线性规划建模、收益—风险曲线与对偶分析。"),
    "03-nonlinear-programming" => ("非线性规划", "二次规划、均值—方差模型、L1 最小化与选址—运输问题。"),
    "04-network-optimization" => ("网络优化", "最短路、最小生成树、最大流、图着色与 TSP 等图优化实例。"),
    "05-interpolation-fitting" => ("插值与拟合", "一维/二维插值、样条积分、最小二乘与带约束拟合。"),
    "06-differential-equations" => ("微分方程", "RK45 数值积分、参数拟合与微分方程建模实例。"),
    "07-probability-statistics" => ("概率统计", "分布计算、假设检验、方差分析与描述性统计。"),
    "08-regression-analysis" => ("回归分析", "一元/多元线性回归、逐步回归、Logistic/Probit 与野值诊断。"),
    "09-clustering-discrimination" => ("聚类与判别", "系统聚类、K 均值、轮廓系数选 K 与判别分析。"),
    "10-dimensionality-reduction" => ("降维与因子分析", "PCA、因子提取、varimax 旋转与因子得分评价。"),
    "11-pls-regression" => ("偏最小二乘回归", "NIPALS 算法实现 PLS 回归与交叉验证选成分。"),
    "12-comprehensive-evaluation" => ("综合评价", "TOPSIS、灰色关联、熵权、秩和比与 DEA 数据包络分析。"),
    "13-neural-networks" => ("神经网络", "灰色预测 GM(1,1)、马尔可夫链与神经网络/感知器建模。"),
    "14-game-theory" => ("博弈论", "矩阵对策均衡、线性规划求解与连续对策混合平衡。"),
    "15-numerical-methods" => ("数值方法", "Poisson 方程五点差分格式与反应—扩散方程隐式推进。"),
    "16-random-graphs" => ("随机图", "Erdős–Rényi、Watts–Strogatz 与 Barabási–Albert 模型的生成、度分布、连通性与路径长度实验。"),
    "17-network-analysis" => ("网络分析", "节点中心度、PageRank、群分析、三元体、块模型、模块性与全网指标的可视化。"),
)

const PLUTO_HEAD_EXTRA = """
<style>
.book-home-link{position:fixed;right:14px;bottom:14px;z-index:99999;display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:999px;background:rgba(255,255,255,.92);color:#1f2328;border:1px solid #d8dee4;box-shadow:0 2px 10px rgba(0,0,0,.12);font:600 13px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;text-decoration:none}
.book-home-link:hover{border-color:#0b6bcb;color:#0b6bcb}
@media (prefers-color-scheme: dark){.book-home-link{background:rgba(22,27,34,.92);color:#e6edf3;border-color:#30363d}}
</style>
"""

const NOTEBOOK_BACK_LINK = """<a class="book-home-link" href="../" title="返回目录">← 目录</a>"""

html_escape(s) = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;")

function build_notebooks()
    exported = String[]
    for f in sort(readdir(INPUT_DIR))
        endswith(f, ".jl") || continue
        slug = splitext(f)[1]
        out_dir = mkpath(joinpath(OUTPUT_DIR, slug))
        PlutoSliderServer.export_notebook(
            joinpath(INPUT_DIR, f);
            Export_create_index = false,
            Export_cache_dir = CACHE_DIR,
            Export_output_dir = out_dir,
            Export_baked_state = false,
            Export_baked_notebookfile = false,
        )
        # export_notebook 输出 <slug>.html / .jl / .plutostate，统一改为 index.html
        src_html = joinpath(out_dir, slug * ".html")
        dst_html = joinpath(out_dir, "index.html")
        if isfile(src_html)
            html = read(src_html, String)
            title, _ = get(CHAPTER_INFO, slug, (slug, ""))
            meta = "<title>$(html_escape(title)) · 优化理论入门</title>\n$(PLUTO_HEAD_EXTRA)"
            html = replace(html, "</head>" => meta * "</head>"; count = 1)
            html = replace(html, "</body>" => NOTEBOOK_BACK_LINK * "\n</body>"; count = 1)
            write(dst_html, html)
            rm(src_html)
        end
        push!(exported, slug)
    end
    return exported
end

const SITE_CSS = """
:root{color-scheme:light dark;--bg:#f6f8fa;--card:#ffffff;--text:#1f2328;--muted:#59636e;--border:#d8dee4;--accent:#0b6bcb;--shadow:0 1px 2px rgba(31,35,40,.06),0 8px 24px rgba(31,35,40,.07)}
@media (prefers-color-scheme: dark){:root{--bg:#0d1117;--card:#161b22;--text:#e6edf3;--muted:#8b949e;--border:#30363d;--accent:#58a6ff;--shadow:0 1px 2px rgba(0,0,0,.4)}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans SC","Microsoft YaHei",sans-serif;line-height:1.65}
.wrap{max-width:1120px;margin:0 auto;padding:56px 24px 64px}
header h1{margin:0 0 8px;font-size:clamp(1.9rem,4vw,2.6rem);letter-spacing:.01em}
header p{margin:0;color:var(--muted);font-size:1.02rem}
header{padding-bottom:28px;border-bottom:1px solid var(--border);margin-bottom:32px}
.lead{display:flex;flex-wrap:wrap;gap:10px;margin-top:16px}
.tag{display:inline-flex;align-items:center;padding:3px 10px;border-radius:999px;border:1px solid var(--border);font-size:.82rem;color:var(--muted);background:var(--card)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(272px,1fr));gap:16px}
.card{display:flex;flex-direction:column;gap:6px;padding:18px 20px 16px;background:var(--card);border:1px solid var(--border);border-radius:12px;text-decoration:none;color:inherit;box-shadow:var(--shadow);transition:transform .15s ease,border-color .15s ease}
.card:hover,.card:focus-visible{transform:translateY(-2px);border-color:var(--accent);outline:none}
.card .num{font-size:.78rem;font-weight:700;letter-spacing:.1em;color:var(--accent)}
.card h2{margin:0;font-size:1.12rem}
.card p{margin:2px 0 0;font-size:.9rem;color:var(--muted)}
footer{margin-top:44px;padding-top:18px;border-top:1px solid var(--border);color:var(--muted);font-size:.86rem}
footer a{color:var(--accent);text-decoration:none}
footer a:hover{text-decoration:underline}
"""

function build_index(slugs)
    cards = String[]
    for slug in slugs
        title, desc = get(CHAPTER_INFO, slug, (slug, ""))
        num = first(split(slug, '-'))
        push!(cards, """
<a class="card" href="./$(slug)/">
  <span class="num">CHAPTER $(num)</span>
  <h2>$(html_escape(title))</h2>
  <p>$(html_escape(desc))</p>
</a>""")
    end
    body = join(cards, "\n")
    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>优化理论入门 · 交互式笔记本</title>
<style>
$(SITE_CSS)
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>优化理论入门</h1>
  <p>《优化理论入门》配套 Pluto.jl 交互式笔记本 —— 共 $(length(slugs)) 章，覆盖线性与非线性规划、网络优化、插值拟合、微分方程、概率统计、回归分析、聚类判别、降维、综合评价、神经网络、博弈论与数值方法。</p>
  <div class="lead">
    <span class="tag">Pluto.jl 静态导出</span>
    <span class="tag">中文</span>
    <span class="tag">$(length(slugs)) 个笔记本</span>
  </div>
</header>
<main class="grid">
$(body)
</main>
<footer>
  源码与数据：<a href="https://github.com/ivaquero/book-optim" target="_blank" rel="noopener">github.com/ivaquero/book-optim</a> · 基于 Pluto.jl 构建
</footer>
</div>
</body>
</html>
"""
    write(joinpath(OUTPUT_DIR, "index.html"), html)
    write(joinpath(OUTPUT_DIR, ".nojekyll"), "")
end

const slugs = build_notebooks()
build_index(slugs)

println("Notebook site generated in ", OUTPUT_DIR, " (", length(slugs), " notebooks)")

"""Graph and network charts (Erdos-Renyi, ring lattice, Watts-Strogatz, BFS/Dijkstra, clustering)."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.figure import Figure

try:
    from ._registry import chart
    from ._style import set_style
except ImportError:  # standalone use without the chart framework

    def chart(_name):
        return lambda fn: fn

    def set_style():
        pass


# ---------------------------------------------------------------- helpers --


def make_ring_lattice(n, k):
    """Build a ring lattice with ``n`` nodes and degree ``k`` (``k`` even)."""
    return nx.circulant_graph(n, range(1, k // 2 + 1))


def make_watts_strogatz(n, k, p, rng):
    """Watts-Strogatz graph: ring lattice, then rewire edges with probability ``p``."""
    return nx.watts_strogatz_graph(n, k, p, seed=rng)


def characteristic_path_length(g):
    """Mean shortest-path length over all ordered node pairs."""
    return float(
        np.mean(
            [
                d
                for _, dist in nx.all_pairs_shortest_path_length(g)
                for d in dist.values()
            ]
        )
    )


def node_clustering(g, u):
    """Fraction of node ``u``'s neighbour pairs that are themselves connected."""
    k = g.degree(u)
    if k < 2:
        return np.nan
    return nx.triangles(g, u) / math.comb(k, 2)


def clustering_coefficient(g):
    """Average node clustering coefficient over the whole graph."""
    return float(np.nanmean([node_clustering(g, u) for u in g]))


def reachable_nodes(g, start, directed=False):
    """Set of nodes reachable from ``start`` (following successors if directed)."""
    if directed:
        return nx.descendants(g, start) | {start}
    return nx.node_connected_component(g, start)


def prob_connected(n, p, iters, rng):
    """Fraction of ``iters`` fresh G(n, p) draws that are connected."""
    hits = sum(nx.is_connected(make_random_graph(n, p, rng)) for _ in range(iters))
    return hits / iters


def make_random_graph(n, p, rng):
    """Erdős–Rényi G(n, p): ``n`` nodes, every edge present with prob ``p``."""
    return nx.gnp_random_graph(n, p, seed=rng)


def sample_path_lengths(g, rng, trials=1000):
    """Shortest-path lengths for ``trials`` random ordered node pairs."""
    nodes = list(g)
    if len(nodes) < 2:
        return []
    dist = dict(nx.all_pairs_shortest_path_length(g))
    pairs = rng.choice(len(nodes), size=(trials, 2))
    return [
        dist[nodes[u]][nodes[v]]
        for u, v in pairs
        if u != v and nodes[v] in dist[nodes[u]]
    ]


def estimate_path_length(g, rng, trials=1000):
    """Mean of :func:`sample_path_lengths` -- a cheap characteristic path length."""
    lengths = sample_path_lengths(g, rng, trials)
    return float(np.mean(lengths)) if lengths else np.nan


def make_m_graph(n, m, rng):
    """Erdős–Rényi G(n, m): ``n`` nodes and exactly ``m`` random edges."""
    return nx.gnm_random_graph(n, m, seed=rng)


def make_complete_digraph(n):
    """Directed graph with an arc between every distinct ordered pair."""
    return nx.complete_graph(n, create_using=nx.DiGraph)


def _run_experiment(ps, n, k, iters, rng):
    res = []
    for p in ps:
        trials = []
        for _ in range(iters):
            ws = make_watts_strogatz(n, k, p, rng)
            trials.append((characteristic_path_length(ws), clustering_coefficient(ws)))
        res.append(np.mean(trials, axis=0))
    return np.array(res)


def make_regular_graph(n, k):
    """Build a ``k``-regular graph on ``n`` nodes (ring neighbours + opposites)."""
    if k % 2 and n % 2:
        msg = "Can not make a regular graph"
        raise ValueError(msg)
    offsets = [*range(1, k // 2 + 1), *([n // 2] if k % 2 else [])]
    return nx.circulant_graph(n, offsets)


# ---------------------------------------------------------------- charts --


@chart("graphs/bfs_reach")
def make_graph_bfs_reach(
    *, n=30, p=0.05, seed=7, start=0, node_size=900, title="BFS Reachable Component"
) -> Figure:
    """Circular layout of ``G(n, p)`` with the reachable component of ``start`` red."""
    set_style()

    rng = np.random.default_rng(seed)
    g = make_random_graph(n, p, rng)
    seen = reachable_nodes(g, start)
    colors = ["tab:red" if v in seen else "0.75" for v in g]

    fig, ax = plt.subplots(figsize=(6, 6))
    pos = nx.circular_layout(g)
    nx.draw_networkx_edges(g, pos, ax=ax, alpha=0.35)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=node_size)
    nx.draw_networkx_labels(g, pos, ax=ax)
    ax.set(title=f"{title} — |reach(start={start})| = {len(seen)}")
    ax.axis("off")
    return fig


@chart("graphs/cluster_size")
def make_graph_cluster_size(
    *, n=60, p=0.04, seed=42, title="Component Size via DFS Reachability"
) -> Figure:
    """Histogram of reachable-component sizes; counts sum to ``n``."""
    set_style()

    rng = np.random.default_rng(seed)
    g = make_random_graph(n, p, rng)
    sizes = [len(reachable_nodes(g, start)) for start in g]
    bins = np.arange(1, n + 2) - 0.5

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(sizes, bins=bins, edgecolor="black")
    ax.set(
        xlabel="reachable-set size (nodes)",
        ylabel="count",
        xlim=(0, n + 1),
        title=title,
    )
    return fig


@chart("graphs/clustering_bars")
def make_graph_clustering_bars(
    *,
    n=15,
    k=4,
    p=0.2,
    seed=42,
    node_color="C1",
    title="Per-Node Clustering Coefficient",
) -> Figure:
    """Bar of ``C(u)`` per node, with graph-mean ``C`` overlaid as an hline."""
    set_style()

    rng = np.random.default_rng(seed)
    g = make_watts_strogatz(n, k, p, rng)
    vals = [node_clustering(g, u) for u in g]
    mean = clustering_coefficient(g)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(n), vals, color=node_color, alpha=0.75, label="per-node")
    ax.axhline(mean, ls="--", color="tab:red", label=rf"$\bar{{C}} = {mean:.3f}$")
    ax.set(
        xlabel="node index", ylabel="clustering coefficient", ylim=(0, 1), title=title
    )
    ax.legend(loc="upper right")
    return fig


@chart("graphs/complete_digraph")
def make_graph_random_d(
    *, n=5, node_color="C2", node_size=1000, title="Complete Directed Graph"
) -> Figure:
    """Circular layout of the complete digraph on ``n`` nodes."""
    set_style()
    g = make_complete_digraph(n)

    fig, ax = plt.subplots(figsize=(6, 6))
    nx.draw_circular(
        g, ax=ax, node_color=node_color, node_size=node_size, with_labels=True
    )
    ax.set(title=title)
    return fig


@chart("graphs/connectivity")
def make_graph_connectivity(
    *,
    n=15,
    iters=200,
    seed=42,
    ps=(0.02, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
    title="P(connected) for G(n, p)",
) -> Figure:
    """Sharp connectivity transition around ``p = ln n / n``."""
    set_style()

    rng = np.random.default_rng(seed)
    probs = [prob_connected(n, p, iters, rng) for p in ps]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ps, probs, "o-", label=f"empirical (n={n}, iters={iters})")
    threshold = float(np.log(n) / n)
    ax.axvline(
        threshold,
        ls="--",
        lw=1,
        color="tab:red",
        label=rf"$p=\ln n/n\approx {threshold:.3f}$",
    )
    ax.set(
        xlabel="edge probability p",
        ylabel="fraction connected",
        ylim=(-0.05, 1.05),
        title=title,
    )
    ax.legend()
    return fig


@chart("graphs/dijkstra")
def make_graph_dijkstra(
    *,
    n=15,
    k=4,
    source=0,
    node_size=900,
    cmap="viridis",
    title="Shortest-Path Levels (Dijkstra)",
) -> Figure:
    """Ring lattice ``G(n, k)`` with nodes coloured by shortest-hop distance."""
    set_style()

    g = make_ring_lattice(n, k)
    dist = dict(nx.single_source_shortest_path_length(g, source))
    colors = np.array([dist.get(v, -1) for v in g], dtype=float)

    fig, ax = plt.subplots(figsize=(6, 6))
    pos = nx.circular_layout(g)
    sc = nx.draw_networkx_nodes(
        g, pos, ax=ax, node_color=colors, node_size=node_size, cmap=cmap
    )
    nx.draw_networkx_edges(g, pos, ax=ax, alpha=0.4)
    nx.draw_networkx_labels(g, pos, ax=ax)
    fig.colorbar(sc, ax=ax, shrink=0.7, label="hops from source")
    ax.set(title=title)
    ax.axis("equal")
    return fig


@chart("graphs/path_matrix")
def make_graph_path_matrix(
    *, n=12, k=4, cmap="magma", title="All-Pairs Shortest-Path Distances"
) -> Figure:
    """Heatmap of the unweighted distance matrix for the ring lattice ``G(n, k)``."""
    set_style()

    g = make_ring_lattice(n, k)
    matrix = nx.floyd_warshall_numpy(g)
    mean = characteristic_path_length(g)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap=cmap)
    ax.set(
        xticks=range(n),
        yticks=range(n),
        xlabel="target v",
        ylabel="source u",
        title=f"{title}\nring lattice G({n},{k}) · mean L = {mean:.2f}",
    )
    fig.colorbar(im, ax=ax, label="hops")
    return fig


@chart("graphs/random_graph")
def make_graph_random(
    *,
    n=10,
    p=0.3,
    seed=42,
    node_color="C3",
    node_size=1000,
    title="Erdős–Rényi G(n, p)",
) -> Figure:
    """Circular layout of an Erdős–Rényi G(n, p) random graph."""
    set_style()

    rng = np.random.default_rng(seed)
    g = make_random_graph(n, p, rng)

    fig, ax = plt.subplots(figsize=(6, 6))
    nx.draw_circular(
        g, ax=ax, node_color=node_color, node_size=node_size, with_labels=True
    )
    ax.set(title=title)
    return fig


@chart("graphs/random_nm")
def make_graph_er(
    *, n=10, m=15, seed=42, node_color="C4", node_size=1000, title="Erdős–Rényi G(n, m)"
) -> Figure:
    """Circular layout of an Erdős–Rényi G(n, m) random graph."""
    set_style()

    rng = np.random.default_rng(seed)
    g = make_m_graph(n, m, rng)

    fig, ax = plt.subplots(figsize=(6, 6))
    nx.draw_circular(
        g, ax=ax, node_color=node_color, node_size=node_size, with_labels=True
    )
    ax.set(title=title)
    return fig


@chart("graphs/regular")
def make_path_regular(
    *, n=10, k=3, node_color="C4", node_size=1000, title="Regular Graph"
) -> Figure:
    """Circular layout of a ``k``-regular graph on ``n`` nodes."""
    set_style()
    g = make_regular_graph(n, k)

    fig, ax = plt.subplots(figsize=(6, 6))
    nx.draw_circular(
        g, ax=ax, node_color=node_color, node_size=node_size, with_labels=True
    )
    ax.set(title=title)
    return fig


@chart("graphs/ring_lattice")
def make_graph_ring_lattice(
    *, n=12, k=4, node_size=900, node_color="C0", title="Ring Lattice G(n, k)"
) -> Figure:
    """Every node joined to its ``k/2`` neighbours on both sides of a ring."""
    set_style()
    g = make_ring_lattice(n, k)

    fig, ax = plt.subplots(figsize=(6, 6))
    pos = nx.circular_layout(g)
    nx.draw_networkx_edges(g, pos, ax=ax, alpha=0.6)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=node_color, node_size=node_size)
    nx.draw_networkx_labels(g, pos, ax=ax)
    ax.set(title=title)
    ax.axis("off")
    return fig


@chart("graphs/ws_experiment")
def make_graph_ws_exp(
    *,
    n=100,
    k=10,
    iters=3,
    ps=(0.0001, 0.001, 0.01, 0.1, 1.0),
    seed=42,
    title="Normalized clustering coefficient and path length",
) -> Figure:
    """Both metrics divided by their ring-lattice value: the small-world window."""
    set_style()

    rng = np.random.default_rng(seed)
    ps = list(ps)

    res = _run_experiment(ps, n, k, iters, rng)
    length = res[:, 0] / res[0, 0]
    coeff = res[:, 1] / res[0, 1]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ps, coeff, "s-", lw=1, label="C(p) / C(0)")
    ax.plot(ps, length, "o-", lw=1, label="L(p) / L(0)")
    ax.set(
        xlabel="Rewiring probability (p)",
        xscale="log",
        xlim=(0.00009, 1.1),
        ylim=(-0.01, 1.01),
        title=title,
    )
    ax.legend()
    return fig


@chart("graphs/ws_lattice")
def make_graph_ws(
    *,
    n=10,
    k=4,
    ps=(0.0, 0.2, 1.0),
    seed=42,
    node_color="red",
    node_size=200,
    title="Watts-Strogatz Rewiring",
) -> Figure:
    """One ring lattice (``p=0``) to one random graph (``p=1``) per panel."""
    set_style()

    rng = np.random.default_rng(seed)
    ps = list(ps)

    fig, axes = plt.subplots(
        1, len(ps), figsize=(4 * len(ps), 4), constrained_layout=True
    )
    axes = np.atleast_1d(axes).flatten()

    for p, ax in zip(ps, axes, strict=True):
        g = make_watts_strogatz(n, k, p, rng)
        nx.draw(
            g,
            ax=ax,
            pos=nx.circular_layout(g),
            with_labels=True,
            node_color=node_color,
            node_size=node_size,
            font_color="white",
            font_weight="bold",
        )
        ax.set(title=f"p = {p:g}")
        ax.axis("equal")

    fig.suptitle(title)
    return fig


@chart("graphs/ws_sampled")
def make_graph_ws_sampled(
    *,
    n=80,
    k=10,
    iters=3,
    trials=400,
    seed=42,
    ps=(0.001, 0.01, 0.1, 1.0),
    title="Sampled Characteristic Path Length L(p)",
) -> Figure:
    """Monte-Carlo mean of pair-sampled shortest-path distances across ``p``."""
    set_style()

    rng = np.random.default_rng(seed)
    ls = [
        float(
            np.mean(
                [
                    estimate_path_length(
                        make_watts_strogatz(n, k, pw, rng), rng, trials
                    )
                    for _ in range(iters)
                ]
            )
        )
        for pw in ps
    ]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ps, ls, "o-", label=f"sampled (trials={trials}, iters={iters})")
    ax.set(
        xlabel="rewiring probability p",
        ylabel="mean path length",
        xscale="log",
        title=title,
    )
    ax.legend()
    return fig

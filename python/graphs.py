"""Graph and network charts (Erdos-Renyi, ring lattice, Watts-Strogatz, BFS/Dijkstra, clustering)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.figure import Figure
from scipy.special import comb

from ._registry import chart
from ._style import set_style

# ---------------------------------------------------------------- helpers --


def adjacent_edges(nodes, halfk):
    """Yield edges between each node and its ``halfk`` neighbours on a ring.

    ``halfk`` is the number of edges contributed from each node in one
    direction, so the ring-lattice degree is ``2 * halfk``.
    """
    n = len(nodes)
    for i, u in enumerate(nodes):
        for j in range(i + 1, i + halfk + 1):
            v = nodes[j % n]
            yield u, v


def all_pairs_undirected(nodes):
    """Yield each unordered pair ``(u, v)`` exactly once (``i < j``)."""
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i < j:
                yield u, v


def make_ring_lattice(n, k):
    """Build a ring lattice with ``n`` nodes and degree ``k`` (``k`` even)."""
    g = nx.Graph()
    nodes = range(n)
    g.add_nodes_from(nodes)
    g.add_edges_from(adjacent_edges(nodes, k // 2))
    return g


def make_watts_strogatz(n, k, p, rng):
    """Watts-Strogatz small-world graph: ring lattice, then rewire each edge
    with probability ``p`` to a random non-neighbour (seeded via ``rng``)."""
    g = make_ring_lattice(n, k)
    for u, v in list(g.edges()):
        if rng.random() < p:
            candidates = [w for w in range(n) if w != u and not g.has_edge(u, w)]
            if candidates:
                w = candidates[rng.integers(len(candidates))]
                g.remove_edge(u, v)
                g.add_edge(u, w)
    return g


def path_lengths(g):
    """Yield the length of every shortest path in the graph (all source/target)."""
    length_iter = nx.shortest_path_length(g)
    for _, dist_map in length_iter:
        yield from dist_map.values()


def characteristic_path_length(g):
    """Mean shortest-path length over all reachable node pairs."""
    return np.mean(list(path_lengths(g)))


def node_clustering(g, u):
    """Fraction of node ``u``'s neighbour pairs that are themselves connected."""
    neighbors = g[u]
    k = len(neighbors)
    if k < 2:
        return np.nan
    possible = comb(k, 2)
    exist = sum(bool(g.has_edge(v, w)) for v, w in all_pairs_undirected(neighbors))
    return exist / possible


def clustering_coefficient(g):
    """Average node clustering coefficient over the whole graph."""
    cu = [node_clustering(g, node) for node in g]
    return np.nanmean(cu)


def shortest_path_dijkstra(g, source):
    """Level-sweeping shortest distances from ``source`` for unit-weight edges.

    A fast alternative to ``nx.shortest_path_length`` on unweighted graphs.
    """
    new_dist = 0
    dist = {}
    nextlevel = {source}
    while nextlevel:
        thislevel = nextlevel
        nextlevel = set()
        for v in thislevel:
            if v not in dist:
                dist[v] = new_dist
                nextlevel.update(g[v])
        new_dist += 1
    return dist


def reachable_nodes_bfs(g, start):
    """Every node reachable from ``start`` via a level-order BFS. O(n + m)."""
    seen = set()
    nextlevel = {start}
    while nextlevel:
        thislevel = nextlevel
        nextlevel = set()
        for v in thislevel:
            if v not in seen:
                seen.add(v)
                nextlevel.update(g[v])
    return seen


def reachable_nodes(g, start, directed=False):
    """Depth-first set of nodes reachable from ``start`` (optionally directed)."""
    seen = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            if directed:
                stack.extend(g.successors(node))
            else:
                stack.extend(g.neighbors(node))
    return seen


def reachable_nodes_precheck(g, start):
    """DFS reachable set that filters already-seen neighbours before extending.

    A constant-factor speedup over :func:`reachable_nodes`.
    """
    seen = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            neighbors = set(g[node]) - seen
            stack.extend(neighbors)
    return seen


def is_connected(g):
    """True when every node is reachable from the first node (undirected)."""
    start = next(iter(g))
    return len(reachable_nodes(g, start)) == len(g)


def prob_connected(n, p, iters, rng):
    """Fraction of ``iters`` fresh G(n, p) draws that are connected.

    Corrected rescue of the old ``prob_connected(g, iters)`` which re-tested the
    same ``g`` and so always returned 1.0 or 0.0.
    """
    hits = 0
    for _ in range(iters):
        g = make_random_graph(n, p, rng)
        if is_connected(g):
            hits += 1
    return hits / iters


def make_random_graph(n, p, rng):
    """Erdős–Rényi G(n, p): ``n`` nodes, every edge present with prob ``p``."""
    g = nx.Graph()
    nodes = range(n)
    g.add_nodes_from(nodes)
    for edge in all_pairs_undirected(nodes):
        if rng.random() < p:
            g.add_edge(*edge)
    return g


def sample_path_lengths(g, rng, trials=1000):
    """Shortest-path lengths for ``trials`` random node pairs (seeded ``rng``).

    Precomputes one BFS distance map per source, then samples pairs and filters
    out self-pairs and unreachable pairs (dict membership instead of try/except).
    """
    nodes = list(g)
    if len(nodes) < 2:
        return []
    dist = {src: dict(nx.single_source_shortest_path_length(g, src)) for src in nodes}
    lengths = []
    for pair in rng.choice(nodes, (trials, 2)):
        u, v = int(pair[0]), int(pair[1])
        if u != v and v in dist[u]:
            lengths.append(dist[u][v])
    return lengths


def estimate_path_length(g, rng, trials=1000):
    """Mean of :func:`sample_path_lengths` -- a cheap characteristic path length."""
    ls = sample_path_lengths(g, rng, trials)
    return np.mean(ls) if ls else np.nan


def m_pairs(nodes, m, rng):
    """Choose ``m`` distinct undirected pairs uniformly at random (seeded)."""
    pairs = list(all_pairs_undirected(nodes))
    idx = rng.choice(len(pairs), size=m, replace=False)
    return [pairs[i] for i in idx]


def make_m_graph(n, m, rng):
    """Erdős–Rényi G(n, m): ``n`` nodes and exactly ``m`` random edges."""
    g = nx.Graph()
    nodes = range(n)
    g.add_nodes_from(nodes)
    g.add_edges_from(m_pairs(nodes, m, rng))
    return g


def all_pairs_directed(nodes):
    """Yield every ordered pair ``(u, v)`` with ``u != v`` (both directions)."""
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i != j:
                yield u, v


def make_complete_digraph(n):
    """Directed graph with an arc between every distinct ordered pair."""
    g = nx.DiGraph()
    nodes = range(n)
    g.add_nodes_from(nodes)
    g.add_edges_from(all_pairs_directed(nodes))
    return g


def _run_one_graph(n, k, p, rng):
    ws = make_watts_strogatz(n, k, p, rng)
    return characteristic_path_length(ws), clustering_coefficient(ws)


def _run_experiment(ps, n, k, iters, rng):
    res = []
    for p in ps:
        trials = np.array([_run_one_graph(n, k, p, rng) for _ in range(iters)])
        res.append(trials.mean(axis=0))
    return np.array(res)


def opposite_edges(nodes):
    """Yield an edge from each node to its diametrically opposite ring node."""
    n = len(nodes)
    for i, u in enumerate(nodes):
        j = i + n // 2
        v = nodes[j % n]
        yield u, v


def make_regular_graph(n, k):
    """Build a ``k``-regular graph on ``n`` nodes (ring neighbours + opposites)."""
    # a is the number of adjacent edges, b is the number of opposite edges (0/1)
    a, b = divmod(k, 2)

    g = nx.Graph()
    nodes = range(n)
    g.add_nodes_from(nodes)
    g.add_edges_from(adjacent_edges(nodes, a))
    if b:
        if n % 2:
            msg = "Can not make a regular graph"
            raise ValueError(msg)
        g.add_edges_from(opposite_edges(nodes))
    return g


# ---------------------------------------------------------------- charts --


@chart("graphs/bfs_reach")
def make_graph_bfs_reach(
    *, n=30, p=0.05, seed=7, start=0, node_size=900, title="BFS Reachable Component"
) -> Figure:
    """Circular layout of ``G(n, p)`` with the BFS-reachable set of ``start`` red."""
    set_style()

    rng = np.random.default_rng(seed)
    g = make_random_graph(n, p, rng)
    seen = reachable_nodes_bfs(g, start)
    colors = ["tab:red" if v in seen else "0.75" for v in g.nodes()]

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
    """Histogram of per-node reachable-set sizes; counts sum to ``n``."""
    set_style()

    rng = np.random.default_rng(seed)
    g = make_random_graph(n, p, rng)
    sizes = [len(reachable_nodes_precheck(g, start)) for start in g.nodes()]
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
    """Bar of ``C(u)`` per node, with graph-mean ``C`` overlaid as a hline."""
    set_style()

    rng = np.random.default_rng(seed)
    g = make_watts_strogatz(n, k, p, rng)
    vals = [node_clustering(g, u) for u in g.nodes()]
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
    """Classic sharp transition around the connectivity threshold ``p = ln n / n``."""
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
    dist = shortest_path_dijkstra(g, source)
    colors = np.array([dist.get(v, -1) for v in g.nodes()], dtype=float)

    fig, ax = plt.subplots(figsize=(6, 6))
    pos = nx.circular_layout(g)
    sc = nx.draw_networkx_nodes(
        g, pos, ax=ax, node_color=colors, node_size=node_size, cmap=cmap
    )
    sc.set_array([])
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
    src_map = {u: dict(vm) for u, vm in nx.shortest_path_length(g)}
    matrix = np.array([[src_map[u][v] for v in range(n)] for u in range(n)])
    mean = characteristic_path_length(g)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap=cmap)
    ax.set(
        xticks=range(n),
        yticks=range(n),
        xlabel="target v",
        ylabel="source u",
        title=f"{title}\nring lattice G({n},{k}) · mean L = {float(mean):.2f}",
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
    length, coeff = res[:, 0], res[:, 1]
    length = length / length[0]
    coeff = coeff / coeff[0]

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
        pos = nx.circular_layout(g)
        nx.draw(
            g,
            ax=ax,
            pos=pos,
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
    ls = []
    for pw in ps:
        vals = []
        for _ in range(iters):
            g = make_watts_strogatz(n, k, pw, rng)
            vals.append(estimate_path_length(g, rng, trials))
        ls.append(float(np.mean(vals)))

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

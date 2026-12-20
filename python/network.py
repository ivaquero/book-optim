"""Network-analysis charts (centrality, cohesive subgroups, blockmodels, bipartite).

Complements :mod:`python.graphs` (random-graph models) with the measurement side
used in chapters 12-14: centralities, ego networks, cliques and k-cores, triads,
blockmodels, modularity, components, reciprocity and homophily.
"""

from __future__ import annotations

import itertools
from typing import cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, NullLocator
from scipy.stats import poisson

from ._registry import chart
from ._style import set_style

# ---------------------------------------------------------------- helpers --

KITE_LABELS = "ABCDEFGHIJ"


def _kite(labels=KITE_LABELS):
    """Krackhardt kite graph, relabelled ``A..J`` (the standard SNA worked example)."""
    return nx.relabel_nodes(
        nx.krackhardt_kite_graph(), {i: labels[i] for i in range(10)}
    )


def _eight_node():
    """Eight-node example graph with diameter 4 and ``ecc(D) = 2``."""
    g = nx.Graph()
    g.add_edges_from(
        [
            ("A", "B"),
            ("B", "D"),
            ("D", "C"),
            ("C", "E"),
            ("B", "F"),
            ("C", "G"),
            ("D", "H"),
            ("C", "H"),
        ]
    )
    return g


def _diameter_pair(g):
    """A node pair realising the diameter, i.e. the farthest shortest path."""
    best, pair = -1, (None, None)
    for dist in nx.all_pairs_shortest_path_length(g):
        for v, d in dist[1].items():
            if d > best:
                best, pair = d, (dist[0], v)
    return pair


def _degree_sequence(g):
    """Degree of every node as an integer array."""
    return np.fromiter((d for _, d in g.degree()), dtype=int, count=g.number_of_nodes())


def _pmf_ccdf(degs):
    """Return ``(support, pmf, ccdf)`` of an integer degree sequence."""
    counts = np.bincount(degs)
    pmf = counts / counts.sum()
    ccdf = pmf[::-1].cumsum()[::-1]
    return np.arange(len(pmf)), pmf, ccdf


def _draw(
    g,
    ax,
    *,
    pos=None,
    size=None,
    color=None,
    cmap="viridis",
    labels=True,
    arrows=False,
    font_size=8,
):
    """Draw ``g`` on ``ax`` with compact defaults; ``size``/``color`` may be sequences."""
    pos = pos if pos is not None else nx.kamada_kawai_layout(g)
    literal = (
        color is None
        or isinstance(color, str | tuple)
        or (isinstance(color, list) and color and isinstance(color[0], str))
    )
    if literal:
        cmap = None
    nx.draw_networkx(
        g,
        pos,
        ax=ax,
        node_size=180 if size is None else size,
        node_color="C1" if color is None else color,
        cmap=cmap,
        with_labels=labels,
        font_size=font_size,
        font_weight="bold",
        node_shape="o",
        width=0.8,
        arrows=arrows,
    )
    ax.set_axis_off()


def _project(B, top):
    """One-mode projection of a bipartite graph onto ``top`` (shared-neighbour count)."""
    nbr = {v: set(B[v]) for v in top}
    g = nx.Graph()
    g.add_nodes_from(top)
    for u, v in itertools.combinations(sorted(top), 2):
        w = len(nbr[u] & nbr[v])
        if w:
            g.add_edge(u, v, weight=w)
    return g


# ------------------------------------------------------------- ch.11: 模型 --


@chart("network/er_degree")
def make_network_er_degree(
    *, n=2000, mean_degree=4, seed=42, title="ER Degree: Binomial → Poisson"
) -> Figure:
    """Empirical degree histogram of G(n, p) against the Poisson limit."""
    set_style()

    p = mean_degree / (n - 1)
    g = nx.gnp_random_graph(n, p, seed=seed)
    degs = _degree_sequence(g)
    ks = np.arange(0, max(int(degs.max()), mean_degree * 3) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(
        degs, bins=list(np.arange(-0.5, ks[-1] + 1.5)), density=True, label="empirical"
    )
    ax.plot(ks, poisson.pmf(ks, (n - 1) * p), "o-", ms=4, label="Poisson((n-1)p)")
    mean_deg = degs.mean()
    ax.axvline(
        mean_deg, ls="--", lw=1, color="tab:red", label=rf"$E[D]={mean_deg:.2f}$"
    )
    ax.set(xlabel="degree k", ylabel="relative frequency", title=title)
    ax.legend()
    return fig


@chart("network/ba_model")
def make_network_ba_model(
    *,
    n=1000,
    n_draw=300,
    m=2,
    kmin=3,
    ccdf_cut=0.01,
    seed=42,
    title="Barabási–Albert Scale-Free Graph",
) -> Figure:
    """BA graph: a small copy shows the hub structure, a larger sample the tail.

    Least-squares fitting of the PMF tail is unstable -- the same model returns slopes
    anywhere between -1.4 and -7 depending on n and on the window -- so the straight
    line is fitted to the CCDF over k >= kmin while that curve still carries at least
    ``ccdf_cut`` of the mass. A CCDF slope s implies an exponent gamma = 1 - s, and
    preferential attachment predicts gamma = 3.
    """
    set_style()

    g = nx.barabasi_albert_graph(n, m, seed=seed)
    show = nx.barabasi_albert_graph(n_draw, m, seed=seed + 1)
    ks, pmf, ccdf = _pmf_ccdf(_degree_sequence(g))
    tail = ks >= kmin
    fit = tail & (ccdf >= ccdf_cut)
    slope, intercept = np.polyfit(np.log(ks[fit]), np.log(ccdf[fit]), 1)
    deg = dict(show.degree())

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4.2))
    _draw(
        show,
        ax0,
        pos=nx.spring_layout(show, seed=seed),
        size=[4 + 8 * d for d in deg.values()],
        color=[deg[v] for v in show],
        labels=False,
    )
    ax0.set(title=f"structure: n = {n_draw}, m = {m}, hubs stand out")
    ax1.loglog(ks[tail], pmf[tail], "o", ms=2.5, alpha=0.45, label=f"PMF (n = {n})")
    ax1.loglog(ks[tail], ccdf[tail], "s", ms=2.5, label="CCDF")
    ax1.loglog(
        ks[fit],
        np.exp(intercept) * ks[fit] ** slope,
        "-",
        label=rf"CCDF fit {slope:.2f} $\Rightarrow \gamma \approx$ {1 - slope:.1f}",
    )
    ax1.set(
        xlabel=f"degree k (log), fit window k ≥ {kmin}, CCDF ≥ {ccdf_cut}",
        ylabel="P(D = k), P(D ≥ k)",
        title=title,
    )
    ax1.xaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.legend(fontsize=8)
    return fig


@chart("network/ccdf")
def make_network_ccdf(
    *, n=2000, m=2, mean_degree=4, seed=42, title="PMF vs CCDF on Log-Log Axes"
) -> Figure:
    """The CCDF smooths the tail: power law (BA) versus exponential (ER)."""
    set_style()

    ba = _degree_sequence(nx.barabasi_albert_graph(n, m, seed=seed))
    er = _degree_sequence(nx.gnp_random_graph(n, mean_degree / (n - 1), seed=seed + 1))

    fig, ax = plt.subplots(figsize=(7, 4))
    for degs, name, color in (
        (ba, "BA (preferential attachment)", "C1"),
        (er, f"ER (mean degree {mean_degree})", "C3"),
    ):
        ks, pmf, ccdf = _pmf_ccdf(degs)
        keep = ks > 0
        ax.loglog(ks[keep], pmf[keep], "o", ms=2.5, alpha=0.35, color=color)
        ax.loglog(
            ks[keep],
            np.clip(ccdf[keep], 1e-5, None),
            "-",
            lw=1.6,
            color=color,
            label=f"{name} CCDF",
        )
    ax.set(xlabel="degree k (log)", ylabel="P(D ≥ k)", title=title)
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend(fontsize=8)
    return fig


# -------------------------------------------------------- ch.12: 节点分析 --


@chart("network/centrality_panels")
def make_network_centrality_panels(
    *, title="Three Centralities on the Kite Graph"
) -> Figure:
    """Same graph, three rankings: degree, closeness and betweenness centrality."""
    set_style()

    g = _kite()
    metrics = {
        "degree": nx.degree_centrality(g),
        "closeness": nx.closeness_centrality(g),
        "betweenness": nx.betweenness_centrality(g),
    }
    pos = nx.kamada_kawai_layout(g)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (name, values) in zip(axes, metrics.items(), strict=True):
        sizes = [200 + 900 * v for v in values.values()]
        _draw(g, ax, pos=pos, size=sizes, color=[values[v] for v in g], cmap="Blues")
        ax.set(title=f"{name} centrality")
    fig.suptitle(title)
    return fig


@chart("network/pagerank")
def make_network_pagerank(
    *, alpha=0.85, title="PageRank on a Directed Graph"
) -> Figure:
    """Directed citation-style example graph: node size and bar plot of PageRank."""
    set_style()

    g = nx.DiGraph()
    g.add_edges_from(
        [
            ("B", "A"),
            ("C", "A"),
            ("C", "B"),
            ("D", "B"),
            ("D", "C"),
            ("E", "D"),
            ("E", "F"),
            ("F", "A"),
            ("F", "E"),
            ("G", "D"),
            ("H", "G"),
            ("I", "J"),
            ("J", "H"),
            ("J", "I"),
        ]
    )
    pr = nx.pagerank(g, alpha=alpha)
    order = sorted(pr, key=pr.get, reverse=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4.2))
    _draw(g, ax0, size=[300 + 2600 * pr[v] for v in g], arrows=True)
    ax0.set(title=rf"node size $\propto$ PR ($\alpha$ = {alpha})")
    ax1.barh(range(len(order)), [pr[v] for v in reversed(order)], color="C1")
    ax1.set(
        yticks=range(len(order)),
        yticklabels=list(reversed(order)),
        xlabel="PageRank",
        title=f"ranking: top = {order[0]} ({pr[order[0]]:.3f})",
    )
    return fig


@chart("network/eccentricity")
def make_network_eccentricity(*, title="Eccentricity, Radius and Diameter") -> Figure:
    """Node shade = eccentricity; the diameter pair and the centre are marked."""
    set_style()

    g = _eight_node()
    ecc = nx.eccentricity(g)
    radius, diameter = nx.radius(g), nx.diameter(g)
    centre = min(ecc, key=ecc.get)
    ends = _diameter_pair(g)
    pos = nx.kamada_kawai_layout(g)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    _draw(
        g,
        ax,
        pos=pos,
        size=[300 + 200 * e for e in ecc.values()],
        color=[ecc[v] for v in g],
        cmap="viridis_r",
    )
    for v in ends:
        ax.annotate(
            f"ecc = {ecc[v]}",
            pos[v],
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="tab:red",
        )
    ax.annotate(
        f"centre, ecc = {ecc[centre]}",
        pos[centre],
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color="tab:blue",
    )
    ax.set(
        title=f"{title}: radius = {radius}, diameter = {diameter} "
        f"(pair {ends[0]}, {ends[1]})"
    )
    return fig


@chart("network/bridge")
def make_network_bridge(*, title="Bridge Nodes and Weak Ties") -> Figure:
    """Two dense clusters joined by one edge: the bridge carries all traffic."""
    set_style()

    g = nx.Graph()
    g.add_edges_from(itertools.combinations("ABCDEF", 2))
    g.add_edges_from(itertools.combinations("GHIJKL", 2))
    g.add_edge("C", "J")
    bet = nx.betweenness_centrality(g)
    pos = nx.spring_layout(g, seed=7)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    _draw(
        g,
        ax,
        pos=pos,
        size=[150 + 1800 * bet[v] for v in g],
        color=[bet[v] for v in g],
        cmap="OrRd",
        labels=False,
    )
    nx.draw_networkx_labels(g, pos, ax=ax, font_size=8, font_weight="bold")
    nx.draw_networkx_edges(
        g, pos, ax=ax, edgelist=[("C", "J")], edge_color="tab:red", width=3
    )
    ax.set(title=f"{title}: cut edge C—J, betweenness C = J = {bet['C']:.3f}")
    return fig


@chart("network/ego_network")
def make_network_ego_network(
    *, ego=4, title="Ego Network of an Affiliation Projection"
) -> Figure:
    """Membership data projected onto people, then the ego net around one member."""
    set_style()

    events = {
        "E1": [1, 2, 3, 4],
        "E2": [4, 5, 6],
        "E3": [6, 7, 8, 9],
        "E4": [1, 9, 10, 11],
        "E5": [11, 12],
    }
    people = sorted({m for members in events.values() for m in members})
    g = nx.Graph()
    g.add_nodes_from(people)
    for name, members in events.items():
        for u, v in itertools.combinations(members, 2):
            g.add_edge(u, v, events=name)
    deg = dict(g.degree())
    ego_net = nx.ego_graph(g, ego, radius=1)
    density_all = nx.density(g)
    density_ego = nx.density(ego_net)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4.6))
    _draw(
        g,
        ax0,
        pos=nx.spring_layout(g, seed=4),
        size=[90 + 90 * deg[v] for v in g],
        color=["tab:red" if v == ego else "C1" for v in g],
        font_size=8,
    )
    ax0.set(title=f"projection (n = {len(people)}, D = {density_all:.2f})")
    _draw(
        ego_net,
        ax1,
        pos=nx.circular_layout(ego_net),
        size=380,
        color=["tab:red" if v == ego else "C2" for v in ego_net],
        font_size=9,
    )
    alters = sorted(set(ego_net) - {ego})
    ax1.set(title=f"ego {ego}: {len(alters)} alters {alters}, D = {density_ego:.2f}")
    fig.suptitle(title)
    return fig


@chart("network/bipartite")
def make_network_bipartite(
    *, title="Bipartite Graph and One-Mode Projection"
) -> Figure:
    """Events-by-people membership graph and the projected people graph."""
    set_style()

    b = nx.Graph()
    b.add_nodes_from([1, 2, 3, 4, 5, 6], bipartite=0)
    b.add_nodes_from(["a", "b", "c", "d"], bipartite=1)
    b.add_edges_from(
        [
            (1, "a"),
            (1, "b"),
            (2, "b"),
            (2, "c"),
            (3, "c"),
            (3, "d"),
            (4, "a"),
            (4, "d"),
            (5, "b"),
            (5, "c"),
            (6, "d"),
        ]
    )
    people = [v for v in b if isinstance(v, int)]
    p = _project(b, people)
    pos0 = nx.bipartite_layout(b, people)
    pos1 = nx.circular_layout(p)
    weights = nx.get_edge_attributes(p, "weight")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4.4))
    _draw(
        b,
        ax0,
        pos=pos0,
        size=340,
        color=["C1" if v in people else "C3" for v in b],
        cmap=None,
    )
    ax0.set(title=f"two-mode: {len(people)} actors × 4 events")
    _draw(
        p,
        ax1,
        pos=pos1,
        size=[150 + 320 * p.degree(v) for v in p],
        color="C1",
        cmap=None,
    )
    for (u, v), val in weights.items():
        if val < 2:
            continue
        mid = ((pos1[u][0] + pos1[v][0]) / 2, (pos1[u][1] + pos1[v][1]) / 2)
        ax1.annotate(str(val), mid, fontsize=8, ha="center", color="tab:red")
    ax1.set(title="projection: labels = shared events (1 omitted)")
    fig.suptitle(title)
    return fig


# ---------------------------------------------------------- ch.13: 群分析 --


@chart("network/clique")
def make_network_clique(*, title="Maximal Cliques and Clique Number") -> Figure:
    """Kite graph with its maximal cliques shaded; ω is the largest order."""
    set_style()

    g = _kite()
    cliques = [c for c in nx.find_cliques(g) if len(c) >= 3]
    omega = max(len(c) for c in cliques)
    palette = ["C0", "C1", "C2", "C3", "C4", "C5"]
    colour: dict[str, str] = {}
    for k, members in enumerate(cliques):
        for v in members:
            colour.setdefault(v, palette[k % len(palette)])

    fig, ax = plt.subplots(figsize=(6.2, 5))
    _draw(g, ax, size=420, color=[colour.get(v, "lightgray") for v in g], cmap=None)
    ax.set(title=f"{title}: {len(cliques)} cliques of size ≥ 3, ω = {omega}")
    return fig


@chart("network/kcore")
def make_network_kcore(*, title="k-Core Decomposition and Coreness") -> Figure:
    """Karate club graph coloured by coreness; one legend entry per existing shell."""
    set_style()

    g = nx.karate_club_graph()
    cn = nx.core_number(g)
    shades = ["lightgray", "C0", "C1", "C2", "C3", "C4"]
    levels = sorted(set(cn.values()))
    palette = dict(zip(levels, shades[: len(levels)], strict=True))

    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    _draw(
        g,
        ax,
        pos=nx.spring_layout(g, seed=3),
        size=120,
        color=[palette[cn[v]] for v in g],
        cmap=None,
        labels=False,
    )
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=f"{k}-core")
        for k, c in palette.items()
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    ax.set(title=f"{title}: max coreness = {max(cn.values())}")
    return fig


@chart("network/transitivity")
def make_network_transitivity(
    *, title="Transitivity: Closed versus Open Triples"
) -> Figure:
    """Friends of friends: the share of connected triples that close into triangles."""
    set_style()

    open_g = nx.Graph([("A", "B"), ("A", "C"), ("B", "D")])
    closed_g = nx.complete_graph(3)
    n_tri = sum(nx.triangles(open_g).values()) // 3
    n_triples = sum(d * (d - 1) // 2 for _, d in open_g.degree())
    c_tri = sum(nx.triangles(closed_g).values()) // 3
    c_triples = sum(d * (d - 1) // 2 for _, d in closed_g.degree())

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9, 4))
    _draw(
        open_g,
        ax0,
        pos={"A": (0, 1), "B": (-1, 0), "C": (1, 0), "D": (-1, -1)},
        size=420,
        color="C1",
        cmap=None,
    )
    ax0.set(title=f"{n_triples} open triples, {n_tri} triangles\ntransitivity = 0")
    _draw(
        closed_g, ax1, pos=nx.circular_layout(closed_g), size=420, color="C2", cmap=None
    )
    ax1.set(title=f"{c_triples} triples, {c_tri} triangle\ntransitivity = 1")
    fig.suptitle(title)
    fig.subplots_adjust(top=0.80)
    return fig


@chart("network/triad_census")
def make_network_triad_census(
    *, title="The 16 Directed Triad Types (M-A-N Code)"
) -> Figure:
    """Every triad isomorphism class: M mutual, A asymmetric, N null dyads."""
    set_style()

    types = {
        "003": [],
        "012": [(0, 1)],
        "102": [(0, 1), (1, 0)],
        "021D": [(0, 1), (0, 2)],
        "021U": [(1, 0), (2, 0)],
        "021C": [(1, 0), (0, 2)],
        "111D": [(0, 1), (1, 0), (2, 0)],
        "111U": [(0, 1), (1, 0), (0, 2)],
        "030T": [(0, 1), (0, 2), (1, 2)],
        "030C": [(0, 1), (2, 0), (1, 2)],
        "201": [(0, 1), (1, 0), (0, 2), (2, 0)],
        "120D": [(1, 0), (0, 2), (2, 0), (1, 2)],
        "120U": [(0, 1), (1, 0), (0, 2), (1, 2)],
        "120C": [(0, 1), (1, 0), (2, 0), (1, 2)],
        "210": [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2)],
        "300": [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)],
    }
    pos = {0: (0, 1), 1: (-0.87, -0.5), 2: (0.87, -0.5)}

    fig, axes = plt.subplots(4, 4, figsize=(9.5, 9.5))
    for ax, (name, edges) in zip(axes.flat, types.items(), strict=True):
        g = nx.DiGraph()
        g.add_nodes_from(pos)
        g.add_edges_from(edges)
        _draw(g, ax, pos=pos, size=170, labels=False, arrows=True)
        ax.set_title(name, fontsize=10)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


@chart("network/blockmodel")
def make_network_blockmodel(
    *, title="Blockmodel: Image Matrix and Quotient Graph"
) -> Figure:
    """Path graph folded into pairs: permuted adjacency matrix plus quotient graph."""
    set_style()

    g = nx.path_graph(10)
    partition = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    q = nx.quotient_graph(g, partition, relabel=True)
    order = [v for block in partition for v in block]
    a = nx.to_numpy_array(g, nodelist=order)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    ax0.imshow(a, cmap="Blues", vmin=0, vmax=1.1)
    for k in range(1, len(partition)):
        ax0.axhline(2 * k - 0.5, color="tab:red", lw=1)
        ax0.axvline(2 * k - 0.5, color="tab:red", lw=1)
    ax0.set(xlabel="node", ylabel="node", title=f"{title}: blocks on the diagonal")
    _draw(q, ax1, pos=nx.circular_layout(q), size=380, font_size=9)
    ax1.set(title="quotient (image) graph")
    return fig


@chart("network/modularity")
def make_network_modularity(
    *,
    blocks=4,
    n=160,
    p_in=0.12,
    p_out=0.012,
    seed=42,
    title="Modularity of a Planted Partition",
) -> Figure:
    """SBM communities versus random labels: Q rewards the dense within-block cut."""
    set_style()

    size = n // blocks
    probs = [[p_in if i == j else p_out for j in range(blocks)] for i in range(blocks)]
    g = nx.stochastic_block_model([size] * blocks, probs, seed=seed)
    truth = [list(range(i * size, (i + 1) * size)) for i in range(blocks)]
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(g.number_of_nodes()))
    random_part = [shuffled[i * size : (i + 1) * size] for i in range(blocks)]
    q_true = nx.community.modularity(g, truth)
    q_rand = nx.community.modularity(g, random_part)

    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    _draw(
        g,
        ax,
        pos=nx.spring_layout(g, seed=seed),
        size=28,
        color=[v // size for v in g],
        cmap="viridis",
        labels=False,
    )
    ax.set(title=f"{title}: Q = {q_true:.3f} (planted) vs {q_rand:.3f} (random)")
    return fig


@chart("network/core_periphery")
def make_network_core_periphery(*, title="Core / Periphery Structure") -> Figure:
    """Adjacency matrix sorted by coreness: dense block = core, sparse fringe = rest."""
    set_style()

    g = nx.karate_club_graph()
    cn = nx.core_number(g)
    order = sorted(g, key=lambda v: (-cn[v], v))
    a = nx.to_numpy_array(g, nodelist=order)
    split = sum(1 for v in order if cn[v] == max(cn.values()))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.5, 4.4))
    ax0.imshow(a, cmap="Blues", vmin=0, vmax=1.1)
    ax0.axhline(split - 0.5, color="tab:red", lw=1)
    ax0.axvline(split - 0.5, color="tab:red", lw=1)
    ax0.set(xticks=[], yticks=[], title=f"{title}: sorted by coreness")
    ax1.bar(range(len(order)), [cn[v] for v in order], color="C1")
    ax1.set(
        xlabel="node (coreness order)",
        ylabel="coreness",
        title=f"core = {split} nodes of {len(order)}",
    )
    return fig


# -------------------------------------------------------- ch.14: 全网分析 --


@chart("network/components")
def make_network_components(
    *, n=120, p=0.035, seed=42, title="Components, Isolates and the Giant Component"
) -> Figure:
    """Sparse G(n, p): component sizes, with the giant component in colour."""
    set_style()

    g = nx.gnp_random_graph(n, p, seed=seed)
    comps = sorted(nx.connected_components(g), key=len, reverse=True)
    giant: set = set(cast("set", comps[0]))
    isolates = [v for v in g if g.degree(v) == 0]

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    _draw(
        g,
        ax,
        pos=nx.spring_layout(g, seed=seed),
        size=36,
        color=["C1" if v in giant else "lightgray" for v in g],
        cmap=None,
        labels=False,
    )
    sizes = ", ".join(str(len(c)) for c in comps[:8] if len(c) > 1)
    ax.set(
        title=f"{title}\n{len(comps)} components [{sizes}], {len(isolates)} isolates"
    )
    return fig


@chart("network/density")
def make_network_density(
    *, n=14, ps=(0.1, 0.35, 1.0), seed=42, title="Graph Density D = 2m / n(n-1)"
) -> Figure:
    """Three graphs of equal order with increasing density."""
    set_style()

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, p in zip(axes, ps, strict=True):
        g = nx.gnp_random_graph(n, p, seed=seed)
        _draw(g, ax, pos=nx.spring_layout(g, seed=seed), size=110, labels=False)
        ax.set(title=f"p = {p}: D = {nx.density(g):.2f}, m = {g.number_of_edges()}")
    fig.suptitle(title)
    fig.subplots_adjust(top=0.78)
    return fig


@chart("network/reciprocity")
def make_network_reciprocity(*, title="Reciprocity of a Directed Graph") -> Figure:
    """Mutual arcs in red, one-way arcs in grey; R = mutual arcs / all arcs."""
    set_style()

    g = nx.DiGraph()
    g.add_edges_from(
        [
            ("A", "B"),
            ("B", "A"),
            ("A", "C"),
            ("C", "A"),
            ("B", "D"),
            ("D", "B"),
            ("B", "C"),
            ("C", "E"),
            ("E", "B"),
            ("D", "E"),
            ("E", "D"),
            ("F", "A"),
            ("F", "C"),
        ]
    )
    mutual = [(u, v) for u, v in g.edges() if g.has_edge(v, u)]
    one_way = [(u, v) for u, v in g.edges() if not g.has_edge(v, u)]
    r = nx.reciprocity(g)
    pos = nx.kamada_kawai_layout(g)

    fig, ax = plt.subplots(figsize=(6.2, 5))
    _draw(g, ax, pos=pos, size=430, arrows=True)
    nx.draw_networkx_edges(
        g, pos, ax=ax, edgelist=mutual, edge_color="tab:red", width=2.2, arrows=True
    )
    nx.draw_networkx_edges(
        g, pos, ax=ax, edgelist=one_way, edge_color="0.6", width=1.0, arrows=True
    )
    ax.set(
        title=f"{title}: R = {r:.3f} ({len(mutual)} of {g.number_of_edges()} arcs mutual)"
    )
    return fig


@chart("network/homophily")
def make_network_homophily(
    *, n=60, p_same=0.14, p_diff=0.01, seed=42, title="Homophily and Assortativity"
) -> Figure:
    """Two equally sized groups: like-with-like edges raise the attribute correlation."""
    set_style()

    g = nx.Graph()
    half = n // 2
    g.add_nodes_from(range(half), group=0)
    g.add_nodes_from(range(half, n), group=1)
    rng = np.random.default_rng(seed)
    for u, v in itertools.combinations(range(n), 2):
        same = (u < half) == (v < half)
        if rng.random() < (p_same if same else p_diff):
            g.add_edge(u, v)
    rho = nx.attribute_assortativity_coefficient(g, "group")
    m_same = sum(1 for u, v in g.edges() if (u < half) == (v < half))
    cross = g.number_of_edges() - m_same

    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    _draw(
        g,
        ax,
        pos=nx.spring_layout(g, seed=seed),
        size=90,
        color=["C3" if v < half else "C0" for v in g],
        cmap=None,
        labels=False,
    )
    ax.set(title=f"{title}: ρ = {rho:.3f} ({m_same} within / {cross} across)")
    return fig

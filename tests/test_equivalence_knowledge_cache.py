"""compute_knowledge_score: cached path (knowledge_cache) vs an independent reference, plus sweep equivalence."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import matthews_corrcoef

import scnestedwgcna.parameter_optimization as po
from scnestedwgcna.parameter_optimization import compute_knowledge_score, precompute_knowledge_edges

from conftest import make_block_expression

UMAP = {"n_neighbors": 10, "n_components": 4, "min_dist": 0.05}


def reference_score(genes, labels, net):
    """MCC of the "co-clustered" and "known" indicators over all gene pairs. Unique gene names assumed."""
    edges = {frozenset(p) for p in zip(net.iloc[:, 0], net.iloc[:, 1])}
    labs = labels.tolist()
    noise = [("-1" in l) if isinstance(l, str) else l == -1 for l in labs]
    pairs = list(combinations(range(len(genes)), 2))
    together = [labs[i] == labs[j] and not noise[i] for i, j in pairs]
    known = [frozenset((genes[i], genes[j])) in edges for i, j in pairs]
    if len(set(together)) < 2:  # no pair or every pair co-clustered
        return -1.0
    return matthews_corrcoef(known, together)  # 0.0 if known is constant


def _expr(genes):
    return pd.DataFrame(np.zeros((2, len(genes))), columns=genes)


def _net(t, r):
    return pd.DataFrame({"target": t, "regulator": r, "effect": 1})


def _both(genes, labels, net):
    expr = _expr(genes)
    labels = np.asarray(labels)
    ref = reference_score(genes, labels, net)
    cached = compute_knowledge_score(expr, labels, gene_network=net, knowledge_cache=precompute_knowledge_edges(expr, net))
    plain = compute_knowledge_score(expr, labels, gene_network=net)
    return ref, cached, plain


def test_hand_computed_value():
    # genes a..e, clusters {a,b,c},{d,e}; edges a-b, d-e, a-d.
    # coexp = {ab,ac,bc,de}=4; cp_kp=2 (ab,de); cp_nkp=2; ncp_kp=1; total=10; ncp_nkp=10-4-1=5
    # -> MCC = (2*5 - 2*1)/sqrt(4*3*7*6) = 8/sqrt(504)
    net = _net(["a", "d", "d"], ["b", "e", "a"])
    ref, cached, plain = _both(list("abcde"), [0, 0, 0, 1, 1], net)
    assert cached == plain
    assert (ref, cached) == pytest.approx((8 / np.sqrt(504),) * 2)


def test_self_pairs_are_ignored_and_singletons_score_minus_one():
    net = _net(["a", "c", "b"], ["b", "d", "b"])  # a-b, c-d plus self-loop b-b
    assert _both(list("abcd"), [0, 0, 1, 1], net) == pytest.approx((1.0, 1.0, 1.0))
    # no co-clustered pair at all -> -1.0
    assert _both(list("abcd"), [0, 1, 2, 3], net) == (-1.0, -1.0, -1.0)


def test_randomized_equivalence_300_plus_cases():
    rng = np.random.default_rng(123)
    kinds = ["int", "int_nonoise", "str", "str12", "allnoise_int", "allnoise_str", "single",
             "singletons", "singletons_str", "sparse_noise"]

    def labels_for(kind, n):
        return {
            "int": lambda: rng.integers(-1, 5, n),
            "int_nonoise": lambda: rng.integers(0, 4, n),
            "str": lambda: np.array([f"module_{x}" for x in rng.integers(-1, 5, n)]),
            "str12": lambda: np.array([f"module_{x}" for x in rng.choice([-1, -12, 1, 2, 10], n)]),
            "allnoise_int": lambda: np.full(n, -1),
            "allnoise_str": lambda: np.array(["module_-1"] * n),
            "single": lambda: np.zeros(n, dtype=int),
            "singletons": lambda: np.arange(n),
            "singletons_str": lambda: np.array([f"m_{i}" for i in range(n)]),
            "sparse_noise": lambda: np.where(rng.random(n) < 0.7, -1, rng.integers(0, 3, n)),
        }[kind]()

    positive = negative = 0
    for case in range(360):
        n = int(rng.integers(2, 40))
        genes = [f"g{i}" for i in rng.permutation(n + 20)[:n]]  # unsorted names
        pool = genes + [f"x{i}" for i in range(8)]  # x* absent from the data
        m = int(rng.choice([0, 1, 5, 30, 120]))
        net = _net(rng.choice(pool, m) if m else [], rng.choice(pool, m) if m else [])
        if m and case % 3 == 0:  # duplicates, reversed duplicates, self-loops
            rev = net.iloc[: m // 2].rename(columns={"target": "regulator", "regulator": "target"})
            loops = _net(genes[:2], genes[:2])
            net = pd.concat([net, rev, net.iloc[:3], loops], ignore_index=True)
        if case % 7 == 0 and len(net):  # extra columns; first two stay target/regulator
            net["weight"] = 0.5
        kind = kinds[case % len(kinds)]
        ref, cached, plain = _both(genes, labels_for(kind, n), net)
        assert cached == plain, (case, kind)
        assert plain == pytest.approx(ref, rel=0, abs=1e-12), (case, kind)  # rounding only
        positive += ref > 1e-12
        negative += -1 < ref < -1e-12  # degenerate -1.0 does not count
    assert positive > 20 and negative > 20  # the comparison must not be dominated by trivial zeros


def test_empty_network_with_real_clustering_is_zero():
    net = pd.DataFrame({"target": [], "regulator": []})
    assert _both(list("abc"), [0, 0, 1], net) == (0.0, 0.0, 0.0)


def test_cache_none_for_nonunique_columns_and_fallback():
    expr = _expr(["a", "b", "a", "c"])
    net = _net(["a", "b"], ["b", "c"])
    assert precompute_knowledge_edges(expr, net) is None
    labels = np.array([0, 0, 0, 1])
    assert compute_knowledge_score(expr, labels, gene_network=net, knowledge_cache=None) == \
        compute_knowledge_score(expr, labels, gene_network=net)


def test_cache_ignored_on_label_length_mismatch():
    genes = list("abcdef")
    expr = _expr(genes)
    net = _net(["a", "c", "e"], ["b", "d", "f"])
    cache = precompute_knowledge_edges(expr, net)
    short = np.array([0, 0, 0, 1, 1])  # 5 labels for 6 genes
    assert compute_knowledge_score(expr, short, gene_network=net, knowledge_cache=cache) == \
        compute_knowledge_score(expr, short, gene_network=net)


def test_cache_ignored_when_pathway_dict_given():
    genes = list("abcdef")
    expr = _expr(genes)
    net = _net(["a"], ["b"])
    cache = precompute_knowledge_edges(expr, net)
    pw = {g: {f"P{i % 2}"} for i, g in enumerate(genes)}
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert compute_knowledge_score(expr, labels, gene_pathway_dict=pw, knowledge_cache=cache) == \
        compute_knowledge_score(expr, labels, gene_pathway_dict=pw)
    # with both given the original ValueError is kept
    with pytest.raises(ValueError):
        compute_knowledge_score(expr, labels, gene_network=net, gene_pathway_dict=pw, knowledge_cache=cache)


def test_sweeps_identical_with_and_without_cache(monkeypatch):
    df, _ = make_block_expression(40, (12, 12, 12), 0.4, 0)
    blocks = [[c for c in df.columns if c.startswith(f"b{b}_")] for b in range(3)]
    net = pd.DataFrame([(t, g[0], 1) for g in blocks for t in g[1:]], columns=["target", "regulator", "effect"])
    r = np.random.default_rng(0)  # random extra edges so that the network is not just the planted blocks
    net = pd.concat([net, _net(r.choice(df.columns, 40), r.choice(df.columns, 40))], ignore_index=True)

    def run():
        grids = []
        monkeypatch.setattr(po, "_print_grid_summary", lambda title, res, bp, bs: grids.append((title, list(res), bp, bs)))
        c = po.optimize_cgm_clustering_params(df, UMAP, min_clust_size_lst=[4, 6], min_samples_lst=[1, 2], gene_network=net)
        f = po.optimize_fgm_clustering_params(df, UMAP, [4, 6], min_samples_lst=[1, 2], gene_network=net)
        return c, f, grids

    with_cache = run()
    monkeypatch.setattr(po, "precompute_knowledge_edges", lambda *a, **k: None)
    without_cache = run()
    assert with_cache == without_cache
    assert len(with_cache[2][0][1]) == 4 and len({r["knowledge_score"] for _, res, _, _ in with_cache[2] for r in res}) > 1

"""H1: the Spearman-dissimilarity + DensMAP step is split (_dissimilarity/_embed/_embed_dissim) and the sweeps
fit the embedding once and pass it to get_clust_hierarchy(embedding=...)."""
import numpy as np
import pandas as pd
import pytest

import scnestedwgcna.parameter_optimization as po
import scnestedwgcna.clustering as clustering
from scnestedwgcna.clustering import (
    _dissimilarity,
    _embed,
    _embed_dissim,
    get_clust_hierarchy,
    recondense_labels,
)

from conftest import make_block_expression

UMAP = {"n_neighbors": 10, "n_components": 4, "min_dist": 0.05}


@pytest.fixture(scope="module")
def df():
    return make_block_expression(40, (12, 12, 12), 0.4, 0)[0]


@pytest.fixture(scope="module")
def net(df):
    blocks = [[c for c in df.columns if c.startswith(f"b{b}_")] for b in range(3)]
    star = pd.DataFrame([(t, g[0], 1) for g in blocks for t in g[1:]], columns=["target", "regulator", "effect"])
    r = np.random.default_rng(0)
    extra = pd.DataFrame({"target": r.choice(df.columns, 40), "regulator": r.choice(df.columns, 40), "effect": 1})
    return pd.concat([star, extra], ignore_index=True)


def test_embed_dissim_is_deterministic(df):
    d1, e1 = _embed_dissim(df, 10, 0.05, 4, 42)
    d2, e2 = _embed_dissim(df, 10, 0.05, 4, 42)
    assert np.array_equal(d1, d2) and np.array_equal(e1, e2)
    assert d1.dtype == np.float32 and e1.shape == (df.shape[1], 4)


def test_embed_dissim_equals_composition(df):
    d, e = _embed_dissim(df, 10, 0.05, 4, 42)
    d2 = _dissimilarity(df)
    assert np.array_equal(d, d2)
    assert np.array_equal(e, _embed(d2, 10, 0.05, 4, 42))


def test_embed_dissim_default_n_components(df):
    _, e = _embed_dissim(df, 10, 0.05, None, 42)  # round(log2(40)) + 1 = 6
    assert e.shape[1] == 6


@pytest.mark.parametrize("min_samples", [1, 3, 5])
def test_hierarchy_with_precomputed_embedding_equals_refit(df, min_samples):
    kw = dict(min_samples=min_samples, n_neighbors=10, n_components=4, min_dist=0.05, base_min_cluster_size=4)
    _, emb = _embed_dissim(df, 10, 0.05, 4, 42)
    refit = get_clust_hierarchy(df, **kw)
    given = get_clust_hierarchy(df, embedding=emb, **kw)
    assert np.array_equal(refit.labels_, given.labels_)
    assert np.array_equal(refit.single_linkage_tree_.to_numpy(), given.single_linkage_tree_.to_numpy())
    for size in (4, 5, 8, 12, 20):
        assert np.array_equal(recondense_labels(refit, size), recondense_labels(given, size))


def test_hierarchy_ignores_umap_args_when_embedding_given(df, monkeypatch):
    _, emb = _embed_dissim(df, 10, 0.05, 4, 42)
    monkeypatch.setattr(clustering, "_embed_dissim", lambda *a, **k: pytest.fail("embedding must not be refit"))
    get_clust_hierarchy(df, min_samples=2, embedding=emb)


def _count_embeds(monkeypatch):
    calls = {"po": 0, "utils": 0}
    real = clustering._embed_dissim

    def wrap(key):
        def f(*a, **k):
            calls[key] += 1
            return real(*a, **k)
        return f

    monkeypatch.setattr(po, "_embed_dissim", wrap("po"))
    monkeypatch.setattr(clustering, "_embed_dissim", wrap("utils"))
    return calls


def test_each_sweep_embeds_once_not_once_per_min_samples(df, net, monkeypatch):
    calls = _count_embeds(monkeypatch)
    po.optimize_cgm_clustering_params(df, UMAP, min_clust_size_lst=[4, 6], min_samples_lst=[1, 2, 3], gene_network=net)
    assert calls == {"po": 1, "utils": 0}
    po.optimize_fgm_clustering_params(df, UMAP, [4, 6], min_samples_lst=[1, 2, 3],
                                      merge_size_multiplier_lst=[1.5, 2.0], gene_network=net)
    assert calls == {"po": 2, "utils": 0}


def test_sweep_results_identical_to_refitting_per_min_samples(df, net, monkeypatch):
    def run():
        grids = []
        monkeypatch.setattr(po, "_print_grid_summary", lambda t, res, bp, bs: grids.append((t, list(res), bp, bs)))
        c = po.optimize_cgm_clustering_params(df, UMAP, min_clust_size_lst=[4, 6], min_samples_lst=[1, 2], gene_network=net)
        f = po.optimize_fgm_clustering_params(df, UMAP, [4, 6], min_samples_lst=[1, 2], gene_network=net)
        return c, f, grids

    shared = run()
    real = po.get_clust_hierarchy
    monkeypatch.setattr(po, "get_clust_hierarchy", lambda *a, **k: real(*a, **{**k, "embedding": None}))
    calls = _count_embeds(monkeypatch)
    refit = run()
    assert calls == {"po": 1 + 1, "utils": 4}  # sweeps still embed once; each of 2x2 hierarchy calls refits
    assert shared == refit
    assert len({r["knowledge_score"] for _, res, _, _ in shared[2] for r in res}) > 1

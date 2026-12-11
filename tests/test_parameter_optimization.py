"""src/parameter_optimization.py. Tiny grids / trial counts; n_jobs=1."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import matthews_corrcoef

import scnestedwgcna.clustering as cl
import scnestedwgcna.parameter_optimization as po
from scnestedwgcna.parameter_optimization import (
    build_knowledge_graph,
    compute_knowledge_score,
    density_preservation_correlation,
    optimize_cgm_clustering_params,
    optimize_fgm_clustering_params,
    optimize_umap_params,
    select_attenuation_params,
)

from conftest import make_block_expression
from scnestedwgcna.clustering import get_cgms, get_fgms_from_cgm
from scnestedwgcna.dominant_signal_attenuation import attenuate_dominant_signal
from scnestedwgcna.noise import kme_noise

UMAP = {"n_neighbors": 10, "n_components": 4, "min_dist": 0.05}


# ------------------------------------------------ density_preservation_correlation
def test_density_preservation_identical_spaces_is_one():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    assert density_preservation_correlation(X, X, n_neighbors=5) == pytest.approx(1.0)


def test_density_preservation_invariant_to_uniform_scaling():
    # scaling by k shifts every log radius by log k -> correlation unchanged
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    assert density_preservation_correlation(X, 5 * X, n_neighbors=5) == pytest.approx(1.0, abs=1e-6)


def test_density_preservation_unrelated_embedding_is_lower():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 3))
    Y = rng.normal(size=(60, 2))
    assert density_preservation_correlation(X, Y, n_neighbors=5) < 0.7


def test_density_preservation_validation_errors():
    X = np.zeros((10, 2))
    with pytest.raises(ValueError, match="same number"):
        density_preservation_correlation(X, np.zeros((9, 2)))
    with pytest.raises(ValueError, match="less than"):
        density_preservation_correlation(X, X, n_neighbors=10)


def test_density_preservation_precomputed_metric():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 3))
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    assert density_preservation_correlation(D, D, n_neighbors=5, metric="precomputed") == pytest.approx(1.0)


# --------------------------------------------------------- knowledge graph / score
GENES6 = list("abcdef")


def _expr(genes=GENES6):
    return pd.DataFrame(np.zeros((3, len(genes))), columns=genes)


def test_build_knowledge_graph_edges_only_between_genes_sharing_pathway():
    pw = {"a": {"P1"}, "b": {"P1", "P2"}, "c": {"P2"}, "d": {"P3"}}
    G = build_knowledge_graph(list(pw), pw)
    assert {frozenset(e) for e in G.edges()} == {frozenset("ab"), frozenset("bc")}
    assert G["a"]["b"]["num_shared"] == 1
    assert G["b"]["c"]["shared_pathways"] == ["P2"]


def test_knowledge_score_gene_missing_from_pathway_dict_has_no_known_links():
    # known = ab de; clusters {abc}{def}: a=2, b=4, c=0, d=9 -> 18/sqrt(6*2*13*9)
    partial = {g: {"P1"} for g in "ab"} | {g: {"P2"} for g in "de"}
    full = partial | {"c": set(), "f": set()}
    labels = np.array([0, 0, 0, 1, 1, 1])
    score = compute_knowledge_score(_expr(), labels, gene_pathway_dict=partial)
    assert score == compute_knowledge_score(_expr(), labels, gene_pathway_dict=full)
    assert score == pytest.approx(18 / np.sqrt(1404))


def test_knowledge_score_hand_computed_from_gene_network():
    # knowledge edges: ab ac bc de ef ad ; clusters {abc}{def}
    # coexp = ab ac bc de df ef -> cp_kp=5, cp_nkp=1 (df), ncp_kp=1 (ad)
    # total pairs=15, ncp_nkp = 15-6-1 = 8  => MCC = (5*8 - 1*1)/sqrt(6*6*9*9) = 39/54
    net = pd.DataFrame(
        [("a", "b"), ("a", "c"), ("b", "c"), ("d", "e"), ("e", "f"), ("a", "d")],
        columns=["target", "regulator"],
    )
    score = compute_knowledge_score(_expr(), np.array([0, 0, 0, 1, 1, 1]), gene_network=net)
    assert score == pytest.approx(39 / 54)


def test_knowledge_score_gene_network_edge_direction_is_irrelevant():
    net = pd.DataFrame(
        [("b", "a"), ("c", "a"), ("c", "b"), ("e", "d"), ("f", "e"), ("d", "a")],
        columns=["target", "regulator"],
    )
    score = compute_knowledge_score(_expr(), np.array([0, 0, 0, 1, 1, 1]), gene_network=net)
    assert score == pytest.approx(39 / 54)


def test_knowledge_score_gene_network_ignores_extra_columns_and_unknown_genes():
    net = pd.DataFrame(
        {"target": ["a", "a", "b", "x"], "regulator": ["b", "c", "c", "a"], "effect": [1.0, 2.0, 3.0, 4.0]}
    )
    s_with = compute_knowledge_score(_expr(), np.array([0, 0, 1, 1, 1, 1]), gene_network=net)
    s_wo = compute_knowledge_score(_expr(), np.array([0, 0, 1, 1, 1, 1]), gene_network=net.iloc[:3])
    assert s_with == s_wo


def test_knowledge_score_from_pathway_dict_hand_computed():
    # a,b,c share P1 ; d,e,f share P2 -> knowledge edges ab ac bc de df ef
    # clusters {ab}{cdef}: coexp = ab cd ce cf de df ef (7)
    # cp_kp = ab de df ef = 4 ; cp_nkp = cd ce cf = 3 ; ncp_kp = ac bc = 2
    # ncp_nkp = 15-7-2 = 6 -> MCC = (4*6 - 3*2)/sqrt(7*6*9*8) = 18/sqrt(3024)
    pw = {g: {"P1"} for g in "abc"} | {g: {"P2"} for g in "def"}
    score = compute_knowledge_score(_expr(), np.array([0, 0, 1, 1, 1, 1]), gene_pathway_dict=pw)
    assert score == pytest.approx(18 / np.sqrt(3024))


def test_knowledge_score_pathway_dict_independent_of_dict_key_order():
    pw = {g: {"P1"} for g in "abc"} | {g: {"P2"} for g in "def"}
    rev = {k: pw[k] for k in reversed(list(pw))}
    labels = np.array([0, 0, 1, 1, 1, 1])
    assert compute_knowledge_score(_expr(), labels, gene_pathway_dict=rev) == pytest.approx(
        compute_knowledge_score(_expr(), labels, gene_pathway_dict=pw)
    )


def test_knowledge_score_noise_label_minus_one_is_not_a_cluster():
    net = pd.DataFrame([("a", "b"), ("c", "d")], columns=["t", "r"])
    # a,b together; everything else noise: a=1, b=0, c=1 (cd), d=13 -> 13/sqrt(1*2*13*14)
    score = compute_knowledge_score(_expr(), np.array([0, 0, -1, -1, -1, -1]), gene_network=net)
    assert score == pytest.approx(13 / np.sqrt(364))
    # same genes but a and c noise vs b,d: noise genes must not be paired together
    s1 = compute_knowledge_score(_expr(), np.array([-1, 0, -1, 0, 1, 1]), gene_network=net)
    # co-clustered pairs are only bd, ef: a=0, b=2, c=2, d=11 -> (0-4)/sqrt(2*2*13*13)
    assert s1 == pytest.approx(-2 / 13)


def test_knowledge_score_string_labels_with_minus_one_are_noise():
    net = pd.DataFrame([("a", "b"), ("a", "c"), ("e", "f")], columns=["t", "r"])
    int_lab = np.array([0, 0, 0, 1, 2, 2])
    str_lab = np.array(["m_0", "m_0", "m_0", "m_-1", "m_1", "m_1"])
    # in the string version gene d is noise; in the int version it's a singleton (skipped)
    assert compute_knowledge_score(_expr(), str_lab, gene_network=net) == compute_knowledge_score(
        _expr(), int_lab, gene_network=net
    )


def test_knowledge_score_perfect_clustering_scores_one():
    net = pd.DataFrame([("a", "b"), ("c", "d")], columns=["t", "r"])
    assert compute_knowledge_score(_expr(list("abcd")), np.array([0, 0, 1, 1]), gene_network=net) == pytest.approx(1.0)


def test_knowledge_score_range_includes_negative_and_inverted_is_minus_one():
    # known pairs are exactly the pairs that {ab}{cd} separates: a=0, b=2, c=4, d=0
    net = pd.DataFrame([("a", "c"), ("a", "d"), ("b", "c"), ("b", "d")], columns=["t", "r"])
    expr, labels = _expr(list("abcd")), np.array([0, 0, 1, 1])
    assert compute_knowledge_score(expr, labels, gene_network=net) == pytest.approx(-1.0)
    cache = po.precompute_knowledge_edges(expr, net)
    assert compute_knowledge_score(expr, labels, gene_network=net, knowledge_cache=cache) == pytest.approx(-1.0)
    rng = np.random.default_rng(0)
    scores = [compute_knowledge_score(_expr(), rng.integers(-1, 3, 6), gene_network=pd.DataFrame(
        rng.choice(GENES6, (6, 2)))) for _ in range(200)]
    assert -1 <= min(scores) and max(scores) <= 1
    assert any(-1 < s < 0 for s in scores) and max(scores) > 0  # negative without being degenerate


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("dense", [False, True])
def test_knowledge_score_self_loops_do_not_change_score(use_cache, dense):
    # dense: all pairs but one, so counting the 6 self-loops would make "neither" negative
    pairs = list(combinations(GENES6, 2))[1:] if dense else [("a", "b"), ("a", "d")]
    net = pd.DataFrame(pairs, columns=["t", "r"])
    looped = pd.DataFrame(pairs + [(g, g) for g in GENES6], columns=["t", "r"])
    expr, labels = _expr(), np.array([0, 0, 0, 1, 1, 1])

    def score(n):
        cache = po.precompute_knowledge_edges(expr, n) if use_cache else None
        return compute_knowledge_score(expr, labels, gene_network=n, knowledge_cache=cache)

    assert score(looped) == score(net) != 0.0


def _both_paths(labels, pairs):
    expr, net = _expr(), pd.DataFrame(pairs, columns=["t", "r"])
    cache = po.precompute_knowledge_edges(expr, net)
    return [compute_knowledge_score(expr, np.array(labels), gene_network=net, knowledge_cache=c)
            for c in (None, cache)]


def test_knowledge_score_object_dtype_string_noise_labels():
    # pandas `.values` gives object arrays; known pairs ab cd are exactly the co-clustered ones
    labels = np.array(["m_0", "m_0", "m_1", "m_1", "module_-1", "module_-1"], dtype=object)
    assert _both_paths(labels, [("a", "b"), ("c", "d")]) == pytest.approx([1.0, 1.0])


# empty and complete networks check that clustering degeneracy takes precedence
@pytest.mark.parametrize("pairs", [[("a", "b"), ("c", "d")], [], list(combinations(GENES6, 2))],
                         ids=["partial", "empty", "complete"])
@pytest.mark.parametrize("labels", [[-1] * 6, list(range(6)), [0] * 6],
                         ids=["all_noise", "all_singletons", "one_cluster"])
def test_knowledge_score_degenerate_clustering_is_minus_one(labels, pairs):
    assert _both_paths(labels, pairs) == [-1.0, -1.0]


@pytest.mark.parametrize("pairs", [[], list(combinations(GENES6, 2))], ids=["empty", "complete"])
def test_knowledge_score_degenerate_network_with_real_clustering_is_zero(pairs):
    assert _both_paths([0, 0, 0, 1, 1, 1], pairs) == [0.0, 0.0]


def test_knowledge_score_requires_exactly_one_knowledge_source():
    lab = np.array([0, 0, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="Either gene network or gene pathways"):
        compute_knowledge_score(_expr(), lab)
    with pytest.raises(ValueError):
        compute_knowledge_score(_expr(), lab, gene_network=pd.DataFrame([("a", "b")]),
                                gene_pathway_dict={g: {"P"} for g in GENES6})


# ------------------------------------------- optimize_cgm_clustering_params
def test_cgm_optimizer_requires_knowledge_source(block_df):
    with pytest.raises(ValueError, match="gene_network or gene_pathway_dict"):
        optimize_cgm_clustering_params(block_df, UMAP)


def test_cgm_optimizer_returns_grid_member(block_df, block_pathways):
    best = optimize_cgm_clustering_params(
        block_df, UMAP, min_clust_size_lst=[8, 15], min_samples_lst=[2, 3],
        gene_pathway_dict=block_pathways, hdbscan_n_jobs=1,
    )
    assert best["min_clust_size"] in (8, 15) and best["min_samples"] in (2, 3)
    assert {k: best[k] for k in ("n_neighbors", "n_components", "min_dist")} == UMAP


# the sweep's cut function per noise mode
CGM_CUT = {"none": "recondense_soft_labels", "hdbscan": "recondense_labels"}
FGM_CUT = {"kme": "recondense_soft_labels", "hdbscan": "recondense_labels"}


def _record_cuts(monkeypatch, name):
    seen = []
    real = getattr(po, name)
    monkeypatch.setattr(po, name,
                        lambda c, min_cluster_size: (seen.append(min_cluster_size), real(c, min_cluster_size))[1])
    other = ({"recondense_labels", "recondense_soft_labels"} - {name}).pop()
    monkeypatch.setattr(po, other, lambda *a, **k: pytest.fail(f"{other} used for the wrong noise_method"))
    return seen


@pytest.mark.parametrize("noise_method", ["none", "hdbscan"])
def test_cgm_optimizer_default_grid_is_fractions_of_gene_count(monkeypatch, block_df, block_pathways, noise_method):
    seen = _record_cuts(monkeypatch, CGM_CUT[noise_method])
    optimize_cgm_clustering_params(block_df, UMAP, min_samples_lst=[3], noise_method=noise_method,
                                   gene_pathway_dict=block_pathways, hdbscan_n_jobs=1)
    # 90 genes x [0.03,0.05,0.07,0.10] = 2.7,4.5,6.3,9 -> max(5, round()) -> {5, 6, 9}
    assert sorted(set(seen)) == [5, 6, 9]


def test_penalty_helpers_and_kwargs_are_gone(block_df, block_pathways):
    assert not hasattr(po, "calculate_coverage_penalty")
    assert not hasattr(po, "calculate_dominant_cluster_penalty")
    with pytest.raises(TypeError):
        optimize_cgm_clustering_params(block_df, UMAP, gene_pathway_dict=block_pathways,
                                       min_noise_ratio=0.7)
    with pytest.raises(TypeError):
        optimize_fgm_clustering_params(block_df, UMAP, [5], gene_pathway_dict=block_pathways,
                                       max_dominant_ratio=0.3)


def test_cgm_optimizer_selects_by_knowledge_score_alone(monkeypatch, block_df, block_pathways):
    """Stub the knowledge score so the 'degenerate' all-noise setting (mcs=40) scores highest.
    With no penalties the optimizer must still pick it; the former penalties would have
    rejected it."""
    monkeypatch.setattr(po, "compute_knowledge_score",
                        lambda expr, labels, **k: 5.0 if (np.asarray(labels) == -1).all() else 1.0)
    best = optimize_cgm_clustering_params(
        block_df, UMAP, min_clust_size_lst=[10, 40], min_samples_lst=[3],
        gene_pathway_dict=block_pathways, hdbscan_n_jobs=1,
    )
    assert best["min_clust_size"] == 40


def test_cgm_optimizer_prefers_informative_clustering(block_df, block_pathways):
    best = optimize_cgm_clustering_params(
        block_df, UMAP, min_clust_size_lst=[40, 10], min_samples_lst=[3],
        gene_pathway_dict=block_pathways, hdbscan_n_jobs=1,
    )
    assert best["min_clust_size"] == 10  # 40 -> everything noise -> knowledge score -1


# ------------------------------------------- optimize_fgm_clustering_params
@pytest.mark.parametrize("stage", ["cgm", "fgm"])
def test_sweep_prefers_negative_clustering_over_degenerate_one(monkeypatch, block_df, block_pathways, stage):
    mixed = np.arange(90) % 3  # every cluster mixes the 3 blocks: below chance
    # the degenerate setting (mcs=40) comes first, so it would also win a tie
    monkeypatch.setattr(po, "recondense_labels",
                        lambda c, min_cluster_size: np.full(90, -1) if min_cluster_size >= 40 else mixed.copy())
    grids = _grids(monkeypatch)
    kwargs = dict(min_samples_lst=[3], gene_pathway_dict=block_pathways, hdbscan_n_jobs=1, noise_method="hdbscan")
    if stage == "cgm":
        best = optimize_cgm_clustering_params(block_df, UMAP, min_clust_size_lst=[40, 10], **kwargs)
    else:
        best, _ = optimize_fgm_clustering_params(block_df, UMAP, [40, 10], merge_size_multiplier_lst=[1.5], **kwargs)
    assert best["min_clust_size"] == 10
    assert -1 < grids[0][2] < 0


def test_fgm_optimizer_requires_knowledge_source(block_df):
    with pytest.raises(ValueError, match="gene_network or gene_pathway_dict"):
        optimize_fgm_clustering_params(block_df, UMAP, [5])


def test_fgm_optimizer_returns_params_and_score_and_halves_neighbors(block_df, block_pathways):
    params, score = optimize_fgm_clustering_params(
        block_df, UMAP, min_clust_size_lst=[8, 12], min_samples_lst=[2],
        merge_size_multiplier_lst=[1.5, 2.0], gene_pathway_dict=block_pathways, hdbscan_n_jobs=1,
    )
    assert params["min_clust_size"] in (8, 12)
    assert params["merge_size_multiplier"] in (1.5, 2.0)
    assert params["n_neighbors"] == UMAP["n_neighbors"] // 2 + 1  # FGM uses a halved neighbourhood
    assert np.isfinite(score)


@pytest.mark.parametrize("noise_method", ["kme", "hdbscan"])
def test_fgm_optimizer_scores_the_merged_cut_with_expected_coarse_sizes(monkeypatch, block_df, block_pathways, noise_method):
    seen = _record_cuts(monkeypatch, FGM_CUT[noise_method])
    optimize_fgm_clustering_params(
        block_df, UMAP, min_clust_size_lst=[3, 10], min_samples_lst=[2], noise_method=noise_method,
        merge_size_multiplier_lst=[1.0, 2.5], gene_pathway_dict=block_pathways, hdbscan_n_jobs=1,
    )
    # per min_clust_size: the fine cut once, then the coarse cuts
    # coarse = max(mcs+1, round(mcs*mult)):  3*1.0 -> 4 ; 3*2.5=7.5 -> 8 ; 10*1.0 -> 11 ; 10*2.5 -> 25
    assert seen == [3, 4, 8, 10, 11, 25]


def test_fgm_optimizer_best_score_matches_a_directly_computed_score(block_df, block_pathways):
    """Cross-check: the returned score is the knowledge score alone (no penalties)."""
    from scnestedwgcna.clustering import (
        get_clust_hierarchy,
        recondense_labels,
        _union_of_fine,
    )
    params, score = optimize_fgm_clustering_params(
        block_df, UMAP, min_clust_size_lst=[10], min_samples_lst=[3],
        merge_size_multiplier_lst=[1.5], gene_pathway_dict=block_pathways, hdbscan_n_jobs=1,
        noise_method="hdbscan",  # hard labels; the kme equivalent is in the parity tests below
    )
    clusterer = get_clust_hierarchy(block_df, min_samples=3, n_neighbors=params["n_neighbors"],
                                    n_components=4, min_dist=0.05, base_min_cluster_size=10,
                                    hdbscan_n_jobs=1)
    labels = _union_of_fine(recondense_labels(clusterer, 10),
                            recondense_labels(clusterer, max(11, round(10 * 1.5))))
    expected = compute_knowledge_score(block_df, labels, gene_pathway_dict=block_pathways)
    assert score == pytest.approx(expected)


# ----------------------------------------------------------- optimize_umap_params
@pytest.mark.slow
def test_optimize_umap_params_tiny_run(block_df):
    """2 trials x 5 seeds of get_cgms. Checks only ranges (stochastic search)."""
    best = optimize_umap_params(block_df, min_clust_size=10, min_samples=3,
                                n_trials=2, n_startup_trials=1, n_warmup_steps=1)
    assert set(best) == {"n_neighbors", "n_components", "min_dist"}
    assert 10 <= best["n_neighbors"] <= 20
    assert 4 <= best["n_components"] <= 7  # round(log2(80))+1
    assert 0.0 <= best["min_dist"] <= 0.1


# ------------------------------------------- attenuation parameter selection (Tier 1)
# More detailed Tier-1 tests: test_parameter_optimization_attenuation.py
@pytest.fixture(scope="module")
def one_block():
    df, _ = make_block_expression(n_samples=60, block_sizes=(20,), noise=0.2, seed=5)
    return df


def test_select_attenuation_params_returns_empty_list_when_nothing_valid():
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.uniform(1, 2, size=(40, 8)), columns=[f"g{i}" for i in range(8)])
    assert select_attenuation_params(noise, corr_thr_lst=[0.99]) == []


def test_select_attenuation_params_min_ings_fraction_filters_candidates(one_block):
    # require > 100 % of genes as INGS: impossible
    assert select_attenuation_params(one_block, corr_thr_lst=[0.8], min_ings_frac=1.01) == []


def test_select_attenuation_params_core_argument_restricts_ings(one_block):
    core = list(one_block.columns[:8])
    res = select_attenuation_params(one_block, core=core, corr_thr_lst=[0.8],
                                   n_bootstrap=1, final_top_k=1)
    if res:  # core of 8 genes must bound the INGS count
        assert set(res[0]["ings"]) <= set(core)


# ------------------------------------------------------------- real-data check
@pytest.mark.real_data
def test_cgm_optimizer_on_real_subsample_with_real_grn(real_subsample):
    expr, grn = real_subsample["expr"], real_subsample["grn"]
    if len(grn) == 0:
        pytest.skip("no GRN edges among sampled genes")
    best = optimize_cgm_clustering_params(
        expr, {"n_neighbors": 12, "n_components": 5, "min_dist": 0.05},
        min_clust_size_lst=[8, 15], min_samples_lst=[3], gene_network=grn, hdbscan_n_jobs=1,
    )
    assert best["min_clust_size"] in (8, 15)


def _reference_knowledge_score(expr_df, clusters, gene_network):
    """Oracle: MCC of the "co-clustered" and "known" indicators over all gene pairs."""
    known = {frozenset(p) for p in zip(gene_network.iloc[:, 0], gene_network.iloc[:, 1])}
    pairs = list(combinations(range(len(clusters)), 2))
    together = [bool(clusters[i] == clusters[j] != -1) for i, j in pairs]
    is_known = [frozenset(expr_df.columns[[i, j]]) in known for i, j in pairs]
    if len(set(together)) < 2:  # no pair or every pair co-clustered
        return -1.0
    return matthews_corrcoef(is_known, together)  # 0.0 if is_known is constant


@pytest.mark.parametrize("seed", range(5))
def test_knowledge_score_matches_reference_implementation(seed):
    import warnings
    rng = np.random.default_rng(seed)
    genes = [f"g{i:02d}" for i in range(30)]
    expr = pd.DataFrame(np.zeros((3, 30)), columns=genes)
    labels = rng.integers(-1, 4, size=30)
    pairs = [(genes[a], genes[b]) for a, b in rng.integers(0, 30, size=(60, 2)) if a != b]
    pairs.append(("g00", "absent_gene"))  # edge with a gene missing from expr_df
    net = pd.DataFrame(pairs, columns=["target", "regulator"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        got = compute_knowledge_score(expr, labels, gene_network=net)
    assert got == pytest.approx(_reference_knowledge_score(expr, labels, net))


# ------------------------------- sweep / output parity per noise mode
PARITY_UMAP = {"n_neighbors": 10, "n_components": 4, "min_dist": 0.05}


def _noisy_blocks(global_strength=0.0, seed=0):
    """3 blocks of 25 genes + 15 unstructured genes (kME candidates), optionally with one
    shared factor on every gene (what attenuation removes). The network links each block
    gene to the others of its block with a few random edges, so scores are non-zero."""
    df, truth = make_block_expression(60, (25, 25, 25), 0.8, seed)
    rng = np.random.default_rng(seed + 1)
    for i in range(15):
        df[f"n{i}"] = np.exp(rng.normal(size=len(df)))
    if global_strength:
        shared = np.exp(global_strength * rng.normal(size=len(df)))
        df = df.mul(shared, axis=0)
    pairs = [(a, b) for a in truth for b in truth if a < b and truth[a] == truth[b] and rng.random() < 0.4]
    pairs += [tuple(rng.choice(df.columns, 2, replace=False)) for _ in range(150)]
    return df, pd.DataFrame(pairs, columns=["target", "regulator"])


def _grids(monkeypatch):
    grids = []
    monkeypatch.setattr(po, "_print_grid_summary", lambda t, res, bp, bs: grids.append((t, bp, bs)))
    return grids


def _ints(series):
    return series.str.rsplit("_", n=1).str[1].astype(int).to_numpy()


@pytest.mark.parametrize("noise_method", ["none", "hdbscan"])
@pytest.mark.parametrize("size", [5, 8, 15])
def test_cgm_sweep_score_equals_score_of_get_cgms_output(monkeypatch, noise_method, size):
    df, net = _noisy_blocks()
    grids = _grids(monkeypatch)
    best = optimize_cgm_clustering_params(df, PARITY_UMAP, min_clust_size_lst=[size], min_samples_lst=[3],
                                          gene_network=net, hdbscan_n_jobs=1, noise_method=noise_method)
    out = get_cgms(df, noise_method=noise_method, **best)[2]
    score = compute_knowledge_score(df, _ints(out.module), gene_network=net)
    assert score > 0 and grids[0][2] == pytest.approx(score)  # same deterministic labels, exact up to float


def _run_fgm(monkeypatch, df, net, noise_method, size, multiplier, **kwargs):
    grids = _grids(monkeypatch)
    sub = get_fgms_from_cgm(
        df, PARITY_UMAP, "m", True, min_clust_frac_lst=[size / df.shape[1]], min_samples_lst=[3],
        merge_size_multiplier_lst=[multiplier], gene_network=net, hdbscan_n_jobs=1,
        noise_method=noise_method, **kwargs)[0]
    return sub, grids


@pytest.mark.parametrize("noise_method", ["kme", "hdbscan"])
@pytest.mark.parametrize("size,multiplier", [(5, 2.0), (8, 1.5), (10, 1.5)])
def test_fgm_sweep_score_equals_score_of_get_fgms_output(monkeypatch, noise_method, size, multiplier):
    df, net = _noisy_blocks()
    sub, grids = _run_fgm(monkeypatch, df, net, noise_method, size, multiplier)
    score = compute_knowledge_score(df, _ints(sub.merged_module), gene_network=net)
    assert score > 0
    assert grids[0][2] == pytest.approx(score)
    assert sub.attrs["attenuation"]["knowledge_score"] == pytest.approx(score)
    if noise_method == "kme":  # not vacuous: the kME test itself removed genes
        assert (sub.kme.notna() & (sub.merged_module == "module_-1")).any()


@pytest.mark.parametrize("noise_method", ["kme", "hdbscan"])
def test_fgm_sweep_parity_with_attenuated_candidate_and_raw_kme(monkeypatch, noise_method):
    df, net = _noisy_blocks(global_strength=1.0, seed=2)
    ings = list(df.columns[:75])
    monkeypatch.setattr(po, "select_attenuation_params", lambda *a, **k: [
        {"corr_thr": 0.9, "ings": ings, "n_ings": 75, "ings_fraction": 75 / 90, "stability": 1.0}])
    tested_labels, real_kme = [], cl.kme_noise
    monkeypatch.setattr(cl, "kme_noise", lambda expr, labels, **kw: tested_labels.append(
        np.array(labels)) or real_kme(expr, labels, **kw))
    sub, grids = _run_fgm(monkeypatch, df, net, noise_method, 8, 1.5, run_signal_attenuation=True,
                          attenuation_k=0.0, kme_min=0.8)
    att = sub.attrs["attenuation"]
    assert att["corr_thr"] == 0.9 and len(grids) == 2 and grids[1][2] > grids[0][2]  # attenuated wins
    attenuated = attenuate_dominant_signal(df, ings, k=0.0)
    labels = _ints(sub.merged_module)
    score = compute_knowledge_score(attenuated, labels, gene_network=net)
    assert grids[1][2] == pytest.approx(score) and att["knowledge_score"] == pytest.approx(score)
    if noise_method == "kme":
        fine = tested_labels[-1]  # output call: the soft fine labels, before the noise calls
        removed = sub.kme.notna().to_numpy() & (labels == -1)
        assert removed.any()
        # kME on raw expression is what the output reports, and differs from kME on the attenuated one
        tested = sub.kme.notna().to_numpy()
        on_raw = kme_noise(df, fine, tested=tested, fdr=0.05, min_kme=0.8)
        on_att = kme_noise(attenuated, fine, tested=tested, fdr=0.05, min_kme=0.8)
        np.testing.assert_array_equal(on_raw.is_noise.to_numpy(), removed)
        assert not np.array_equal(on_att.is_noise.to_numpy(), removed)


# ------------------------------- noise settings reach the sweeps
@pytest.mark.parametrize("noise_method", ["kme", "hdbscan"])
def test_get_fgms_passes_noise_settings_and_raw_expression_to_every_sweep(monkeypatch, noise_method):
    df, net = _noisy_blocks(global_strength=2.0)
    monkeypatch.setattr(po, "select_attenuation_params", lambda *a, **k: [
        {"corr_thr": 0.9, "ings": list(df.columns[:20]), "n_ings": 20, "ings_fraction": 0.2, "stability": 1.0}])
    calls = []
    real = po.optimize_fgm_clustering_params
    monkeypatch.setattr(po, "optimize_fgm_clustering_params",
                        lambda expr, **kw: calls.append((expr, kw)) or real(expr, **kw))
    _run_fgm(monkeypatch, df, net, noise_method, 8, 1.5, run_signal_attenuation=True,
             kme_fdr=0.02, kme_min=0.25)
    assert len(calls) == 2
    assert not calls[1][0].equals(df)  # second candidate is clustered attenuated
    for _, kw in calls:
        assert (kw["noise_method"], kw["kme_fdr"], kw["kme_min"]) == (noise_method, 0.02, 0.25)
        pd.testing.assert_frame_equal(kw["raw_expr_df"], df)


def test_fgm_sweep_hands_raw_expression_and_thresholds_to_kme(monkeypatch):
    df, net = _noisy_blocks()
    raw = df.rank()
    calls = []
    real = po._kme_test
    monkeypatch.setattr(po, "_kme_test", lambda r, *a: calls.append((r, a[2:])) or real(r, *a))
    optimize_fgm_clustering_params(df, PARITY_UMAP, [8], min_samples_lst=[3], merge_size_multiplier_lst=[1.5],
                                   gene_network=net, hdbscan_n_jobs=1, kme_fdr=0.02, kme_min=0.25,
                                   raw_expr_df=raw)
    assert calls and all(r is raw and a == (0.02, 0.25) for r, a in calls)


@pytest.mark.parametrize("bad", ["kme", "bogus"])
def test_cgm_optimizer_rejects_unknown_noise_method(block_df, block_pathways, bad):
    with pytest.raises(ValueError, match="noise_method"):
        optimize_cgm_clustering_params(block_df, UMAP, gene_pathway_dict=block_pathways, noise_method=bad)


@pytest.mark.parametrize("bad", ["none", "bogus"])
def test_fgm_optimizer_rejects_unknown_noise_method(block_df, block_pathways, bad):
    with pytest.raises(ValueError, match="noise_method"):
        optimize_fgm_clustering_params(block_df, UMAP, [5], gene_pathway_dict=block_pathways, noise_method=bad)


@pytest.mark.parametrize("change", [lambda d: d.iloc[:, ::-1], lambda d: d.iloc[:, :-1]])
def test_fgm_optimizer_rejects_raw_expr_with_other_columns(block_df, block_pathways, change):
    with pytest.raises(ValueError, match="raw_expr_df"):
        optimize_fgm_clustering_params(block_df, UMAP, [5], gene_pathway_dict=block_pathways,
                                       raw_expr_df=change(block_df))


# ------------------------------------------- FGM size candidates (fractions + absolute sizes)
FRACS = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]


def test_fgm_size_candidates_union_of_abs_and_fractional_sizes():
    assert po._fgm_size_candidates(FRACS, 1338, (5, 10, 20)) == [5, 10, 20, 40, 54, 67, 80, 94, 107, 120, 134]


def test_fgm_size_candidates_small_cgm_only_adds_sizes_up_to_largest_fraction():
    # 90 genes: fractional sizes 3..9 (floor 2); 10 and 20 exceed 9 and are dropped
    assert po._fgm_size_candidates(FRACS, 90, (5, 10, 20)) == [3, 4, 5, 6, 7, 8, 9]


def test_fgm_size_candidates_edge_cases():
    assert po._fgm_size_candidates(FRACS, 1338, ()) == po._sizes_from_fracs(FRACS, 1338, 2)
    assert po._fgm_size_candidates([], 1338, (5, 10, 20)) == []
    assert po._fgm_size_candidates([0.1], 100, (10, 10, 5, 1)) == [5, 10]  # duplicates collapse, sizes < 2 ignored
    out = po._fgm_size_candidates(FRACS, 500, (20, 5))
    assert out == sorted(set(out))


@pytest.mark.parametrize("abs_sizes,expected", [((3, 5, 10), [3, 4, 5]), ((), [4, 5])])
def test_get_fgms_sweep_receives_combined_size_list(monkeypatch, block_df, abs_sizes, expected):
    # fractions give sizes 4 and 5; abs sizes are added only up to 5 (10 is dropped); () = fractions only
    seen = []

    def spy(expr, **kw):
        seen.append(kw["min_clust_size_lst"])
        return {"min_clust_size": 4, "min_samples": 2, "merge_size_multiplier": 1.5,
                "n_neighbors": 10, "n_components": 4, "min_dist": 0.05}, 0.1

    monkeypatch.setattr(po, "optimize_fgm_clustering_params", spy)
    n = block_df.shape[1]
    get_fgms_from_cgm(block_df, UMAP, "m", True, min_clust_frac_lst=[4 / n, 5 / n], min_samples_lst=[2],
                      merge_size_multiplier_lst=[1.5], hdbscan_n_jobs=1, min_clust_sizes_abs=abs_sizes)
    assert seen == [expected]

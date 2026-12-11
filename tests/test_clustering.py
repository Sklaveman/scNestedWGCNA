"""UMAP/HDBSCAN-based functions in src/scnestedwgcna/clustering.py. Synthetic 80 x 90 data, n_jobs=1."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

import scnestedwgcna.parameter_optimization as po
from scnestedwgcna.clustering import (
    get_cgms,
    get_clust,
    get_clust_hierarchy,
    get_fgms_from_cgm,
    recondense_labels,
)

from conftest import make_block_expression

UMAP = {"n_neighbors": 10, "n_components": 4, "min_dist": 0.05}


def _truth_vec(df, truth):
    return np.array([truth[g] for g in df.columns])


# ------------------------------------------------------------------ get_clust
@pytest.fixture(scope="module")
def clust_out(block_df):
    return get_clust(block_df, min_clust_size=10, min_samples=3, n_neighbors=10, hdbscan_n_jobs=1)


def test_get_clust_dissimilarity_properties(clust_out, block_df):
    dissim, _, _ = clust_out
    n = block_df.shape[1]
    assert dissim.shape == (n, n) and dissim.dtype == np.float32
    np.testing.assert_allclose(dissim, dissim.T, atol=1e-6)
    np.testing.assert_allclose(np.diag(dissim), 0.0, atol=1e-3)
    assert dissim.min() >= 0 and dissim.max() <= np.sqrt(1.0) + 1e-6


def test_get_clust_dissimilarity_matches_formula(clust_out, block_df):
    # signed spearman adj = ((1+rho)/2)^2 ; dissim = sqrt(1 - adj)
    rho = block_df.rank().corr().values  # pearson on ranks == spearman
    expected = np.sqrt(np.clip(1 - ((1 + rho) / 2) ** 2, 0, None))
    np.testing.assert_allclose(clust_out[0], expected, atol=2e-3)  # float32 + sqrt near 0


def test_get_clust_default_n_components_is_round_log2_nrows_plus_one(clust_out, block_df):
    # 80 metacells -> round(log2(80)=6.32)=6, +1 = 7. Based on ROWS, not genes.
    assert clust_out[1].shape == (block_df.shape[1], 7)


def test_get_clust_recovers_planted_blocks(clust_out, block_data):
    df, truth = block_data
    labels = clust_out[2].labels_
    assert adjusted_rand_score(_truth_vec(df, truth), labels) > 0.9


def test_get_clust_is_deterministic_for_fixed_seed(block_df):
    kw = dict(min_clust_size=10, min_samples=3, n_neighbors=10, hdbscan_n_jobs=1, random_state=7)
    e1 = get_clust(block_df, **kw)[1]
    e2 = get_clust(block_df, **kw)[1]
    np.testing.assert_allclose(e1, e2)


def test_get_clust_clusterer_has_prediction_data_and_outlier_scores(clust_out):
    clusterer = clust_out[2]
    assert clusterer.prediction_data_ is not None
    assert len(clusterer.outlier_scores_) == 90


# ----------------------------------------------------- hierarchy / recondense
@pytest.fixture(scope="module")
def hier(block_df):
    return get_clust_hierarchy(block_df, min_samples=3, n_neighbors=10, hdbscan_n_jobs=1,
                               base_min_cluster_size=5)


def test_hierarchy_returns_fitted_clusterer_without_prediction_data(hier):
    assert hasattr(hier, "single_linkage_tree_")
    assert hier.prediction_data is False
    assert len(hier.labels_) == 90


def test_recondense_at_fit_size_reproduces_fit_labels(hier):
    np.testing.assert_array_equal(recondense_labels(hier, min_cluster_size=5), hier.labels_)


def test_recondense_recovers_blocks_and_has_one_label_per_gene(hier, block_data):
    df, truth = block_data
    labels = recondense_labels(hier, min_cluster_size=10)
    assert labels.shape == (90,)
    assert adjusted_rand_score(_truth_vec(df, truth), labels) > 0.9


def test_recondense_min_cluster_size_larger_than_any_cluster_gives_all_noise(hier):
    # blocks have 30 genes; asking for >= 40 can't produce a cluster (allow_single_cluster=False)
    labels = recondense_labels(hier, min_cluster_size=40)
    assert set(labels) == {-1}


def test_recondense_does_not_change_the_fitted_tree(hier):
    before = hier.single_linkage_tree_.to_numpy().copy()
    recondense_labels(hier, 5)
    recondense_labels(hier, 25)
    np.testing.assert_array_equal(hier.single_linkage_tree_.to_numpy(), before)


def test_recondense_cluster_count_never_grows_when_min_size_grows(hier):
    counts = []
    for m in (3, 10, 25, 40):
        lab = recondense_labels(hier, m)
        counts.append(len(set(lab) - {-1}))
    assert counts == sorted(counts, reverse=True)


def test_hierarchy_n_neighbors_default_uses_base_min_cluster_size(block_df):
    # no n_neighbors given -> 2*base_min_cluster_size = 10 neighbours; just must run
    c = get_clust_hierarchy(block_df, min_samples=2, hdbscan_n_jobs=1, base_min_cluster_size=5)
    assert len(c.labels_) == 90


# ----------------------------------------------- recondense_labels (coarse cut)
@pytest.fixture(scope="module")
def uneven():
    """blocks of 10 / 30 / 30 genes: a coarse cut at 20 must drop the 10-gene block."""
    df, truth = make_block_expression(n_samples=80, block_sizes=(10, 30, 30), seed=11)
    clusterer = get_clust_hierarchy(df, min_samples=3, n_neighbors=10, hdbscan_n_jobs=1,
                                    base_min_cluster_size=5)
    return df, truth, clusterer


def test_coarse_cut_returns_integer_labels(uneven):
    df, _, clusterer = uneven
    merged = recondense_labels(clusterer, 20)
    # returns the INTEGER label array (HDBSCAN-native -1 included); the caller prefixes
    assert isinstance(merged, np.ndarray) and merged.dtype.kind == "i"
    assert merged.shape == (df.columns.size,) and merged.min() >= -1


def test_merge_coarse_cut_absorbs_undersized_block_into_a_neighbour(uneven):
    """Fine cut (min size 5) sees 3 modules; the coarse cut (20) cannot keep the
    10-gene block on its own, so it is merged into another module: 3 -> 2 labels."""
    df, truth, clusterer = uneven
    fine = recondense_labels(clusterer, 5)
    merged = recondense_labels(clusterer, 20)
    assert len(set(fine) - {-1}) == 3
    assert len(set(merged) - {-1}) == 2
    small = [i for i, g in enumerate(df.columns) if truth[g] == 0]
    assert len(set(merged[small])) == 1  # block stays together


def test_merge_with_coarse_size_above_gene_count_yields_only_noise(uneven):
    df, _, clusterer = uneven
    merged = recondense_labels(clusterer, 100)
    assert set(merged) == {-1}


def test_merged_labels_are_unions_of_fine_labels(uneven):
    """Documented guarantee: every fine FGM lands wholly inside one merged label."""
    df, _, clusterer = uneven
    fine = recondense_labels(clusterer, 5)
    merged = recondense_labels(clusterer, 20)
    for f in set(fine) - {-1}:
        assert len(set(merged[fine == f])) == 1


# ------------------------------------------------------------------ get_cgms
@pytest.fixture(scope="module")
def cgm_out(block_df):
    return get_cgms(block_df, min_clust_size=10, min_samples=3, n_neighbors=10)


def test_get_cgms_return_structure(cgm_out, block_df):
    dissim, embedding, modules_df, module_counts, clusterer = cgm_out
    assert dissim.shape == (90, 90) and embedding.shape[0] == 90
    assert list(modules_df.columns) == ["module", "core_module"]
    assert list(modules_df.index) == list(block_df.columns)
    assert {"module", "count"} <= set(module_counts.columns)
    assert module_counts["count"].sum() == 90


def test_get_cgms_label_scheme(cgm_out):
    modules_df = cgm_out[2]
    assert modules_df.module.str.fullmatch(r"module_-?\d+").all()
    assert modules_df.core_module.str.fullmatch(r"module_-?\d+").all()


def test_get_cgms_core_is_subset_of_module(cgm_out):
    m = cgm_out[2]
    assert ((m.core_module == m.module) | (m.core_module == "module_-1")).all()


def test_get_cgms_default_noise_method_none_has_no_noise_module(cgm_out):
    # soft argmax for every gene: no module_-1 in the soft assignment
    assert not (cgm_out[2].module == "module_-1").any()


def test_get_cgms_recovers_planted_blocks_among_kept_genes(cgm_out, block_data):
    df, truth = block_data
    m = cgm_out[2]
    keep = (m.module != "module_-1").to_numpy()
    assert adjusted_rand_score(_truth_vec(df, truth)[keep], m.module.to_numpy()[keep]) > 0.9


def test_get_cgms_deterministic(block_df, cgm_out):
    again = get_cgms(block_df, min_clust_size=10, min_samples=3, n_neighbors=10)[2]
    pd.testing.assert_frame_equal(again, cgm_out[2])


# ------------------------------------------------------------ get_fgms_from_cgm
def _stub_shortlist(monkeypatch, shortlist):
    """Replace the Tier-1 bootstrap search by a fixed result, so the wiring of
    get_fgms_from_cgm is tested without its cost. get_fgms_from_cgm imports the
    function lazily, so patching the module works."""
    monkeypatch.setattr(po, "select_attenuation_params", lambda *a, **k: shortlist)


def _cand(corr_thr=0.9):
    return {"corr_thr": corr_thr, "ings": ["b0_g0", "b0_g1", "b0_g2", "b0_g3"], "n_ings": 4,
            "ings_fraction": 4 / 90, "stability": 1.0}


def test_fgms_fallback_to_raw_expression_when_no_ings(monkeypatch, block_df):
    _stub_shortlist(monkeypatch, [])
    sub, emb_raw, emb_norm = get_fgms_from_cgm(
        block_df, UMAP, "module_0", optimize_clust_params=False, hdbscan_n_jobs=1,
        run_signal_attenuation=True,
    )
    assert list(sub.index) == list(block_df.columns)
    # no normalization happened: both embeddings come from identical data/params
    np.testing.assert_allclose(emb_raw, emb_norm)


def test_fgms_output_structure_no_optimization(monkeypatch, block_df):
    _stub_shortlist(monkeypatch, [_cand()])
    sub, emb_raw, emb_norm = get_fgms_from_cgm(
        block_df, UMAP, "module_7", optimize_clust_params=False, hdbscan_n_jobs=1,
        run_signal_attenuation=True,
    )
    assert list(sub.columns) == ["module", "module_core", "merged_module", "merged_module_core",
                                 "kme", "kme_qval"]
    assert emb_raw.shape == emb_norm.shape == (90, 4)
    # kME-flagged genes are the single noise module, in the fine and the merged labels alike
    for col in ("module", "merged_module"):
        assert (sub[col].str.startswith("module_7_") | (sub[col] == "module_-1")).all()
    # soft assignment: the only fine noise is from the kME test
    np.testing.assert_array_equal(sub.module == "module_-1", sub.merged_module == "module_-1")


def test_fgms_core_labels_subset_of_fine_labels(monkeypatch, block_df):
    _stub_shortlist(monkeypatch, [_cand()])
    sub, _, _ = get_fgms_from_cgm(block_df, UMAP, "module_7", False, hdbscan_n_jobs=1,
                                  run_signal_attenuation=True)
    assert ((sub.module_core == sub.module) | (sub.module_core == "module_-1")).all()


def test_fgms_with_optimization_recovers_planted_blocks(monkeypatch, block_data, block_pathways):
    df, truth = block_data
    _stub_shortlist(monkeypatch, [_cand()])
    sub, _, _ = get_fgms_from_cgm(
        df, UMAP, "module_0", optimize_clust_params=True,
        min_clust_frac_lst=[0.1, 0.2], min_samples_lst=[2], merge_size_multiplier_lst=[1.5, 2.0],
        gene_pathway_dict=block_pathways, hdbscan_n_jobs=1, run_signal_attenuation=True,
    )
    assert adjusted_rand_score(_truth_vec(df, truth), sub.merged_module) > 0.9


def test_fgms_tier2_picks_candidate_with_higher_knowledge_score(monkeypatch, block_data, block_pathways):
    """Two candidates: one normalizes to real expression (blocks recoverable), the other
    to pure noise; the unattenuated input is noise too. The Tier-2 loop must keep the
    informative one -> merged modules match the planted blocks. The regression is stubbed per
    candidate (identified by its INGS count). hdbscan noise method: no kME on the noise input."""
    import scnestedwgcna.clustering as cl
    df, truth = block_data
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(np.exp(rng.normal(size=df.shape)), index=df.index, columns=df.columns)
    good, bad = _cand(0.9), _cand(0.95)
    bad["ings"] = ["b0_g0", "b0_g1"]
    _stub_shortlist(monkeypatch, [bad, good])
    monkeypatch.setattr(cl, "attenuate_dominant_signal",
                        lambda d, ings, k=2.0, input_is_log=False: noise if len(ings) == 2 else df)
    sub, _, _ = get_fgms_from_cgm(
        noise, UMAP, "m", True, min_clust_frac_lst=[0.1], min_samples_lst=[2],
        merge_size_multiplier_lst=[1.5], gene_pathway_dict=block_pathways, hdbscan_n_jobs=1,
        noise_method="hdbscan", run_signal_attenuation=True,
    )
    assert adjusted_rand_score(_truth_vec(df, truth), sub.merged_module) > 0.9
    assert sub.attrs["attenuation"]["corr_thr"] == 0.9


def test_fgms_optimize_without_knowledge_source_raises(monkeypatch, block_df):
    _stub_shortlist(monkeypatch, [_cand()])
    with pytest.raises(ValueError, match="gene_network or gene_pathway_dict"):
        get_fgms_from_cgm(block_df, UMAP, "m", True, min_clust_frac_lst=[0.1],
                          min_samples_lst=[2], merge_size_multiplier_lst=[1.5], hdbscan_n_jobs=1)


@pytest.mark.slow
def test_fgms_real_tier1_search_end_to_end_small(block_df):
    """No stubbing: runs the real select_attenuation_params + regression."""
    sub, _, _ = get_fgms_from_cgm(block_df.iloc[:, :30], UMAP, "module_0", False, hdbscan_n_jobs=1,
                                  run_signal_attenuation=True)
    assert len(sub) == 30
    assert set(sub.attrs["attenuation"]) == {"corr_thr", "k", "n_ings", "knowledge_score"}


def test_fgms_integration_two_planted_modules_unstubbed(monkeypatch):
    """Real Tier 1 + regression + final fit on 2 planted modules; kME must be computed from the
    RAW expression (kme_noise is spied on and must receive the unmodified input)."""
    import scnestedwgcna.clustering as cl
    df, _ = make_block_expression(n_samples=60, block_sizes=(25, 25), seed=11)
    raw_before, seen = df.copy(), []
    real = cl.kme_noise
    monkeypatch.setattr(cl, "kme_noise", lambda expr, *a, **k: (seen.append(expr.copy()), real(expr, *a, **k))[1])
    sub, emb_raw, emb_norm = get_fgms_from_cgm(df, UMAP, "m", False, hdbscan_n_jobs=1, core=list(df.columns),
                                              run_signal_attenuation=True)
    assert list(sub.columns) == ["module", "module_core", "merged_module", "merged_module_core", "kme", "kme_qval"]
    att = sub.attrs["attenuation"]
    assert att["k"] == 2.0 and att["n_ings"] >= 2 and np.isnan(att["knowledge_score"])
    pd.testing.assert_frame_equal(df, raw_before)
    pd.testing.assert_frame_equal(seen[0], raw_before)
    assert sub.kme.notna().any()


def test_get_clust_embedding_equals_embed_dissim(block_df):
    from scnestedwgcna.clustering import _embed_dissim
    out = get_clust(block_df, min_clust_size=10, min_samples=3, n_neighbors=10, min_dist=0.05,
                    n_components=4, random_state=0, hdbscan_n_jobs=1)
    emb = out[1] if len(out) > 1 else None
    _, ref = _embed_dissim(block_df, 10, 0.05, 4, 0)
    assert emb is not None
    np.testing.assert_allclose(np.asarray(emb), ref, atol=1e-5)


def test_fgms_return_raw_embedding_false_gives_none_and_same_results(monkeypatch, block_df):
    _stub_shortlist(monkeypatch, [_cand()])
    sub_t, raw_t, norm_t = get_fgms_from_cgm(block_df, UMAP, "m", False, hdbscan_n_jobs=1,
                                             run_signal_attenuation=True)
    sub_f, raw_f, norm_f = get_fgms_from_cgm(block_df, UMAP, "m", False, hdbscan_n_jobs=1,
                                             return_raw_embedding=False, run_signal_attenuation=True)
    assert raw_f is None and raw_t.shape == (block_df.shape[1], UMAP["n_components"])
    pd.testing.assert_frame_equal(sub_t, sub_f)
    np.testing.assert_allclose(norm_t, norm_f)

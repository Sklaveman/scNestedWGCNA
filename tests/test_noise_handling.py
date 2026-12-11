"""Noise handling (prompt_v2.txt): CGM top-k pre-filter, FGM kME test, errode_clusters
robustness, get_cgms noise modes, merged-label assembly. Synthetic data, serial, n_jobs=1."""
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
import scnestedwgcna.parameter_optimization as po
from scnestedwgcna.cli import scnested_wgcna as rn
from scnestedwgcna import pipeline as pl, utils as ut, parameter_optimization as po
import scnestedwgcna.clustering as cl
from scnestedwgcna.clustering import (
    _assemble_merged_labels,
    get_cgms,
    get_fgms_from_cgm,
)
from scnestedwgcna.graph import errode_clusters
from scnestedwgcna.noise import kme_noise, topk_coexpression_filter
from scnestedwgcna.normalization import groups_from_metacell_names, normalize_metacell_counts
from scipy.stats import false_discovery_control

UMAP = {"n_neighbors": 10, "n_components": 4, "min_dist": 0.05}


# ----------------------------------------------------------------- helpers
def _modules(rng, n, sizes, noise=0.8):
    """n x sum(sizes) matrix, one latent factor per module (corr between genes ~ 1/(1+noise^2))."""
    parts = []
    for s in sizes:
        latent = rng.normal(size=(n, 1))
        parts.append(latent + noise * rng.normal(size=(n, s)))
    return np.hstack(parts)


def _sparsify(x, frac_zero=0.8):
    """Zero out the lowest `frac_zero` of each column (keeps monotone dependence)."""
    thr = np.quantile(x, frac_zero, axis=0)
    return np.where(x > thr, x - thr, 0.0)


def _shuffled(rng, x):
    return rng.permuted(x, axis=0)


def _df(x, prefix="g"):
    return pd.DataFrame(x, columns=[f"{prefix}{i}" for i in range(x.shape[1])],
                        index=[f"mc{i}" for i in range(x.shape[0])])


# ================================================== 1. pre-filter, planted structure
def test_prefilter_removes_null_genes_and_keeps_module_genes():
    rng = np.random.default_rng(1)
    mod = _modules(rng, 300, (40, 40, 40))
    null = rng.normal(size=(300, 60))
    out = topk_coexpression_filter(_df(np.hstack([mod, null])), n_perm=20)
    is_noise = out.is_noise.to_numpy()
    assert is_noise[120:].mean() > 0.7          # most null genes removed
    assert is_noise[:120].mean() < 0.05         # well under 10% of module genes removed
    assert list(out.columns) == ["topk_mean", "zero_frac", "sparsity_bin", "pval", "qval", "is_noise"]
    assert ((out[["pval", "qval"]] >= 0) & (out[["pval", "qval"]] <= 1)).all().all()


def test_prefilter_requires_more_genes_than_k():
    with pytest.raises(ValueError):
        topk_coexpression_filter(_df(np.random.default_rng(0).normal(size=(30, 5))), k=5)


# ========================================================== 2. pre-filter, sparsity
def test_prefilter_sparse_nulls_not_kept_more_than_dense_nulls():
    rng = np.random.default_rng(2)
    mod = _sparsify(_modules(rng, 300, (30, 30, 30), noise=0.5))
    sparse_null = _sparsify(rng.normal(size=(300, 40)))
    dense_null = rng.normal(size=(300, 40))
    x = np.hstack([mod, sparse_null, dense_null])
    out = topk_coexpression_filter(_df(x))
    kept = ~out.is_noise.to_numpy()
    assert out.zero_frac.iloc[90:130].mean() > 0.7 and out.zero_frac.iloc[130:].mean() < 0.01
    # sparsity pooling: sparse nulls are not kept at a much higher rate than dense ones
    assert kept[90:130].mean() <= kept[130:].mean() + 0.2
    assert kept[:90].mean() > 0.7               # sparse module genes mostly kept


# ============================================================ 3. pre-filter, calibration
def test_prefilter_pure_shuffled_genes_kept_at_about_fdr():
    rng = np.random.default_rng(3)
    mod = _modules(rng, 300, (40, 40, 40))
    decoys = _shuffled(rng, np.hstack([mod, mod]))  # 240 pure shuffled copies
    fdr = 0.1
    out = topk_coexpression_filter(_df(np.hstack([mod, decoys])), fdr=fdr)
    kept_decoys = (~out.is_noise.to_numpy()[120:]).mean()
    # prompt evidence: keep rate ~ fdr; loose bound (p-values somewhat anticonservative)
    assert kept_decoys <= 0.25
    assert (~out.is_noise.to_numpy()[:120]).mean() > 0.9


# ================================================= 4. pre-filter, chunk invariance, zero variance
def test_prefilter_statistics_are_chunk_size_invariant():
    rng = np.random.default_rng(4)
    x = np.hstack([_modules(rng, 120, (20, 20)), rng.normal(size=(120, 30))])
    df = _df(x)
    ref = topk_coexpression_filter(df, chunk_size=1000)
    for cs in (7, 33):
        out = topk_coexpression_filter(df, chunk_size=cs)
        # float32 BLAS blocking differs between chunk sizes -> allclose, not ==
        for col in ("topk_mean", "pval", "qval"):
            assert np.allclose(ref[col], out[col], rtol=1e-4, atol=1e-5), (cs, col)
        assert (ref.is_noise == out.is_noise).all()


def test_prefilter_is_deterministic_for_fixed_seed():
    rng = np.random.default_rng(5)
    df = _df(np.hstack([_modules(rng, 100, (20,)), rng.normal(size=(100, 20))]))
    pd.testing.assert_frame_equal(topk_coexpression_filter(df), topk_coexpression_filter(df))


def test_prefilter_zero_variance_genes_are_noise_not_nan():
    rng = np.random.default_rng(6)
    x = np.hstack([_modules(rng, 150, (30, 30)), np.full((150, 2), 3.7)])  # constant, non-zero
    out = topk_coexpression_filter(_df(x))
    const = out.iloc[-2:]
    assert const.is_noise.all()
    assert not out[["topk_mean", "pval", "qval"]].isna().any().any()
    assert (const.pval == 1.0).all()


# ================================================================== 5. kme_noise
def _planted_with_nulls(seed=7, n=200, size=25, n_null=5):
    """3 modules of `size` genes + `n_null` shuffled genes per module carrying that module's label."""
    rng = np.random.default_rng(seed)
    mod = _modules(rng, n, (size,) * 3, noise=0.7)
    nulls = rng.normal(size=(n, 3 * n_null))
    x = np.hstack([mod, nulls])
    labels = np.array([m for m in range(3) for _ in range(size)] + [m for m in range(3) for _ in range(n_null)])
    is_null = np.r_[np.zeros(3 * size, bool), np.ones(3 * n_null, bool)]
    return _df(x), labels, is_null


def test_kme_noise_flags_nulls_and_keeps_module_genes():
    df, labels, is_null = _planted_with_nulls()
    out = kme_noise(df, labels)
    assert list(out.columns) == ["module", "kme", "pval", "qval", "is_noise"]
    assert out.is_noise[~is_null].mean() < 0.05
    assert out.is_noise[is_null].mean() > 0.7
    assert out.kme[~is_null].median() > 0.5 and out.kme[is_null].median() < 0.25


def test_kme_noise_clean_data_flags_few_genes():
    rng = np.random.default_rng(8)
    df = _df(_modules(rng, 200, (25, 25, 25), noise=0.7))
    labels = np.repeat([0, 1, 2], 25)
    assert kme_noise(df, labels).is_noise.mean() < 0.05


def test_kme_noise_untested_and_minus_one_genes_are_nan_and_not_noise():
    df, labels, is_null = _planted_with_nulls()
    tested = np.ones(len(labels), bool)
    tested[[0, 1, 30, 76]] = False
    labels = labels.copy()
    labels[[5, 6]] = -1
    out = kme_noise(df, labels, tested=tested)
    untested = ~tested | (labels == -1)
    assert out.loc[untested, ["kme", "pval", "qval"]].isna().all().all()
    assert not out.is_noise[untested].any()
    # BH runs over the tested genes of this call only
    ok = ~untested
    np.testing.assert_allclose(out.qval[ok], false_discovery_control(out.pval[ok].to_numpy()))


def test_kme_noise_extra_minus_one_genes_do_not_change_other_results():
    df, labels, _ = _planted_with_nulls()
    rng = np.random.default_rng(9)
    extra = pd.DataFrame(rng.normal(size=(df.shape[0], 10)), index=df.index,
                         columns=[f"x{i}" for i in range(10)])
    base = kme_noise(df, labels)
    both = kme_noise(pd.concat([df, extra], axis=1), np.r_[labels, -np.ones(10, int)])
    pd.testing.assert_frame_equal(base, both.iloc[: len(base)])
    assert both.iloc[len(base):].is_noise.sum() == 0


def test_kme_noise_modules_below_four_genes_are_untestable():
    rng = np.random.default_rng(10)
    df = _df(np.hstack([_modules(rng, 100, (20,)), rng.normal(size=(100, 3)), rng.normal(size=(100, 4))]))
    labels = np.r_[np.zeros(20, int), np.full(3, 1), np.full(4, 2)]
    out = kme_noise(df, labels)
    small = out.iloc[20:23]
    assert small.kme.isna().all() and small.pval.isna().all() and not small.is_noise.any()
    assert (small.module == 1).all()          # label left as is
    assert out.iloc[23:].kme.notna().all()    # exactly 4 genes is testable


def test_kme_noise_zero_variance_gene_is_noise_with_nan_stats():
    rng = np.random.default_rng(11)
    x = np.hstack([_modules(rng, 100, (10,)), np.full((100, 1), 2.0)])
    out = kme_noise(_df(x), np.zeros(11, int))
    assert out.is_noise.iloc[-1] and np.isnan(out.kme.iloc[-1])
    assert not out.is_noise.iloc[:10].any()


def test_kme_noise_pvalues_of_shuffled_genes_are_roughly_uniform():
    rng = np.random.default_rng(12)
    n = 200
    real = _modules(rng, n, (40,), noise=0.7)
    nulls = rng.normal(size=(n, 400))    # independent of the LOO eigengene -> exact null
    out = kme_noise(_df(np.hstack([real, nulls])), np.zeros(440, int))
    p = out.pval.iloc[40:].to_numpy()
    assert 0.02 <= (p < 0.05).mean() <= 0.09     # expected 0.05, binomial sd ~0.011
    assert 0.35 <= (p < 0.5).mean() <= 0.65


def test_kme_noise_is_deterministic():
    df, labels, _ = _planted_with_nulls()
    pd.testing.assert_frame_equal(kme_noise(df, labels), kme_noise(df, labels))


# ================================================= 6. small constituent of a merged module
def _large_plus_small(seed=13, n=200):
    rng = np.random.default_rng(seed)
    big = _modules(rng, n, (30,), noise=0.6)
    small = _modules(rng, n, (8,), noise=0.6)    # different latent signal
    df = _df(np.hstack([big, small]))
    fine = np.r_[np.zeros(30, int), np.ones(8, int)]
    return df, fine


def test_small_fine_module_genes_kept_when_tested_against_fine_eigengene():
    df, fine = _large_plus_small()
    by_fine = kme_noise(df, fine)
    assert not by_fine.is_noise.iloc[30:].any()
    # contrast: tested against the merged (single) eigengene they would be flagged
    by_merged = kme_noise(df, np.zeros(38, int))
    assert by_merged.is_noise.iloc[30:].mean() > 0.5


def _line_dissim(x):
    return np.sqrt(1 - np.corrcoef(x.T) ** 2)


def test_assemble_passes_raw_expr_fine_labels_and_tested_mask_to_kme_noise(monkeypatch):
    df, fine = _large_plus_small()
    merged = np.zeros(38, int)
    merged[[3, 4]] = -1                       # native noise in the merged labelling
    calls = []

    def stub(expr_df, labels, tested=None, fdr=None, min_kme=None):
        calls.append({"expr": expr_df, "labels": np.asarray(labels), "tested": tested,
                      "fdr": fdr, "min_kme": min_kme})
        return pd.DataFrame({"module": labels, "kme": 0.9, "pval": 0.001, "qval": 0.002,
                             "is_noise": False}, index=expr_df.columns)

    monkeypatch.setattr(cl, "kme_noise", stub)
    _assemble_merged_labels(merged, fine, df, _line_dissim(df.values), "p",
                            noise_method="kme", kme_fdr=0.01, kme_min=0.4)
    c = calls[0]
    assert c["expr"] is df
    np.testing.assert_array_equal(c["labels"], fine)
    np.testing.assert_array_equal(c["tested"], merged != -1)
    assert c["fdr"] == 0.01 and c["min_kme"] == 0.4


def test_assemble_keeps_small_fine_module_genes_in_merged_labels():
    df, fine = _large_plus_small()
    merged = np.zeros(38, int)                # one merged module = union of both fine modules
    out = _assemble_merged_labels(merged, fine, df, _line_dissim(df.values), "p")
    assert (out.merged_module.iloc[30:] == "p_0").all()
    assert out.kme.notna().all()


def test_assemble_sets_flagged_genes_to_noise_without_mutating_fine_input(monkeypatch):
    df, fine = _large_plus_small()
    flagged = np.zeros(38, bool)
    flagged[[0, 31]] = True
    monkeypatch.setattr(cl, "kme_noise", lambda expr_df, labels, tested=None, fdr=0.05, min_kme=0.3:
                        pd.DataFrame({"module": labels, "kme": 0.5, "pval": 0.1, "qval": 0.2,
                                      "is_noise": flagged}, index=expr_df.columns))
    fine_before = fine.copy()
    out = _assemble_merged_labels(np.zeros(38, int), fine, df, _line_dissim(df.values), "p")
    assert out.merged_module.iloc[[0, 31]].tolist() == ["module_-1", "module_-1"]
    assert (out.merged_module_core.iloc[[0, 31]] == "module_-1").all()
    assert (out.merged_module.drop(df.columns[[0, 31]]) == "p_0").all()
    np.testing.assert_array_equal(fine, fine_before)   # the caller applies the calls to fine


def _stub_shortlist(monkeypatch, normalized=None):
    """Fixed Tier-1 shortlist; if `normalized` is given, the regression returns it
    (deliberately different from the raw expression)."""
    monkeypatch.setattr(po, "select_attenuation_params", lambda *a, **k: [
        {"corr_thr": 0.9, "ings": ["b0_g0", "b0_g1", "b0_g2"], "n_ings": 3,
         "ings_fraction": 0.1, "stability": 1.0}])
    if normalized is not None:
        monkeypatch.setattr(cl, "attenuate_dominant_signal", lambda df, ings, k=2.0, input_is_log=False: normalized)


def _fine_ints(series, parent):
    return series.str.replace(f"{parent}_", "", regex=False).astype(int).to_numpy()


def test_get_fgms_from_cgm_calls_kme_noise_with_raw_expr_fine_labels_and_tested_mask(
        monkeypatch, block_df):
    # normalized expression is deliberately different from the raw one
    normalized = block_df.rank(axis=0)
    _stub_shortlist(monkeypatch, normalized)
    calls = []

    def stub(expr_df, labels, tested=None, fdr=None, min_kme=None):
        calls.append({"expr": expr_df.copy(), "labels": np.asarray(labels).copy(),
                      "tested": np.asarray(tested).copy(), "fdr": fdr, "min_kme": min_kme})
        return pd.DataFrame({"module": labels, "kme": 0.9, "pval": 0.01, "qval": 0.01,
                             "is_noise": False}, index=expr_df.columns)

    monkeypatch.setattr(cl, "kme_noise", stub)
    sub, _, _ = get_fgms_from_cgm(block_df, UMAP, "p", False, hdbscan_n_jobs=1,
                                  kme_fdr=0.02, kme_min=0.25, run_signal_attenuation=True)
    c = calls[0]
    pd.testing.assert_frame_equal(c["expr"], block_df)              # raw, not normalized
    np.testing.assert_array_equal(c["labels"], _fine_ints(sub.module, "p"))   # FINE labels
    np.testing.assert_array_equal(c["tested"], _fine_ints(sub.merged_module, "p") != -1)
    assert c["fdr"] == 0.02 and c["min_kme"] == 0.25
    assert (sub.kme == 0.9).all()


# ================================================================ 7. errode_clusters
def _dissim_two_blocks():
    n = 10
    d = np.full((n, n), 1.0)
    for blk in (range(0, 5), range(5, 10)):
        for i in blk:
            for j in blk:
                d[i, j] = 0.1
    for loose, blk in ((4, range(0, 5)), (9, range(5, 10))):
        for j in blk:
            if j != loose:
                d[loose, j] = d[j, loose] = 0.8
    np.fill_diagonal(d, 0.0)
    return d


def test_errode_normal_case_unchanged():
    out = errode_clusters(np.array([0] * 5 + [1] * 5), _dissim_two_blocks())
    np.testing.assert_array_equal(out, [0, 0, 0, 0, -1, 1, 1, 1, 1, -1])


def test_errode_singleton_integer_cluster_becomes_noise():
    out = errode_clusters(np.array([0] * 5 + [1] * 4 + [2]), _dissim_two_blocks())
    assert out[9] == -1 and out[0] == 0 and out[5] == 1


def test_errode_singleton_string_cluster_becomes_string_noise():
    labels = np.array(["a"] * 9 + ["b"], dtype=object)
    out = errode_clusters(labels, _dissim_two_blocks())
    assert out[9] == "-1" and out[0] == "a"


def test_errode_gapped_integer_labels():
    out = errode_clusters(np.array([0] * 5 + [3] * 5), _dissim_two_blocks())   # labels 1, 2 empty
    assert out[0] == 0 and out[5] == 3 and out[4] == -1 and out[9] == -1


def test_errode_emptied_cluster_by_noise_calls():
    # cluster 1 emptied (all its genes set to -1): must not crash
    out = errode_clusters(np.array([0] * 5 + [-1] * 5 + [], dtype=int), _dissim_two_blocks())
    assert (out[5:] == -1).all() and out[0] == 0


def test_errode_all_noise():
    out = errode_clusters(np.full(10, -1), _dissim_two_blocks())
    np.testing.assert_array_equal(out, np.full(10, -1))


def test_errode_prefixed_noise_string_cluster_is_not_a_special_case_of_input():
    # all genes noise as strings: every cluster "p_-1" is eroded like any cluster (string path
    # is why _assemble_merged_labels erodes INTEGER labels instead)
    labels = np.array(["p_-1"] * 10, dtype=object)
    out = errode_clusters(labels, _dissim_two_blocks())
    assert set(out) <= {"p_-1", "-1"}


# ============================================================ 8. get_cgms noise modes
def test_get_cgms_none_has_no_noise_module_and_hdbscan_matches_native_noise(block_df):
    kw = dict(min_clust_size=10, min_samples=3, n_neighbors=10)
    m_none = get_cgms(block_df, **kw)[2]
    assert not (m_none.module == "module_-1").any()
    out = get_cgms(block_df, noise_method="hdbscan", **kw)
    m, clusterer = out[2], out[4]
    np.testing.assert_array_equal((m.module == "module_-1").to_numpy(), clusterer.labels_ == -1)
    kept = clusterer.labels_ != -1
    assert (m.module.to_numpy()[kept] == np.array([f"module_{l}" for l in clusterer.labels_[kept]])).all()


def test_get_cgms_invalid_noise_method_raises(block_df):
    with pytest.raises(ValueError):
        get_cgms(block_df, min_clust_size=10, min_samples=3, n_neighbors=10, noise_method="bogus")


def test_get_cgms_q_thresh_is_removed(block_df):
    with pytest.raises(TypeError):
        get_cgms(block_df, min_clust_size=10, min_samples=3, n_neighbors=10, q_thresh=1.0)


# ============================================================ 9. merged-core prefixes
def test_merged_core_labels_are_prefixed_ints_never_bare_minus_one():
    d = _dissim_two_blocks()
    merged = np.array([0] * 5 + [1] * 4 + [-1])     # native noise + loose genes eroded from cores
    cols = [f"g{i}" for i in range(10)]
    expr = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 10)), columns=cols)
    out = _assemble_merged_labels(merged, merged, expr, d, "cgm_3", noise_method="hdbscan")
    for col in ("merged_module", "merged_module_core"):
        assert out[col].str.fullmatch(r"cgm_3_\d+|module_-1").all()
    assert out.merged_module_core.iloc[4] == "module_-1"       # eroded gene
    assert out.merged_module_core.iloc[9] == "module_-1"       # native noise stays noise
    assert out.merged_module.iloc[9] == "module_-1"
    assert "-1" not in set(out.merged_module_core)


@pytest.mark.parametrize("name", ["module_3", "p", "cgm_3_7"])
def test_prefix_maps_minus_one_to_single_noise_module(name):
    assert ut._prefix(name, np.array([0, -1, 2])) == [f"{name}_0", "module_-1", f"{name}_2"]


def test_assemble_rejects_unknown_noise_method():
    with pytest.raises(ValueError):
        _assemble_merged_labels(np.zeros(2, int), np.zeros(2, int), pd.DataFrame(np.zeros((3, 2))),
                                np.zeros((2, 2)), "p", noise_method="bogus")


# =============================================================== 10. noise method "hdbscan"
def test_assemble_hdbscan_reproduces_plain_merged_labels_with_core_on_integers():
    d = _dissim_two_blocks()
    merged = np.array([0] * 5 + [1] * 4 + [-1])
    expr = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 10)),
                        columns=[f"g{i}" for i in range(10)])
    out = _assemble_merged_labels(merged, merged, expr, d, "p", noise_method="hdbscan")
    assert out.merged_module.tolist() == [f"p_{l}" if l >= 0 else "module_-1" for l in merged]
    assert out.merged_module_core.tolist() == [f"p_{l}" if l >= 0 else "module_-1" for l in errode_clusters(merged, d)]
    assert out.kme.isna().all() and out.kme_qval.isna().all()


def test_fallback_dataframe_columns_match_real_output_and_concat_stays_aligned(monkeypatch, block_df):
    _stub_shortlist(monkeypatch)
    real, _, _ = get_fgms_from_cgm(block_df.iloc[:, :40], UMAP, "module_0", False, hdbscan_n_jobs=1,
                                   run_signal_attenuation=True)
    monkeypatch.setattr(pl, "get_fgms_from_cgm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    _, fallback, err, norm = pl._process_cgm("module_1", block_df.iloc[:, 40:], [], UMAP, False, [0.1], [1.5],
                                       None, 1)
    assert err == "RuntimeError: boom"
    assert all(np.isnan(v) for v in norm.values())
    assert list(fallback.columns) == list(real.columns)
    both = pd.concat([real, fallback])
    assert both.shape == (90, real.shape[1])
    assert not both[["module", "module_core", "merged_module", "merged_module_core"]].isna().any().any()
    assert both.kme.iloc[40:].isna().all()


def test_get_fgms_hdbscan_fine_labels_are_native_and_kme_noise_matches_merged(monkeypatch, block_df):
    _stub_shortlist(monkeypatch)
    seen = []
    real = cl.get_clust
    monkeypatch.setattr(cl, "get_clust", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    kw = dict(hdbscan_n_jobs=1, run_signal_attenuation=True)
    kme_df, _, _ = get_fgms_from_cgm(block_df, UMAP, "p", False, **kw)
    hdb_df, _, _ = get_fgms_from_cgm(block_df, UMAP, "p", False, noise_method="hdbscan", **kw)
    native = seen[1][2].labels_                     # clusterer of the hdbscan call
    # hdbscan: fine module is the native HDBSCAN labelling (-1 -> module_-1), no kME
    np.testing.assert_array_equal((hdb_df.module == "module_-1").to_numpy(), native == -1)
    assert (hdb_df.module[native != -1].to_numpy() == np.array([f"p_{l}" for l in native[native != -1]])).all()
    assert hdb_df.kme.isna().all() and hdb_df.kme_qval.isna().all()
    assert hdb_df.merged_module.str.fullmatch(r"p_\d+|module_-1").all()
    # kme: soft labels, so every gene is tested and noise is the same in fine and merged
    np.testing.assert_array_equal(kme_df.module == "module_-1", kme_df.merged_module == "module_-1")
    assert kme_df.kme.notna().any()


def test_get_fgms_kme_calls_set_fine_noise_before_core_erosion(monkeypatch, block_df):
    flagged = np.zeros(block_df.shape[1], bool)
    flagged[[0, 1, 2, 3, 31, 60]] = True
    soft, fits, eroded = [], [], []

    def stub(expr_df, labels, tested=None, fdr=None, min_kme=None):
        soft.append(np.asarray(labels).copy())
        return pd.DataFrame({"module": labels, "kme": 0.5, "pval": 0.1, "qval": 0.2,
                             "is_noise": flagged}, index=expr_df.columns)

    real = cl.get_clust
    monkeypatch.setattr(cl, "get_clust", lambda *a, **k: fits.append(real(*a, **k)) or fits[-1])
    monkeypatch.setattr(cl, "kme_noise", stub)
    monkeypatch.setattr(cl, "errode_clusters",
                        lambda labels, d: eroded.append(np.array(labels)) or errode_clusters(labels, d))
    df, _, _ = get_fgms_from_cgm(block_df, UMAP, "p", False, hdbscan_n_jobs=1,
                                 return_raw_embedding=False)
    fine, dissim = soft[0], fits[0][0]
    assert (fine != -1).all()                         # precondition: only the stub makes noise
    post = np.where(flagged, -1, fine)
    for col in ("module", "merged_module", "module_core"):
        assert (df[col][flagged] == "module_-1").all()
    for col in ("module", "merged_module"):
        np.testing.assert_array_equal(df[col] == "module_-1", flagged)
    assert df.module.tolist() == ut._prefix("p", post)
    # erosion never sees the pre-noise labels (eroding then masking can give the same core here)
    assert any(np.array_equal(e, post) for e in eroded)
    assert not any(np.array_equal(e, fine) for e in eroded)
    assert df.module_core.tolist() == ut._prefix("p", errode_clusters(post, dissim))


def test_get_fgms_kme_permissive_thresholds_leave_no_merged_noise(monkeypatch, block_df):
    _stub_shortlist(monkeypatch)
    df, _, _ = get_fgms_from_cgm(block_df, UMAP, "p", False, hdbscan_n_jobs=1, kme_fdr=1.0, kme_min=-1.0,
                                 run_signal_attenuation=True)
    assert not (df.module == "module_-1").any()
    assert not (df.merged_module == "module_-1").any()


def test_invalid_noise_method_raises_in_get_fgms_from_cgm(block_df):
    with pytest.raises(ValueError, match="noise_method"):
        get_fgms_from_cgm(block_df, UMAP, "p", False, noise_method="none")


# ================================================== 11. recondense_soft_labels
@pytest.fixture(scope="module")
def soft_clusterer(block_df):
    return cl.get_clust(block_df, min_clust_size=5, min_samples=3, n_neighbors=10, hdbscan_n_jobs=1)[2]


def test_recondense_soft_labels_no_noise_and_agrees_with_hard_labels(soft_clusterer):
    soft = cl.recondense_soft_labels(soft_clusterer, 10)
    hard = cl.recondense_labels(soft_clusterer, 10)
    assert soft.shape == (90,) and (soft != -1).all()
    assert len(set(soft)) == len(set(hard) - {-1})        # same cluster count
    kept = hard != -1
    assert (soft[kept] == hard[kept]).mean() > 0.9        # same numbering on non-noise genes


def test_recondense_soft_labels_leaves_original_clusterer_unchanged(soft_clusterer):
    labels, soft_before = soft_clusterer.labels_.copy(), cl._soft_labels(soft_clusterer)
    cl.recondense_soft_labels(soft_clusterer, 25)
    np.testing.assert_array_equal(soft_clusterer.labels_, labels)
    np.testing.assert_array_equal(cl._soft_labels(soft_clusterer), soft_before)


def test_recondense_soft_labels_all_noise_when_no_cluster_selected(soft_clusterer):
    np.testing.assert_array_equal(cl.recondense_soft_labels(soft_clusterer, 1000), np.full(90, -1))


CUT_UMAP = dict(n_neighbors=8, min_dist=0.1, n_components=6)


@pytest.fixture(scope="module")
def differing_cuts():
    """400 genes of the example 1140 data, where soft labels at a coarse cut (8) depend on
    which cut (fine, 5) the clusterer was originally fit at under hdbscan 0.8.44."""
    path = ROOT / "examples" / "seacells_sum_1140.csv"
    if not path.exists():
        pytest.skip("examples/seacells_sum_1140.csv not available")
    counts = pd.read_csv(path, index_col=0)
    norm = normalize_metacell_counts(counts, groups_from_metacell_names(counts.index))[0]
    return norm.iloc[:, 500:900]


def test_recondense_soft_labels_equals_a_direct_fit_at_the_coarse_size(differing_cuts):
    kw = dict(min_samples=3, hdbscan_n_jobs=1, **CUT_UMAP)
    fine_fit = cl.get_clust(differing_cuts, min_clust_size=5, **kw)[2]
    coarse_fit = cl.get_clust(differing_cuts, min_clust_size=8, **kw)[2]
    expected = cl._soft_labels(coarse_fit)
    assert not np.array_equal(cl._soft_labels(fine_fit), expected)  # the two cuts really differ
    hierarchy = cl.get_clust_hierarchy(differing_cuts, base_min_cluster_size=5, **kw)
    for clusterer in (fine_fit, hierarchy):
        np.testing.assert_array_equal(cl.recondense_soft_labels(clusterer, 8), expected)


def test_soft_labels_agree_between_fit_and_recondense_when_no_cluster_is_selected(block_df):
    fit = cl.get_clust(block_df, min_clust_size=40, min_samples=3, n_neighbors=10, hdbscan_n_jobs=1)[2]
    np.testing.assert_array_equal(cl._soft_labels(fit), cl.recondense_soft_labels(fit, 40))
    np.testing.assert_array_equal(cl._soft_labels(fit), np.full(block_df.shape[1], -1))


@pytest.mark.parametrize("noise_method", ["kme", "hdbscan"])
def test_no_cluster_selected_labels_every_gene_noise_in_both_stages(block_df, noise_method):
    cgm = cl.get_cgms(block_df, min_clust_size=40, min_samples=3, n_neighbors=10,
                      noise_method="none" if noise_method == "kme" else "hdbscan")[2]
    assert (cgm == "module_-1").all().all()
    sub = cl.get_fgms_from_cgm(block_df, {"n_neighbors": 18, "n_components": 4, "min_dist": 0.05}, "m",
                               False, min_clust_size=40, hdbscan_n_jobs=1, noise_method=noise_method,
                               return_raw_embedding=False)[0]
    assert (sub[["module", "module_core", "merged_module", "merged_module_core"]] == "module_-1").all().all()


# ================================================== 12. _union_of_fine (merged = union of fine FGMs)
def test_union_of_fine_votes_whole_fine_clusters_into_one_coarse_cluster():
    fine = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    coarse = np.array([5, 5, 7, 7, 7, 9, 9, 9, 9])   # fine 0 is split by the coarse cut (2 vs 1)
    out = cl._union_of_fine(fine, coarse)
    np.testing.assert_array_equal(out, [5, 5, 5, 7, 7, 9, 9, 9, 9])
    # every fine cluster maps to exactly one merged cluster; never more merged than fine
    assert all(len(set(out[fine == f])) == 1 for f in np.unique(fine))
    assert len(set(out)) <= len(set(fine))


def test_union_of_fine_noise_rules_and_ties():
    fine = np.array([-1, -1, 0, 0, 1, 1, 2, 2])
    coarse = np.array([3, 3, -1, -1, 4, 6, 6, 4])    # fine 0: all coarse noise; fine 1/2: ties
    out = cl._union_of_fine(fine, coarse)
    np.testing.assert_array_equal(out, [-1, -1, -1, -1, 4, 4, 4, 4])  # tie -> smallest label


def test_get_fgms_merged_is_union_of_fine(monkeypatch, block_df):
    _stub_shortlist(monkeypatch)
    for method in ("kme", "hdbscan"):
        df, _, _ = get_fgms_from_cgm(block_df, UMAP, "p", False, hdbscan_n_jobs=1,
                                     noise_method=method, kme_fdr=1.0, kme_min=-1.0,
                                     run_signal_attenuation=True)
        merged = df.merged_module.where(df.merged_module != "module_-1")
        fine = df.module.where(df.module != "module_-1")
        # each fine FGM maps to at most one merged FGM, and merged <= fine in count
        assert (df.groupby(fine).merged_module.nunique() <= 1).all()
        assert merged.nunique() <= fine.nunique()

"""Unit tests for src/normalization.py (numpy/pandas only; no SEACells needed)."""
import numpy as np
import pandas as pd
import pytest

from scnestedwgcna.normalization import (
    DOMINANT_GENES_REGEX,
    celltype_aware_size_factors,
    groups_from_metacell_names,
    normalize_counts,
    normalize_seacells_adata,
    poscounts_size_factors,
)


def make_counts(n_per_group=(6, 6, 6), n_genes=120, seed=0, shift=None):
    """Poisson counts, metacells x genes, with per-group gene effects; returns (counts, groups)."""
    rng = np.random.default_rng(seed)
    base = rng.lognormal(3.0, 0.5, n_genes)
    rows, labels, idx = [], [], []
    for gi, n in enumerate(n_per_group):
        fc = np.exp(rng.normal(0, 0.3, n_genes))
        for j in range(n):
            depth = rng.uniform(0.7, 1.5)
            rows.append(rng.poisson(base * fc * depth * 10))
            labels.append(f"g{gi}")
            idx.append(f"g{gi}_MC{j:02d}")
    counts = pd.DataFrame(rows, index=idx, columns=[f"gene{i}" for i in range(n_genes)])
    return counts, pd.Series(labels, index=idx)


# ---------------- poscounts_size_factors ----------------

def test_poscounts_toy_ratio_is_two():
    sf = poscounts_size_factors([[10, 20, 30, 40, 100], [20, 40, 60, 80, 600]])
    assert sf[1] / sf[0] == pytest.approx(2.0, abs=1e-9)


def test_poscounts_geometric_mean_is_one():
    X = np.random.default_rng(1).poisson(20, size=(7, 40)) + 1
    sf = poscounts_size_factors(X)
    assert np.exp(np.log(sf).mean()) == pytest.approx(1.0, abs=1e-12)


def test_poscounts_scaling_one_sample_scales_ratio():
    X = np.random.default_rng(2).poisson(30, size=(6, 50)) + 1
    sf = poscounts_size_factors(X)
    X2 = X.astype(float)
    X2[2] *= 3.0
    sf2 = poscounts_size_factors(X2)
    # ratios vs every other sample (not absolute: geometric-mean rescale)
    others = [i for i in range(6) if i != 2]
    np.testing.assert_allclose((sf2[2] / sf2[others]) / (sf[2] / sf[others]), 3.0, rtol=1e-9)
    # reference shifts by the same factor for all genes, so other ratios are unchanged
    np.testing.assert_allclose(sf2[others] / sf2[others[0]], sf[others] / sf[others[0]], rtol=1e-9)


def test_poscounts_equals_median_of_ratios_without_zeros_up_to_constant():
    X = np.random.default_rng(3).poisson(40, size=(5, 60)).astype(float) + 1
    logref = np.log(X).mean(axis=0)
    mor = np.exp(np.median(np.log(X) - logref, axis=1))
    mor = mor / np.exp(np.log(mor).mean())
    np.testing.assert_allclose(poscounts_size_factors(X), mor, rtol=1e-9)


def test_poscounts_with_zeros_everywhere_is_finite_positive():
    rng = np.random.default_rng(4)
    X = rng.poisson(10, size=(6, 30)).astype(float) + 1
    for j in range(30):  # every gene has at least one zero
        X[j % 6, j] = 0
    sf = poscounts_size_factors(X)
    assert np.isfinite(sf).all() and (sf > 0).all()


def test_poscounts_permutation_behaviour():
    rng = np.random.default_rng(5)
    X = rng.poisson(10, size=(6, 40)).astype(float)
    X[X < 3] = 0
    X[:, 0] += 5  # keep samples positive somewhere
    sf = poscounts_size_factors(X)
    rp, cp = rng.permutation(6), rng.permutation(40)
    np.testing.assert_allclose(poscounts_size_factors(X[rp]), sf[rp], rtol=1e-12)
    np.testing.assert_allclose(poscounts_size_factors(X[:, cp]), sf, rtol=1e-12)


# ---------------- celltype_aware_size_factors ----------------

def test_single_group_equals_poscounts_on_filtered_genes():
    counts, groups = make_counts(n_per_group=(8,))
    sf, scale = celltype_aware_size_factors(counts, groups, min_mean=5.0)
    kept = counts.loc[:, counts.mean() >= 5.0]
    assert kept.shape[1] >= 50
    np.testing.assert_allclose(sf.values, poscounts_size_factors(kept.values), rtol=1e-9)
    assert scale.iloc[0] == pytest.approx(1.0)


def test_group_of_one_metacell_gets_within_factor_one_and_finite_final():
    counts, groups = make_counts(n_per_group=(6, 6, 1))
    sf, scale = celltype_aware_size_factors(counts, groups, min_mean=0)
    single = counts.index[groups == "g2"][0]
    assert np.isfinite(sf[single]) and sf[single] > 0
    # within-group factor 1: recompute the unrescaled product and check the single one used 1
    within = pd.Series(1.0, index=counts.index)
    for g in ("g0", "g1"):
        m = counts.index[groups == g]
        within[m] = poscounts_size_factors(counts.loc[m].values)
    raw = within * groups.map(scale)
    np.testing.assert_allclose(sf.values, (raw / np.exp(np.log(raw).mean())).values, rtol=1e-9)


def test_scaling_a_whole_group_scales_its_factors_relative_to_other_groups():
    counts, groups = make_counts()
    sf, _ = celltype_aware_size_factors(counts, groups, min_mean=0)
    c2 = counts.copy()
    in_g1 = (groups == "g1").values
    c2.loc[in_g1] = c2.loc[in_g1] * 3
    sf2, _ = celltype_aware_size_factors(c2, groups, min_mean=0)
    rel = sf2 / sf
    np.testing.assert_allclose(rel[in_g1].values / rel[~in_g1].values.mean(), 3.0, rtol=1e-6)
    np.testing.assert_allclose(rel[~in_g1].values, rel[~in_g1].values[0], rtol=1e-9)


def test_scaling_one_metacell_scales_only_its_factor():
    counts, groups = make_counts()
    sf, _ = celltype_aware_size_factors(counts, groups, min_mean=0)
    target = counts.index[3]
    c2 = counts.copy()
    c2.loc[target] = c2.loc[target] * 4
    sf2, _ = celltype_aware_size_factors(c2, groups, min_mean=0)
    others = counts.index.drop(target)
    np.testing.assert_allclose((sf2[target] / sf2[others]) / (sf[target] / sf[others]), 4.0, rtol=1e-6)
    np.testing.assert_allclose(sf2[others] / sf2[others[0]], sf[others] / sf[others[0]], rtol=1e-6)


def test_order_invariance():
    counts, groups = make_counts()
    sf, scale = celltype_aware_size_factors(counts, groups, min_mean=1.0)
    perm = np.random.default_rng(0).permutation(len(counts))
    sf2, scale2 = celltype_aware_size_factors(counts.iloc[perm], groups.iloc[perm], min_mean=1.0)
    np.testing.assert_allclose(sf2.loc[sf.index].values, sf.values, rtol=1e-9)
    np.testing.assert_allclose(scale2.loc[scale.index].values, scale.values, rtol=1e-9)


def test_groups_order_may_differ_from_counts_order():
    counts, groups = make_counts()
    sf, _ = celltype_aware_size_factors(counts, groups)
    sf2, _ = celltype_aware_size_factors(counts, groups.iloc[::-1])
    np.testing.assert_allclose(sf2.loc[sf.index].values, sf.values, rtol=1e-9)


REGEX_GENES = ["MT-ND1", "mt-Nd1", "RPS3", "Rps3", "RPL13", "Rpl13", "HBB", "Hbb-bs",
               "IGKC", "Igkc", "RPS6KA1", "ACTB", "Gapdh"]
# RPS6KA1 matches RP[SL]\d (known imperfection); ACTB and Gapdh do not.
REGEX_EXPECTED_EXCLUDED = set(REGEX_GENES[:11])


def test_dominant_regex_excludes_expected_names_from_estimation():
    counts, groups = make_counts(n_genes=70)
    renamed = list(counts.columns)
    renamed[:13] = REGEX_GENES
    counts.columns = renamed
    # make the 13 named genes extreme and group-specific so they would matter if used
    counts.loc[groups == "g0", REGEX_GENES] *= 50

    sf_rx, _ = celltype_aware_size_factors(counts, groups, min_mean=0, exclude_regex=DOMINANT_GENES_REGEX)
    expected_kept = counts.drop(columns=sorted(REGEX_EXPECTED_EXCLUDED))
    sf_manual, _ = celltype_aware_size_factors(expected_kept, groups, min_mean=0)
    np.testing.assert_allclose(sf_rx.values, sf_manual.values, rtol=1e-12)
    # and ACTB/Gapdh really were used: dropping them too changes the result
    sf_all_dropped, _ = celltype_aware_size_factors(expected_kept.drop(columns=["ACTB", "Gapdh"]), groups, min_mean=0)
    assert not np.allclose(sf_rx.values, sf_all_dropped.values, rtol=1e-12)


def test_min_mean_removes_low_genes_from_estimation_but_output_keeps_all_genes():
    counts, groups = make_counts(n_genes=120)
    counts.iloc[:, :10] = 0
    counts.iloc[0, :10] = 1  # nonzero total per gene but mean < 1
    sf, _ = celltype_aware_size_factors(counts, groups, min_mean=1.0)
    sf_manual, _ = celltype_aware_size_factors(counts.iloc[:, 10:], groups, min_mean=0)
    np.testing.assert_allclose(sf.values, sf_manual.values, rtol=1e-12)
    out = normalize_counts(counts, sf)
    assert list(out.columns) == list(counts.columns)


@pytest.mark.parametrize("what", ["index", "nan", "negative", "zero_total", "few_genes"])
def test_validation_errors(what):
    counts, groups = make_counts()
    if what == "index":
        with pytest.raises(ValueError, match="same metacells"):
            celltype_aware_size_factors(counts, groups.iloc[:-1])
        return
    if what == "nan":
        counts = counts.astype(float)
        counts.iloc[0, 0] = np.nan
        match = "NaN"
    elif what == "negative":
        counts.iloc[0, 0] = -1
        match = "negative"
    elif what == "zero_total":
        counts.iloc[2] = 0
        match = counts.index[2]
    else:
        counts = counts.iloc[:, :40]
        match = "genes left"
    with pytest.raises(ValueError, match=match):
        celltype_aware_size_factors(counts, groups)


def test_non_integer_counts_warn_not_fail():
    counts, groups = make_counts()
    with pytest.warns(UserWarning, match="not integers"):
        celltype_aware_size_factors(counts + 0.5, groups)


# ---------------- normalize_counts ----------------

def test_normalize_counts_median_total_shape_and_log1p():
    counts, groups = make_counts()
    sf, _ = celltype_aware_size_factors(counts, groups)
    out = normalize_counts(counts, sf, target_total=1e4)
    assert out.shape == counts.shape
    assert out.index.equals(counts.index) and out.columns.equals(counts.columns)
    assert np.median(out.sum(axis=1)) == pytest.approx(1e4, rel=1e-9)
    out_log = normalize_counts(counts, sf, target_total=1e4, log1p=True)
    np.testing.assert_allclose(out_log.values, np.log1p(out.values), rtol=1e-12)


def test_normalize_counts_custom_target_and_mismatched_factors():
    counts, groups = make_counts()
    sf, _ = celltype_aware_size_factors(counts, groups)
    assert np.median(normalize_counts(counts, sf, target_total=500).sum(axis=1)) == pytest.approx(500)
    with pytest.raises(ValueError):
        normalize_counts(counts, sf.iloc[:-1])
    bad = sf.copy()
    bad.iloc[0] = 0.0
    with pytest.raises(ValueError, match="finite"):
        normalize_counts(counts, bad)


# ---------------- groups_from_metacell_names ----------------

def test_groups_from_metacell_names():
    g = groups_from_metacell_names(["pop2_MC012", "Th1_batchA_MC003", "Th1__batchA_MC003"])
    assert list(g) == ["pop2", "Th1_batchA", "Th1__batchA"]
    assert list(g.index) == ["pop2_MC012", "Th1_batchA_MC003", "Th1__batchA_MC003"]


def test_groups_from_metacell_names_without_underscore_raises():
    with pytest.raises(ValueError, match="without '_'"):
        groups_from_metacell_names(["abc"])


# ---------------- normalize_seacells_adata ----------------

def make_adata(batch=False, layer=True, sparse=False):
    anndata = pytest.importorskip("anndata")
    import scipy.sparse as sp
    counts, groups = make_counts(n_per_group=(6, 6, 6), n_genes=300)
    ct = ["T", "B", "NK"]
    obs = pd.DataFrame({"celltype": [ct[int(g[1])] for g in groups]}, index=counts.index)
    if batch:
        obs["batch"] = ["b1", "b2"] * 9
    X = sp.csr_matrix(counts.values.astype(float)) if sparse else counts.values.astype(float)
    ad = anndata.AnnData(X=X if not layer else np.zeros(counts.shape), obs=obs,
                         var=pd.DataFrame(index=counts.columns))
    if layer:
        ad.layers["raw"] = sp.csr_matrix(counts.values.astype(float)) if sparse else counts.values.astype(float)
    return ad, counts, obs


def test_normalize_seacells_adata_matches_building_blocks():
    ad, counts, obs = make_adata()
    norm, sf_df, scale = normalize_seacells_adata(ad)
    sf, scale_ref = celltype_aware_size_factors(counts, obs["celltype"].astype(str))
    ref = normalize_counts(counts.astype(float), sf)
    assert norm.shape == (18, 300)
    assert list(norm.index) == list(counts.index) and list(norm.columns) == list(counts.columns)
    np.testing.assert_allclose(norm.values, ref.values, rtol=1e-12)
    assert list(sf_df.columns) == ["metacell", "group", "size_factor"]
    assert list(sf_df["metacell"]) == list(counts.index)
    assert list(sf_df["group"]) == list(obs["celltype"])
    np.testing.assert_allclose(sf_df["size_factor"].values, sf.values, rtol=1e-12)
    assert set(scale.index) == {"T", "B", "NK"}
    np.testing.assert_allclose(scale.loc[scale_ref.index].values, scale_ref.values, rtol=1e-12)


def test_normalize_seacells_adata_sparse_layer_and_sparse_X_fallback():
    ad_dense, _, _ = make_adata()
    ad_sparse, _, _ = make_adata(sparse=True)
    ad_x, _, _ = make_adata(layer=False, sparse=True)  # no layers["raw"]: falls back to .X
    ref = normalize_seacells_adata(ad_dense)[0]
    np.testing.assert_allclose(normalize_seacells_adata(ad_sparse)[0].values, ref.values, rtol=1e-12)
    np.testing.assert_allclose(normalize_seacells_adata(ad_x)[0].values, ref.values, rtol=1e-12)


def test_normalize_seacells_adata_prefers_raw_layer_over_X():
    ad, _, _ = make_adata()
    ad.X = np.ones(ad.shape)  # garbage .X must be ignored
    ref = normalize_seacells_adata(make_adata()[0])[0]
    np.testing.assert_allclose(normalize_seacells_adata(ad)[0].values, ref.values, rtol=1e-12)


def test_normalize_seacells_adata_by_batch_groups():
    ad, _, obs = make_adata(batch=True)
    _, sf_df, scale = normalize_seacells_adata(ad, by_batch=True)
    expected = (obs["celltype"] + "__" + obs["batch"]).tolist()
    assert sf_df["group"].tolist() == expected
    assert set(scale.index) == set(expected)

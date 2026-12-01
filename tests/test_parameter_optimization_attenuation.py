"""Tier 1 (select_attenuation_params) and Tier 2 ((corr_thr, k) search in get_fgms_from_cgm).

Tier 2 tests replace `optimize_fgm_clustering_params` by a fake that returns controllable scores
and counts calls, and replace `select_attenuation_params` by a fixed shortlist, so only the
selection logic runs; the final single UMAP/HDBSCAN fit of get_fgms_from_cgm is real (small data)."""
import numpy as np
import pandas as pd
import pytest

import scnestedwgcna.parameter_optimization as po
import scnestedwgcna.clustering as cl
from scnestedwgcna.dominant_signal_attenuation import attenuate_dominant_signal as real_regress
from scnestedwgcna.parameter_optimization import select_attenuation_params
from scnestedwgcna.clustering import get_fgms_from_cgm

from conftest import make_block_expression

UMAP = {"n_neighbors": 10, "n_components": 4, "min_dist": 0.05}
CLUST = {"min_clust_size": 10, "min_samples": 2, "merge_size_multiplier": 1.5,
         "n_neighbors": 10, "n_components": 4, "min_dist": 0.05}
KEYS = {"corr_thr", "ings", "n_ings", "ings_fraction", "stability"}
KW = dict(min_clust_frac_lst=[0.1], min_samples_lst=[2], merge_size_multiplier_lst=[1.5],
          hdbscan_n_jobs=1, run_signal_attenuation=True)


def graded_data(seed=0, n=100, g=30):
    """One latent factor with loadings 0.1..1, so INGS sets differ across corr_thr."""
    rng = np.random.default_rng(seed)
    f = rng.normal(size=n)
    Y = 4.0 + np.outer(f, np.linspace(0.1, 1.0, g)) + 0.5 * rng.normal(size=(n, g))
    return pd.DataFrame(np.expm1(Y), columns=[f"g{i}" for i in range(g)],
                        index=[f"mc{i}" for i in range(n)])


# ------------------------------------------------------------------ Tier 1
def test_tier1_entries_have_documented_keys_and_are_ordered_by_stability():
    res = select_attenuation_params(graded_data(), corr_thr_lst=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
                                   final_top_k=3, n_bootstrap=3)
    assert 1 <= len(res) <= 3
    for c in res:
        assert set(c) == KEYS
        assert c["n_ings"] == len(c["ings"]) >= 2 and c["ings"] == sorted(c["ings"])
        assert c["ings_fraction"] == pytest.approx(c["n_ings"] / 30)
        assert 0.0 <= c["stability"] <= 1.0
    order = [(-c["stability"], -c["corr_thr"]) for c in res]
    assert order == sorted(order)   # stability descending, ties to the larger corr_thr


def test_tier1_final_top_k_limits_output():
    res = select_attenuation_params(graded_data(), corr_thr_lst=[0.8, 0.7, 0.6, 0.5, 0.4],
                                   final_top_k=1, n_bootstrap=2)
    assert len(res) == 1


def test_tier1_returns_empty_list_when_no_candidate_is_valid():
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.uniform(1, 2, size=(50, 10)), columns=[f"n{i}" for i in range(10)])
    assert select_attenuation_params(noise, corr_thr_lst=[0.99]) == []


def test_tier1_deterministic_for_fixed_random_state():
    df = graded_data()
    a = select_attenuation_params(df, corr_thr_lst=[0.8, 0.6, 0.4], random_state=7)
    b = select_attenuation_params(df, corr_thr_lst=[0.8, 0.6, 0.4], random_state=7)
    assert a == b


def test_tier1_works_when_input_already_has_duplicated_rows():
    df = graded_data()
    boot = df.iloc[np.random.default_rng(1).choice(len(df), size=len(df))]
    assert boot.index.has_duplicates
    res = select_attenuation_params(boot, corr_thr_lst=[0.7, 0.5], n_bootstrap=2)
    assert res and set(res[0]) == KEYS


def test_tier1_identical_ings_sets_are_kept_once_with_the_larger_corr_thr():
    df, _ = make_block_expression(n_samples=60, block_sizes=(20,), noise=0.2, seed=5)
    res = select_attenuation_params(df, corr_thr_lst=[0.2, 0.3], n_bootstrap=1)
    assert len(res) == 1 and res[0]["corr_thr"] == 0.3 and res[0]["n_ings"] == 20


def test_tier1_min_ings_frac_drops_small_candidates():
    assert select_attenuation_params(graded_data(), corr_thr_lst=[0.5], min_ings_frac=1.01) == []


# ------------------------------------------------------------------ Tier 2
RAW = ("raw", "raw")


class Tier2:
    """Patches the shortlist, the regression (records (n_ings, k) then runs the real one) and
    the clustering optimizer (score looked up by the last regression call; a call with no
    regression since the previous one is the unattenuated candidate, recorded as RAW)."""

    def __init__(self, monkeypatch, raw, shortlist, score_fn, raw_score=-1.0):
        self.raw = raw
        self.shortlist, self.calls, self._last = shortlist, [], None
        monkeypatch.setattr(po, "select_attenuation_params", lambda *a, **k: shortlist)

        def regress(df, ings, k=2.0, input_is_log=False):
            self._last = (next(c["corr_thr"] for c in shortlist if c["ings"] == list(ings)), k)
            return real_regress(df, ings, k=k, input_is_log=input_is_log)

        def optimizer(expr, **kwargs):
            last, self._last = self._last, None
            if last is None:
                pd.testing.assert_frame_equal(expr, self.raw)
                self.calls.append(RAW)
                return dict(CLUST), raw_score
            self.calls.append(last)
            return dict(CLUST), score_fn(*last)

        monkeypatch.setattr(cl, "attenuate_dominant_signal", regress)
        monkeypatch.setattr(po, "optimize_fgm_clustering_params", optimizer)


def assert_unattenuated(att, score):
    assert np.isnan(att["corr_thr"]) and np.isnan(att["k"])
    assert att["n_ings"] == 0 and att["knowledge_score"] == score


def shortlist_for(df):
    """Three candidates, best-first as Tier 1 would return them (corr_thr 0.9 most stable)."""
    return [{"corr_thr": t, "ings": list(df.columns[:n]), "n_ings": n, "ings_fraction": n / df.shape[1],
             "stability": s} for t, n, s in [(0.9, 6, 1.0), (0.8, 8, 0.8), (0.7, 10, 0.6)]]


@pytest.fixture(scope="module")
def df(block_df):
    return block_df


def test_default_regime_runs_one_tier2_call_per_candidate_with_k2(monkeypatch, df):
    t = Tier2(monkeypatch, df, shortlist_for(df), lambda c, k: {0.9: 0.1, 0.8: 0.5, 0.7: 0.2}[c])
    sub, _, _ = get_fgms_from_cgm(df, UMAP, "m", True, **KW)
    assert t.calls[0] == RAW and len(t.calls) == 1 + 3 and {k for _, k in t.calls[1:]} == {2.0}
    assert sub.attrs["attenuation"] == {"corr_thr": 0.8, "k": 2.0, "n_ings": 8, "knowledge_score": 0.5}


def test_tuning_regime_searches_product_and_selects_argmax(monkeypatch, df):
    scores = lambda c, k: 0.3 + (1.0 if (c, k) == (0.8, 3) else 0.0) + 0.01 * k
    t = Tier2(monkeypatch, df, shortlist_for(df), scores)
    sub, _, _ = get_fgms_from_cgm(df, UMAP, "m", True, tune_attenuation_k=True, attenuation_k_lst=[0, 1, 2, 3, 4], **KW)
    assert t.calls[0] == RAW and len(t.calls) == 1 + 3 * 5 and len(set(t.calls)) == 16  # raw once
    for i in range(1, 16, 5):                       # attenuation_k (default 2) is evaluated first per corr_thr
        assert t.calls[i][1] == 2.0
    att = sub.attrs["attenuation"]
    assert (att["corr_thr"], att["k"], att["n_ings"]) == (0.8, 3, 8)
    assert att["knowledge_score"] == pytest.approx(1.33)


@pytest.mark.parametrize("const", [0.0, 0.7])
def test_ties_fall_back_to_default_k_and_most_stable_corr_thr(monkeypatch, df, const):
    Tier2(monkeypatch, df, shortlist_for(df), lambda c, k: const)
    sub, _, _ = get_fgms_from_cgm(df, UMAP, "m", True, tune_attenuation_k=True, attenuation_k=1.0,
                                  attenuation_k_lst=[0, 1, 2, 3, 4], **KW)
    att = sub.attrs["attenuation"]
    assert (att["corr_thr"], att["k"]) == (0.9, 1.0) and att["knowledge_score"] == const


def test_attenuation_k_missing_from_grid_is_added(monkeypatch, df):
    t = Tier2(monkeypatch, df, shortlist_for(df), lambda c, k: 1.0 if (c, k) == (0.7, 2.5) else 0.0)
    sub, _, _ = get_fgms_from_cgm(df, UMAP, "m", True, tune_attenuation_k=True, attenuation_k=2.5,
                                  attenuation_k_lst=[0, 1], **KW)
    assert t.calls[0] == RAW and len(t.calls) == 1 + 3 * 3 and {k for _, k in t.calls[1:]} == {0, 1, 2.5}
    assert sub.attrs["attenuation"]["k"] == 2.5 and sub.attrs["attenuation"]["corr_thr"] == 0.7


def test_tie_with_unattenuated_keeps_unattenuated(monkeypatch, df):
    Tier2(monkeypatch, df, shortlist_for(df), lambda c, k: 0.7, raw_score=0.7)
    sub, _, _ = get_fgms_from_cgm(df, UMAP, "m", True, tune_attenuation_k=True, **KW)
    assert_unattenuated(sub.attrs["attenuation"], 0.7)


@pytest.mark.parametrize("shortlisted", [True, False])
def test_unattenuated_wins_or_is_alone_and_is_swept_once(monkeypatch, df, shortlisted):
    t = Tier2(monkeypatch, df, shortlist_for(df) if shortlisted else [], lambda c, k: 0.1, raw_score=0.9)
    sub, emb_raw, emb_norm = get_fgms_from_cgm(df, UMAP, "m", True, tune_attenuation_k=True, attenuation_k_lst=[0, 2], **KW)
    assert t.calls.count(RAW) == 1 and len(t.calls) == (1 + 3 * 2 if shortlisted else 1)
    assert_unattenuated(sub.attrs["attenuation"], 0.9)
    np.testing.assert_allclose(emb_raw, emb_norm)


@pytest.mark.parametrize("optimize,normalize", [(False, False), (True, False)])
def test_without_normalization_tier1_and_regression_are_never_called(monkeypatch, df, optimize, normalize):
    boom = lambda *a, **k: pytest.fail("normalization code was called")
    monkeypatch.setattr(po, "select_attenuation_params", boom)
    monkeypatch.setattr(cl, "attenuate_dominant_signal", boom)
    swept = []

    def optimizer(expr, **k):
        pd.testing.assert_frame_equal(expr, df)
        swept.append(1)
        return dict(CLUST), 0.4

    monkeypatch.setattr(po, "optimize_fgm_clustering_params", optimizer if optimize else boom)
    fits, real = [], cl.get_clust
    monkeypatch.setattr(cl, "get_clust", lambda expr, **k: fits.append(k) or real(expr, **k))
    sub, emb_raw, emb_norm = get_fgms_from_cgm(
        df, UMAP, "m", optimize, **{**KW, "run_signal_attenuation": normalize})
    att = sub.attrs["attenuation"]
    got = (fits[0]["min_clust_size"], fits[0]["min_samples"], fits[0]["n_neighbors"])
    if optimize:
        assert swept == [1] and got == (10, 2, 10)             # the sweep's winner
        assert_unattenuated(att, 0.4)
    else:
        assert got == (5, 3, UMAP["n_neighbors"] // 2 + 1)     # defaults
        assert all(np.isnan(v) for v in att.values())
    np.testing.assert_allclose(emb_raw, emb_norm)


@pytest.mark.parametrize("optimize,normalize", [(False, True), (True, False), (False, False)])
def test_tune_attenuation_k_needs_optimization_and_normalization(df, optimize, normalize):
    with pytest.raises(ValueError, match="tune_attenuation_k=True needs"):
        get_fgms_from_cgm(df, UMAP, "m", optimize, tune_attenuation_k=True, hdbscan_n_jobs=1,
                          run_signal_attenuation=normalize)


def test_no_optimization_uses_best_tier1_candidate_with_attenuation_k(monkeypatch, df):
    t = Tier2(monkeypatch, df, shortlist_for(df), lambda c, k: 0.0)
    fits, real = [], cl.get_clust
    monkeypatch.setattr(cl, "get_clust", lambda expr, **k: fits.append(k) or real(expr, **k))
    sub, _, _ = get_fgms_from_cgm(df, UMAP, "m", False, attenuation_k=1.5, hdbscan_n_jobs=1,
                                  run_signal_attenuation=True)
    assert t.calls == []                                           # no Tier 2
    assert (fits[0]["min_clust_size"], fits[0]["min_samples"]) == (5, 3)
    att = sub.attrs["attenuation"]
    assert (att["corr_thr"], att["k"], att["n_ings"]) == (0.9, 1.5, 6) and np.isnan(att["knowledge_score"])


def test_no_valid_ings_without_optimization_uses_raw_expression_with_nan_settings(monkeypatch, df):
    called = []
    monkeypatch.setattr(po, "select_attenuation_params", lambda *a, **k: [])
    monkeypatch.setattr(po, "optimize_fgm_clustering_params", lambda *a, **k: called.append(1))
    sub, emb_raw, emb_norm = get_fgms_from_cgm(df, UMAP, "m", False, hdbscan_n_jobs=1,
                                               run_signal_attenuation=True)
    assert called == [] and list(sub.index) == list(df.columns)
    att = sub.attrs["attenuation"]
    assert set(att) == {"corr_thr", "k", "n_ings", "knowledge_score"}
    assert all(np.isnan(v) for v in att.values())
    np.testing.assert_allclose(emb_raw, emb_norm)                  # nothing was normalized

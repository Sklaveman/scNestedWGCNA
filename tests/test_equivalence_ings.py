"""select_ings vs the split _ings_correlations/_ings_from_correlations, and select_attenuation_params vs
per-threshold select_ings on the full data and on the same bootstrap resamples (recomputed here)."""
import numpy as np
import pandas as pd
import pytest

from scnestedwgcna.dominant_signal_attenuation import _ings_correlations, _ings_from_correlations, select_ings
from scnestedwgcna.parameter_optimization import select_attenuation_params

from conftest import make_block_expression

GRID = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.5, 0.2]


@pytest.fixture(scope="module")
def df():
    d, _ = make_block_expression(40, (15, 10, 6), 0.8, 3)
    d["const"] = 2.0  # constant gene: NaN correlation, never an INGS
    return d


@pytest.mark.parametrize("method", ["spearman", "pearson"])
@pytest.mark.parametrize("use_core", [False, True])
@pytest.mark.parametrize("is_log", [False, True])
def test_select_ings_equals_split_functions(df, method, use_core, is_log):
    x = np.log1p(df) if is_log else df
    core = [c for c in df.columns if c.startswith(("b0_", "b1_"))] if use_core else None
    cor = _ings_correlations(x, core, method, is_log)
    sizes = set()
    for thr in GRID:
        got = select_ings(x, core, thr, method, is_log)
        assert got == _ings_from_correlations(cor, thr)
        assert got == sorted(cor.index[cor > thr]) or got == []
        assert "const" not in got
        sizes.add(len(got))
    assert len(sizes) > 1  # the grid actually changes the selection


def test_input_is_log_matches_log1p_of_linear(df):
    assert select_ings(df, None, 0.7) == select_ings(np.log1p(df), None, 0.7, input_is_log=True)


def test_degenerate_inputs(df):
    assert _ings_correlations(df[["b0_g0"]]) is None
    assert select_ings(df[["b0_g0"]]) == []
    assert select_ings(df, core=["b0_g0"]) == []  # core with 1 gene
    assert select_ings(df, corr_thr=1.5) == []  # nothing above 1
    neg = df.copy()
    neg.iloc[0, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        select_ings(neg)
    assert select_ings(neg, input_is_log=True) is not None  # negatives are fine on the log scale


def test_duplicated_index_is_handled(df):
    dup = df.copy()
    dup.index = ["m"] * len(dup)
    assert select_ings(dup, None, 0.7) == select_ings(df, None, 0.7)


def _expected_candidates(df, thrs, core, method, is_log, n_boot, seed, min_frac=0.01):
    """Independent recomputation of select_attenuation_params using select_ings only."""
    n = df.shape[0]
    cands, seen = {}, set()
    for thr in sorted(thrs, reverse=True):
        ings = select_ings(df, core, thr, method, is_log)
        if len(ings) < 2 or len(ings) / df.shape[1] < min_frac or frozenset(ings) in seen:
            continue
        seen.add(frozenset(ings))
        cands[thr] = {"ings": ings, "stab": []}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        res = df.iloc[rng.choice(n, size=n)]
        for thr, c in cands.items():
            boot, base = set(select_ings(res, core, thr, method, is_log)), set(c["ings"])
            c["stab"].append(len(base & boot) / len(base | boot))
    return cands


@pytest.mark.parametrize("method,use_core,is_log", [("spearman", False, False), ("pearson", True, True)])
def test_select_attenuation_params_matches_select_ings(df, method, use_core, is_log):
    x = np.log1p(df) if is_log else df
    core = [c for c in df.columns if c.startswith(("b0_", "b1_"))] if use_core else None
    got = select_attenuation_params(x, core, GRID, method, n_bootstrap=3, final_top_k=100,
                                   random_state=7, input_is_log=is_log)
    exp = _expected_candidates(x, GRID, core, method, is_log, 3, 7)
    assert {g["corr_thr"] for g in got} == set(exp) and len(got) > 1
    for g in got:
        e = exp[g["corr_thr"]]
        assert g["ings"] == e["ings"] and g["n_ings"] == len(e["ings"])
        assert g["ings_fraction"] == len(e["ings"]) / x.shape[1]
        assert g["stability"] == pytest.approx(np.mean(e["stab"]), abs=1e-12)
    order = [(-g["stability"], -g["corr_thr"]) for g in got]
    assert order == sorted(order)  # best-first, ties to larger corr_thr


def test_select_attenuation_params_edge_cases(df):
    assert select_attenuation_params(df, corr_thr_lst=[]) == []
    assert select_attenuation_params(df[["b0_g0"]]) == []
    neg = df.copy()
    neg.iloc[0, 0] = -1.0
    assert select_attenuation_params(neg, corr_thr_lst=GRID) == []  # full-data failure -> no candidates
    dup = df.copy()
    dup.index = ["m"] * len(dup)
    a = select_attenuation_params(dup, corr_thr_lst=GRID, final_top_k=100)
    b = select_attenuation_params(df, corr_thr_lst=GRID, final_top_k=100)
    assert a == b  # same resamples are drawn by position, index labels are irrelevant


def test_select_attenuation_params_zero_bootstrap(df):
    # with no resamples the stability is the mean of an empty list (NaN); documented here as current behaviour
    with pytest.warns(RuntimeWarning):
        got = select_attenuation_params(df, corr_thr_lst=GRID, n_bootstrap=0, final_top_k=100)
    assert got and all(np.isnan(g["stability"]) for g in got)

"""cli/scnested_wgcna.py: loaders, helpers, orchestration, output files, CLI.

Heavy per-CGM work (get_fgms_from_cgm) is replaced by a small deterministic fake in the
orchestration tests, so these check the wiring (filtering, ordering, fallbacks, GMT files)
and not UMAP/HDBSCAN again. Genuine end-to-end runs are in test_pipeline_e2e.py."""
import argparse
import inspect
import os
import sys

import numpy as np
import pandas as pd
import pytest

from scnestedwgcna.cli import scnested_wgcna as rn
from scnestedwgcna import pipeline as pl, utils as ut, parameter_optimization as po

from conftest import make_block_expression


# ----------------------------------------------------------------- data loading
def test_load_and_filter_data_drops_all_zero_genes(tmp_path):
    f = tmp_path / "x.csv"
    pd.DataFrame(
        {"keep1": [1.0, 2.0], "zero": [0.0, 0.0], "keep2": [0.0, 3.0]}, index=["mc1", "mc2"]
    ).to_csv(f)
    out = ut.load_and_filter_data(str(f))
    assert list(out.columns) == ["keep1", "keep2"]
    assert list(out.index) == ["mc1", "mc2"]  # first column is the index


def test_load_and_filter_data_no_zero_genes_is_identity(tmp_path):
    f = tmp_path / "x.csv"
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=["m1", "m2"])
    df.to_csv(f)
    pd.testing.assert_frame_equal(ut.load_and_filter_data(str(f)), df, check_names=False)


def test_load_and_filter_data_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ut.load_and_filter_data(str(tmp_path / "nope.csv"))


@pytest.mark.real_data
def test_load_and_filter_data_real_file_shape():
    from conftest import REAL_CSV
    out = ut.load_and_filter_data(str(REAL_CSV))
    assert out.shape == (120, 170)  # no all-zero genes in this subsample


def test_load_gene_network(tmp_path):
    assert ut.load_gene_network(None) is None
    f = tmp_path / "grn.csv"
    pd.DataFrame({"target": ["a"], "regulator": ["b"], "effect": [1.5]}).to_csv(f, index=False)
    out = ut.load_gene_network(str(f))
    assert list(out.columns) == ["target", "regulator", "effect"] and len(out) == 1


# -------------------------------------------------------------------- frac_range
def test_frac_range_inclusive_of_stop_when_reachable():
    assert ut.frac_range(1.5, 3.0, 0.5) == [1.5, 2.0, 2.5, 3.0]


def test_frac_range_excludes_unreachable_stop():
    # CLI default for CGMs: 0.03..0.10 step 0.02 -> 0.10 is NOT hit (0.03+0.02k never equals 0.10)
    assert ut.frac_range(0.03, 0.10, 0.02) == [0.03, 0.05, 0.07, 0.09]


def test_frac_range_fgm_default_grid():
    assert ut.frac_range(0.03, 0.20, 0.03) == [0.03, 0.06, 0.09, 0.12, 0.15, 0.18]


def test_frac_range_rounds_float_noise():
    out = ut.frac_range(0.1, 0.4, 0.1)
    assert out == [0.1, 0.2, 0.3, 0.4]  # naive arange would give 0.30000000000000004


def test_frac_range_single_point():
    assert ut.frac_range(0.5, 0.5, 0.1) == [0.5]


def test_frac_range_zero_step_raises():
    with pytest.raises(ZeroDivisionError):
        ut.frac_range(0.1, 0.2, 0.0)


# ---------------------------------------------------------- get_umap_params
def test_get_umap_params_uses_provided_when_not_optimizing(capsys):
    provided = {"n_neighbors": 12, "n_components": 5, "min_dist": 0.02}
    out = po.get_umap_params(pd.DataFrame(), False, 30, 3, 10, provided)
    assert out == provided
    assert "n_neighbors: 12" in capsys.readouterr().out


def test_get_umap_params_delegates_to_optimizer(monkeypatch):
    calls = {}

    def fake(expr, min_clust_size, min_samples, n_trials, random_state):
        calls.update(min_clust_size=min_clust_size, min_samples=min_samples, n_trials=n_trials,
                     random_state=random_state)
        return {"n_neighbors": 15, "n_components": 4, "min_dist": 0.0}

    monkeypatch.setattr(po, "optimize_umap_params", fake)
    out = po.get_umap_params(pd.DataFrame(), True, 33, 4, 7)
    assert calls == {"min_clust_size": 33, "min_samples": 4, "n_trials": 7, "random_state": 42}
    assert out["n_neighbors"] == 15


# ---------------------------------------------------------- get_cgm_params
def test_get_cgm_params_provided_passthrough():
    p = {"min_clust_size": 10, "min_samples": 3, "n_neighbors": 10, "n_components": 4, "min_dist": 0.0}
    out = po.get_cgm_params(pd.DataFrame(), {}, False, [0.1], None, p)
    assert out == p


def test_get_cgm_params_converts_fractions_to_sizes_with_floor_of_5(monkeypatch):
    seen = {}
    monkeypatch.setattr(po, "optimize_cgm_clustering_params", lambda expr, **kw: seen.update(kw) or {"x": 1})
    expr = pd.DataFrame(np.zeros((3, 100)))
    po.get_cgm_params(expr, {"n_neighbors": 10}, True, [0.03, 0.05, 0.07, 0.2], "NET")
    # 100 genes: 3->max(5,3)=5, 5, 7, 20  => unique & sorted
    assert seen["min_clust_size_lst"] == [5, 7, 20]
    assert seen["gene_network"] == "NET"
    assert "min_noise_ratio" not in seen and "max_dominant_ratio" not in seen
    assert seen["noise_method"] == "none"


def test_get_cgm_params_forwards_noise_method(monkeypatch):
    seen = {}
    monkeypatch.setattr(po, "optimize_cgm_clustering_params", lambda expr, **kw: seen.update(kw) or {"x": 1})
    po.get_cgm_params(pd.DataFrame(np.zeros((3, 100))), {}, True, [0.1], "NET", noise_method="hdbscan")
    assert seen["noise_method"] == "hdbscan"


# ---------------------------------------------------------- run_cgm_clustering
def test_run_cgm_clustering_returns_modules_df(block_df):
    params = {"min_clust_size": 10, "min_samples": 3, "n_neighbors": 10, "n_components": 4, "min_dist": 0.05}
    out = pl.run_cgm_clustering(block_df, params)
    assert list(out.columns) == ["module", "core_module"]
    assert list(out.index) == list(block_df.columns)


# ------------------------------------------------------------- fake FGM engine
def _fake_get_fgms(calls=None, fail_for=()):
    def fake(module_expr_df, best_umap_params, parent_module_name, optimize_clust_params, **kw):
        if calls is not None:
            calls.append({"module": parent_module_name, "n": module_expr_df.shape[1],
                          "core": kw.get("core"), "hdbscan_n_jobs": kw.get("hdbscan_n_jobs"),
                          "optimize": optimize_clust_params, "kw": kw})
        if parent_module_name in fail_for:
            raise RuntimeError("boom")
        g = list(module_expr_df.columns)
        p = parent_module_name
        df = pd.DataFrame(
            {
                "module": ["module_-1"] + [f"{p}_{i % 2}" for i in range(len(g) - 1)],
                "module_core": ["module_-1"] + [f"{p}_{i % 2}" for i in range(len(g) - 1)],
                "merged_module": [f"{p}_0"] * len(g),
                "merged_module_core": ["module_-1", "module_-1"] + [f"{p}_0"] * (len(g) - 2),
                "kme": np.nan,
                "kme_qval": np.nan,
            },
            index=g,
        )
        df.attrs["attenuation"] = {"corr_thr": 0.9, "k": kw.get("attenuation_k", 2.0), "n_ings": 3,
                                     "knowledge_score": 1.5}
        return df, np.zeros((len(g), 3)), np.zeros((len(g), 3))
    return fake


@pytest.fixture
def cgm_setup():
    """expr: 5 metacells x 10 genes. CGMs: module_0 (5 genes, 2 core), module_1 (3 genes), noise (2)."""
    genes = [f"g{i}" for i in range(10)]
    expr = pd.DataFrame(np.arange(50, dtype=float).reshape(5, 10) + 1, columns=genes,
                        index=[f"mc{i}" for i in range(5)])
    module = ["module_1"] * 3 + ["module_0"] * 5 + ["module_-1"] * 2
    core = ["module_1", "module_1", "module_-1", "module_0", "module_0", "module_-1",
            "module_-1", "module_-1", "module_-1", "module_-1"]
    cgm = pd.DataFrame({"module": module, "core_module": core}, index=genes)
    return expr, cgm


def _run_extract(expr, cgm, **kw):
    args = dict(best_umap_params={"n_neighbors": 10, "n_components": 4, "min_dist": 0.0},
                optimize_clust_params=False, fgm_min_clust_frac_lst=[0.1],
                merge_size_multiplier_lst=[1.5])
    args.update(kw)
    return pl.extract_all_fgms(expr, cgm, **args)


# ------------------------------------------------------------------ _process_cgm
def test_process_cgm_success(monkeypatch, cgm_setup):
    expr, _ = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    out = pl._process_cgm("module_0", expr.iloc[:, :4], ["g0"], {}, False, [0.1], [1.5], None, 1,
                          attenuation_kwargs={"attenuation_k": 3.0})
    assert len(out) == 4
    module, df, err, norm = out
    assert module == "module_0" and err is None and list(df.index) == ["g0", "g1", "g2", "g3"]
    assert norm == {"corr_thr": 0.9, "k": 3.0, "n_ings": 3, "knowledge_score": 1.5}


def test_process_cgm_failure_falls_back_to_single_block(monkeypatch, cgm_setup):
    expr, _ = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(fail_for=("module_0",)))
    module, df, err, norm = pl._process_cgm("module_0", expr.iloc[:, :4], [], {}, False, [0.1], [1.5],
                                            None, 1)
    assert err == "RuntimeError: boom"
    assert set(norm) == {"corr_thr", "k", "n_ings", "knowledge_score"}
    assert all(np.isnan(v) for v in norm.values())
    assert list(df.columns) == ["module", "module_core", "merged_module", "merged_module_core",
                                "kme", "kme_qval"]
    assert (df.drop(columns=["kme", "kme_qval"]) == "module_0").all().all()
    assert df[["kme", "kme_qval"]].isna().all().all()
    assert list(df.index) == list(expr.columns[:4])


def test_process_cgm_forwards_arguments(monkeypatch, cgm_setup):
    expr, _ = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    pl._process_cgm("module_2", expr, ["g1"], {"n_neighbors": 9}, True, [0.2], [2.0], "NET", 3)
    c = calls[0]
    assert c["optimize"] is True and c["core"] == ["g1"] and c["hdbscan_n_jobs"] == 3
    kw = c["kw"]
    assert kw["gene_network"] == "NET"
    assert kw["min_clust_frac_lst"] == [0.2] and kw["merge_size_multiplier_lst"] == [2.0]
    assert "min_noise_ratio" not in kw and "max_dominant_ratio" not in kw


def test_process_cgm_forwards_attenuation_kwargs(monkeypatch, cgm_setup):
    expr, _ = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    nk = {"attenuation_k": 1.0, "tune_attenuation_k": True, "attenuation_k_lst": [0.0, 1.0], "attenuation_corr_thr_lst": [0.9],
          "input_is_log": True}
    pl._process_cgm("module_2", expr, [], {}, True, [0.2], [2.0], None, 1, attenuation_kwargs=nk)
    kw = calls[0]["kw"]
    assert {k: kw[k] for k in nk} == nk
    calls.clear()
    pl._process_cgm("module_2", expr, [], {}, True, [0.2], [2.0], None, 1)  # default: not forwarded
    assert "attenuation_k" not in calls[0]["kw"]


def test_extract_all_collects_attenuation_settings_per_cgm(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(fail_for=("module_1",)))
    out = _run_extract(expr, cgm)
    assert isinstance(out.attrs["attenuation"], dict)
    norm = pd.DataFrame(out.attrs["attenuation"], columns=pl.ATTENUATION_COLUMNS).set_index("CGM")
    assert list(out.attrs["attenuation"]) == pl.ATTENUATION_COLUMNS
    assert set(norm.index) == {"module_0", "module_1"}
    assert norm.loc["module_0", "k"] == 2.0 and norm.loc["module_1"].isna().all()  # failed CGM -> NaN


def test_extract_and_save_writes_fgm_attenuation_csv(monkeypatch, cgm_setup, tmp_path):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    pl.extract_and_save_fgms(expr, cgm, {}, [0.1], [1.5], False, None, str(tmp_path),
                             ["fgm_results_raw", "fgm_results_filtered"])
    df = pd.read_csv(tmp_path / "fgm_results_fgm_attenuation.csv")
    assert list(df.columns) == ["CGM", "corr_thr", "k", "n_ings", "knowledge_score"]
    assert sorted(df.CGM) == ["module_0", "module_1"]


# -------------------------------------------------------------- extract_all_fgms
def test_extract_all_keeps_noise_cgm_genes_as_module_minus_1_and_covers_all_genes(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    out = _run_extract(expr, cgm)
    assert set(out.index) == {f"g{i}" for i in range(10)} and out.index.is_unique
    assert (out.loc[["g8", "g9"], ["module", "module_core", "merged_module", "merged_module_core"]] == "module_-1").all().all()   # g8,g9 are CGM noise


def test_extract_all_processes_largest_cgm_first(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    _run_extract(expr, cgm)
    assert [c["module"] for c in calls] == ["module_0", "module_1"]  # 5 genes before 3 genes


def test_extract_all_passes_only_core_genes_of_each_cgm(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    _run_extract(expr, cgm)
    by = {c["module"]: c for c in calls}
    assert sorted(by["module_1"]["core"]) == ["g0", "g1"]
    assert sorted(by["module_0"]["core"]) == ["g3", "g4"]


def test_extract_all_sequential_uses_all_cores_for_hdbscan(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    _run_extract(expr, cgm, n_jobs=1)
    assert {c["hdbscan_n_jobs"] for c in calls} == {-1}


class _SeqParallel:
    """Stand-in for joblib.Parallel that records its configuration and runs inline."""
    seen = {}

    def __init__(self, n_jobs, backend):
        _SeqParallel.seen = {"n_jobs": n_jobs, "backend": backend}

    def __call__(self, gen):
        return [f(*a, **k) for f, a, k in gen]


@pytest.mark.parametrize("n_jobs,cpus,expected_hdb", [(2, 8, 4), (4, 8, 2), (8, 8, 1), (16, 8, 1), (-1, 8, 1)])
def test_extract_all_parallel_throttles_hdbscan_threads(monkeypatch, cgm_setup, n_jobs, cpus, expected_hdb):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    monkeypatch.setattr(pl, "Parallel", _SeqParallel)
    monkeypatch.setattr(pl, "cpu_count", lambda: cpus)
    _run_extract(expr, cgm, n_jobs=n_jobs)
    assert _SeqParallel.seen == {"n_jobs": n_jobs, "backend": "loky"}
    assert {c["hdbscan_n_jobs"] for c in calls} == {expected_hdb}


def test_extract_all_failed_cgm_is_kept_as_unrefined_block(monkeypatch, cgm_setup, capsys):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(fail_for=("module_1",)))
    out = _run_extract(expr, cgm)
    assert (out.loc[["g0", "g1", "g2"], "module"] == "module_1").all()
    assert (out.loc[["g0", "g1", "g2"], "merged_module_core"] == "module_1").all()
    assert "fell back to an unrefined block" in capsys.readouterr().out


def test_extract_all_with_only_noise_cgms_returns_all_genes_as_noise(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    cgm = cgm.assign(module="module_-1", core_module="module_-1")
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    out = _run_extract(expr, cgm)
    assert set(out.index) == set(expr.columns)
    assert (out[["module", "module_core", "merged_module", "merged_module_core"]] == "module_-1").all().all()


# ----------------------------------------------------------- extract_and_save_fgms
def _read_gmt(path):
    out = {}
    for line in open(path).read().splitlines():
        f = line.split("\t")
        assert f[0] == f[1]  # name repeated as description
        out[f[0]] = f[2:]
    return out


def test_extract_and_save_writes_four_gmt_files(monkeypatch, cgm_setup, tmp_path):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    out_dir = tmp_path / "nested" / "modules"  # must be created
    fgm_df = pl.extract_and_save_fgms(
        expr, cgm, {"n_neighbors": 10, "n_components": 4, "min_dist": 0.0}, [0.1], [1.5], False,
        None, str(out_dir), ["res_raw", "res_filtered"],
    )
    assert isinstance(fgm_df, pd.DataFrame)
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "res_fgm_attenuation.csv", "res_filtered.gmt", "res_filtered_merged.gmt",
        "res_raw.gmt", "res_raw_merged.gmt"]

    raw = _read_gmt(out_dir / "res_raw.gmt")
    filt = _read_gmt(out_dir / "res_filtered.gmt")
    mraw = _read_gmt(out_dir / "res_raw_merged.gmt")
    mfilt = _read_gmt(out_dir / "res_filtered_merged.gmt")

    # raw keeps the single noise set 'module_-1', filtered drops anything ending in '-1'
    assert "module_-1" in raw and not any(k.endswith("_-1") and k != "module_-1" for k in raw)
    assert not any(k.endswith("-1") for k in filt)
    assert not any(k.endswith("-1") for k in mfilt)
    # merged files come from merged_* columns
    assert set(mraw) == {"module_0_0", "module_1_0", "module_-1"}
    assert sorted(mraw["module_-1"]) == ["g8", "g9"]
    assert sorted(mraw["module_1_0"]) == ["g0", "g1", "g2"]
    # merged filtered: first two genes of each CGM were eroded to '-1' in the fake
    assert sorted(mfilt["module_1_0"]) == ["g2"]
    assert sorted(mfilt["module_0_0"]) == ["g5", "g6", "g7"]
    # every non-noise-CGM gene appears exactly once in each raw-type file
    for d in (raw, mraw):
        genes = [g for v in d.values() for g in v]
        assert sorted(genes) == sorted(f"g{i}" for i in range(10))


def test_extract_all_extra_noise_genes_join_cgm_noise_each_gene_once(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    out = _run_extract(expr, cgm, extra_noise_genes=["x1", "x2"])
    assert sorted(out.index) == sorted([f"g{i}" for i in range(10)] + ["x1", "x2"])
    assert out.index.is_unique
    noise = out.loc[["g8", "g9", "x1", "x2"], ["module", "module_core", "merged_module", "merged_module_core"]]
    assert (noise == "module_-1").all().all()


@pytest.mark.parametrize("extra", [["x1", "x2"], []])
def test_extract_all_accepts_pandas_index_as_extra_noise_genes(monkeypatch, cgm_setup, extra):
    # regression: `extra_noise_genes or []` raised "truth value of a Index is ambiguous"
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    out = _run_extract(expr, cgm, extra_noise_genes=pd.Index(extra))
    assert sorted(out.index) == sorted([f"g{i}" for i in range(10)] + extra)
    assert out.index.is_unique
    noise = out.loc[["g8", "g9"] + extra, ["module", "module_core", "merged_module", "merged_module_core"]]
    assert (noise == "module_-1").all().all()


def test_extract_and_save_gmts_have_one_module_minus_1_set_only_in_raw_files(monkeypatch, cgm_setup, tmp_path):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    pl.extract_and_save_fgms(expr, cgm, {}, [0.1], [1.5], False, None, str(tmp_path),
                             ["res_raw", "res_filtered"], extra_noise_genes=["x1"])
    raw, mraw = _read_gmt(tmp_path / "res_raw.gmt"), _read_gmt(tmp_path / "res_raw_merged.gmt")
    for d in (raw, mraw):
        assert [k for k in d if k.endswith("-1")] == ["module_-1"]
        assert {"g8", "g9", "x1"} <= set(d["module_-1"])
    assert sorted(mraw["module_-1"]) == ["g8", "g9", "x1"]
    for name in ("res_filtered.gmt", "res_filtered_merged.gmt"):
        d = _read_gmt(tmp_path / name)
        assert not any(k.endswith("-1") for k in d)
        assert not {"g8", "g9", "x1"} & {g for v in d.values() for g in v}


def test_extract_and_save_drops_module_minus_1_cgm_before_fgm_stage(monkeypatch, cgm_setup, tmp_path):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    pl.extract_and_save_fgms(expr, cgm, {}, [0.1], [1.5], False, None,
                             str(tmp_path), ["a", "b"])
    assert "module_-1" not in {c["module"] for c in calls}


def test_extract_and_save_forwards_n_jobs(monkeypatch, cgm_setup, tmp_path):
    """Regression for the src bug (n_jobs not accepted by extract_all_fgms)."""
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    monkeypatch.setattr(pl, "Parallel", _SeqParallel)
    pl.extract_and_save_fgms(expr, cgm, {}, [0.1], [1.5], False, None,
                             str(tmp_path), ["a", "b"], n_jobs=2)
    assert _SeqParallel.seen["n_jobs"] == 2


def test_extract_and_save_gmt_file_names_vs_docstring(monkeypatch, cgm_setup, tmp_path):
    """Doc note: the docstring promises `{prefix}_merged_raw.gmt`/`{prefix}_merged_filtered.gmt`
    but the code writes `{raw_name}_merged.gmt` (e.g. fgm_results_raw_merged.gmt). Pins the CODE's
    behaviour so a rename is noticed."""
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    pl.extract_and_save_fgms(expr, cgm, {}, [0.1], [1.5], False, None,
                             str(tmp_path), ["fgm_results_raw", "fgm_results_filtered"])
    names = {p.name for p in tmp_path.iterdir()}
    assert "fgm_results_raw_merged.gmt" in names and "fgm_results_merged_raw.gmt" not in names


# ------------------------------------------------------------------- CLI parsing
BASE_ARGV = ["prog", "--input-file", "x.csv", "--gene-network-file", "grn.csv"]


def _parse(monkeypatch, extra=()):
    monkeypatch.setattr(sys, "argv", BASE_ARGV + list(extra))
    return rn.parse_arguments()


def test_cli_defaults(monkeypatch):
    a = _parse(monkeypatch)
    assert a.output_prefix == "fgm_results" and a.n_jobs == 1
    assert (a.min_clust_size_umap, a.min_samples_umap, a.n_trials_umap) == (30, 3, 50)
    assert (a.cgm_min_clust_frac_start, a.cgm_min_clust_frac_stop, a.cgm_min_clust_frac_step) == (0.03, 0.10, 0.02)
    assert (a.fgm_min_clust_frac_start, a.fgm_min_clust_frac_stop, a.fgm_min_clust_frac_step) == (0.03, 0.10, 0.01)
    assert (a.fgm_merge_multiplier_start, a.fgm_merge_multiplier_stop, a.fgm_merge_multiplier_step) == (1.5, 3.0, 0.5)
    for removed in ("min_noise_ratio", "max_dominant_ratio", "fgm_min_noise_ratio", "fgm_max_dominant_ratio"):
        assert not hasattr(a, removed)


def test_cli_fgm_min_clust_sizes_default_empty_and_explicit(monkeypatch):
    assert _parse(monkeypatch).fgm_min_clust_sizes == [5, 10, 20]
    assert _parse(monkeypatch, ["--fgm-min-clust-sizes"]).fgm_min_clust_sizes == []  # fractions only
    assert _parse(monkeypatch, ["--fgm-min-clust-sizes", "3", "7"]).fgm_min_clust_sizes == [3, 7]


def test_validate_args_rejects_fgm_min_clust_size_below_two():
    with pytest.raises(ValueError, match="--fgm-min-clust-sizes values must be >= 2"):
        rn.validate_args(argparse.Namespace(**{**ATTENUATION_NS, "fgm_min_clust_sizes": [5, 1]}))


def test_extract_all_forwards_fgm_min_clust_sizes_abs(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    _run_extract(expr, cgm, fgm_min_clust_sizes_abs=[4, 9])
    assert calls and all(c["kw"]["min_clust_sizes_abs"] == [4, 9] for c in calls)


@pytest.mark.parametrize("flag", ["--min-noise-ratio", "--max-dominant-ratio",
                                  "--fgm-min-noise-ratio", "--fgm-max-dominant-ratio"])
def test_cli_removed_penalty_flags_are_rejected(monkeypatch, flag):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, [flag, "0.5"])


def test_cli_every_flag_has_help_and_parser_has_overview(monkeypatch):
    parsers = []
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", lambda self, *a, **k: parsers.append(self))
    rn.parse_arguments()
    parser = parsers[0]
    assert "How it works" in parser.description
    missing = [a.option_strings[0] for a in parser._actions if a.option_strings and not a.help]
    assert missing == []


def test_cli_input_file_is_required(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--gene-network-file", "g.csv"])
    with pytest.raises(SystemExit):
        rn.parse_arguments()


def test_cli_gene_network_file_is_optional(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--input-file", "x.csv"])
    assert rn.parse_arguments().gene_network_file is None


def test_cli_optimize_flags_default_off_and_params_defaults(monkeypatch):
    a = _parse(monkeypatch)
    assert a.optimize_umap is False and a.optimize_cgm is False and a.optimize_fgm is False
    assert (a.umap_n_neighbors, a.umap_n_components, a.umap_min_dist) == (15, 10, 0.1)
    assert (a.cgm_min_clust_size, a.cgm_min_samples) == (50, 3)
    a = _parse(monkeypatch, ["--optimize-umap", "--optimize-cgm", "--optimize-fgm"])
    assert a.optimize_umap is True and a.optimize_cgm is True and a.optimize_fgm is True


@pytest.mark.parametrize("flag", ["--no-optimize-umap", "--no-optimize-cgm", "--no-optimize-fgm"])
def test_cli_no_optimize_forms_are_gone(monkeypatch, flag):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, [flag])


def test_cli_rejects_old_pathway_enrichment_flag(monkeypatch):
    monkeypatch.setattr(sys, "argv", BASE_ARGV + ["--optimization-score", "dbcv"])
    with pytest.raises(SystemExit):
        rn.parse_arguments()


ATTENUATION_NS = dict(attenuation_k=2.0, tune_attenuation_k=False, attenuation_k_grid=[0.0, 1.0, 2.0], attenuation_corr_thr_grid=[0.9],
               optimize_fgm=True, optimize_cgm=True, gene_network_file="grn.csv", random_seed=42,
               signal_attenuation=True, fgm_min_clust_sizes=[5, 10, 20])


@pytest.mark.parametrize("over", [{"optimize_cgm": True, "optimize_fgm": False},
                                  {"optimize_cgm": False, "optimize_fgm": True}])
def test_validate_args_requires_gene_network_for_cgm_or_fgm_optimization(over):
    ns = argparse.Namespace(**{**ATTENUATION_NS, **over, "gene_network_file": None})
    with pytest.raises(ValueError, match="--gene-network-file is required when --optimize-cgm / --optimize-fgm"):
        rn.validate_args(ns)


def test_validate_args_ok_with_gene_network_and_optimization():
    rn.validate_args(argparse.Namespace(**ATTENUATION_NS))


def test_validate_args_ok_without_network_and_without_optimization():
    rn.validate_args(argparse.Namespace(**{**ATTENUATION_NS, "optimize_cgm": False, "optimize_fgm": False,
                                           "gene_network_file": None}))


def _norm_ns(**over):
    return argparse.Namespace(**{**ATTENUATION_NS, **over})


def test_validate_args_norm_defaults_ok():
    rn.validate_args(_norm_ns())


@pytest.mark.parametrize("over,msg", [
    ({"tune_attenuation_k": True, "optimize_fgm": False}, "--tune-attenuation-k requires --optimize-fgm"),
    ({"tune_attenuation_k": True, "signal_attenuation": False}, "--tune-attenuation-k requires --signal-attenuation"),
    ({"attenuation_k": -0.5}, "must be >= 0"),
    ({"attenuation_k_grid": [0.0, -1.0]}, "must be >= 0"),
    ({"attenuation_k_grid": []}, "must not be empty"),
    ({"attenuation_corr_thr_grid": []}, "must not be empty"),
])
def test_validate_args_rejects_bad_normalization_settings(over, msg):
    with pytest.raises(ValueError, match=msg):
        rn.validate_args(_norm_ns(**over))


def test_cli_normalization_defaults_and_overrides(monkeypatch):
    a = _parse(monkeypatch)
    assert a.attenuation_k == 2.0 and a.tune_attenuation_k is False and a.input_is_log is False
    assert a.attenuation_k_grid == [0, 1, 2, 3, 4]
    assert a.attenuation_corr_thr_grid == [0.95, 0.9, 0.85, 0.8, 0.75]
    a = _parse(monkeypatch, ["--attenuation-k", "1.5", "--tune-attenuation-k", "--attenuation-k-grid", "0", "2",
                             "--attenuation-corr-thr-grid", "0.9", "--input-is-log"])
    assert (a.attenuation_k, a.tune_attenuation_k, a.attenuation_k_grid, a.attenuation_corr_thr_grid, a.input_is_log) == (
        1.5, True, [0, 2], [0.9], True)
    assert _parse(monkeypatch, ["--no-tune-attenuation-k"]).tune_attenuation_k is False
    assert _parse(monkeypatch).signal_attenuation is False
    assert _parse(monkeypatch, ["--signal-attenuation"]).signal_attenuation is True


# ---------------------------------------------------------------- main() wiring
@pytest.mark.parametrize("cgm_filter", ["none", "hdbscan"])
def test_main_wiring_with_stubbed_stages(monkeypatch, tmp_path, cgm_filter):
    """main() with every stage stubbed: checks argument plumbing and output location only."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 1.0], "z": [0.0, 0.0]},
                 index=["m1", "m2"]).to_csv(data_dir / "in.csv")
    pd.DataFrame({"target": ["a"], "regulator": ["b"]}).to_csv(tmp_path / "grn.csv", index=False)

    seen = {}
    monkeypatch.setattr(rn, "get_umap_params",
                        lambda expr, *a, random_state: seen.update(umap_shape=expr.shape) or {"n_neighbors": 10, "n_components": 3, "min_dist": 0.0})
    monkeypatch.setattr(rn, "get_cgm_params",
                        lambda expr, umap, opt, fr, net, prov, random_state, noise_method: seen.update(cgm_fracs=fr, net=net, cgm_noise=noise_method) or {})
    monkeypatch.setattr(rn, "run_cgm_clustering", lambda expr, p, cgm_noise_filter="none", random_state=None: seen.update(cgm_noise_filter=cgm_noise_filter) or pd.DataFrame({"module": ["module_0"] * 2, "core_module": ["module_0"] * 2}, index=expr.columns))
    monkeypatch.setattr(rn, "extract_and_save_fgms",
                        lambda *a, **k: seen.update(out_dir=a[7], names=a[8], n_jobs=k["n_jobs"], merge=a[4], fgm_fracs=a[3],
                                              noise_kw=k["fgm_noise_kwargs"], noise_method=k["noise_method"],
                                              diag=k["diagnostics_path"], cgm_norm=k["run_signal_attenuation"],
                                              abs_sizes=k["fgm_min_clust_sizes_abs"]))
    monkeypatch.setattr(sys, "argv", ["prog", "--input-file", "in.csv", "--gene-network-file", str(tmp_path / "grn.csv"),
                                      "--data-dir", str(data_dir), "--output-dir", str(tmp_path / "out"),
                                      "--output-prefix", "pfx", "--n-jobs", "3", "--fgm-min-clust-sizes", "4", "8",
                                      "--cgm-noise-filter", cgm_filter])
    rn.main()
    assert seen["umap_shape"] == (2, 2)  # all-zero gene 'z' dropped before any stage
    assert seen["cgm_fracs"] == [0.03, 0.05, 0.07, 0.09]
    assert list(seen["net"].columns) == ["target", "regulator"]
    assert seen["out_dir"] == str(tmp_path / "out")
    assert seen["names"] == ["pfx_raw", "pfx_filtered"]
    assert seen["n_jobs"] == 3
    assert seen["merge"] == [1.5, 2.0, 2.5, 3.0]
    assert seen["fgm_fracs"] == [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
    assert seen["abs_sizes"] == [4, 8]  # --fgm-min-clust-sizes reaches extract_and_save_fgms
    assert seen["cgm_norm"] is False
    assert seen["cgm_noise_filter"] == cgm_filter
    assert seen["cgm_noise"] == cgm_filter  # the CGM sweep gets the same noise setting as the fit
    assert seen["noise_kw"] == {"kme_fdr": 0.05, "kme_min": 0.3}
    assert seen["noise_method"] == "kme"
    assert seen["diag"] == str(tmp_path / "out" / "pfx_fgm_kme.csv")
    assert not (tmp_path / "out" / "pfx_cgm_prefilter.csv").exists()  # filter "none"


def test_main_default_umap_and_cgm_params_reach_stages(monkeypatch, tmp_path):
    """No optimization: CLI defaults go to get_umap_params / get_cgm_params; the CGM embedding uses the UMAP values."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 1.0, 5.0]}, index=["m1", "m2", "m3"]).to_csv(data_dir / "in.csv")
    seen = {}
    monkeypatch.setattr(rn, "get_umap_params", lambda expr, opt, mcs, ms, nt, prov, random_state: seen.update(umap=(opt, prov)) or prov)
    monkeypatch.setattr(rn, "get_cgm_params",
                        lambda expr, umap, opt, fr, net, prov, random_state, noise_method: seen.update(cgm=(opt, net, prov)) or prov)
    monkeypatch.setattr(rn, "run_cgm_clustering", lambda expr, p, cgm_noise_filter="none", random_state=None: seen.update(final=p) or pd.DataFrame())
    monkeypatch.setattr(rn, "extract_and_save_fgms", lambda *a, **k: seen.update(fgm_opt=a[5], fgm_net=a[6], cgm_norm=k["run_signal_attenuation"]))
    monkeypatch.setattr(sys, "argv", ["prog", "--input-file", "in.csv", "--data-dir", str(data_dir),
                                      "--output-dir", str(tmp_path / "out"), "--signal-attenuation"])
    rn.main()
    assert seen["cgm_norm"] is True
    assert seen["umap"] == (False, {"n_neighbors": 15, "n_components": 10, "min_dist": 0.1})
    expected = {"min_clust_size": 50, "min_samples": 3, "n_neighbors": 15, "n_components": 10, "min_dist": 0.1}
    assert seen["cgm"] == (False, None, expected) and seen["final"] == expected
    assert seen["fgm_opt"] is False and seen["fgm_net"] is None


def test_provided_cgm_params_none_when_optimizing(monkeypatch):
    a = _parse(monkeypatch, ["--optimize-cgm"])
    assert rn._provided_cgm_params(a, {"n_neighbors": 1, "n_components": 2, "min_dist": 0.0}) is None


# ------------------------------------------------------- noise-handling plumbing
def test_cli_noise_flag_defaults_and_choices(monkeypatch):
    a = _parse(monkeypatch)
    assert a.cgm_noise_filter == "none" and a.fgm_noise_method == "kme"
    assert a.prefilter_genes is False and a.output_dir == rn.DEFAULT_OUTPUT_DIR
    assert (a.prefilter_k, a.prefilter_n_perm, a.prefilter_fdr) == (5, 20, 0.1)
    assert (a.kme_fdr, a.kme_min) == (0.05, 0.3)
    a = _parse(monkeypatch, ["--cgm-noise-filter", "hdbscan", "--prefilter-genes", "--fgm-noise-method", "hdbscan",
                             "--prefilter-k", "3", "--kme-min", "0.4"])
    assert a.cgm_noise_filter == "hdbscan" and a.prefilter_genes and a.fgm_noise_method == "hdbscan"
    assert a.prefilter_k == 3 and a.kme_min == 0.4


@pytest.mark.parametrize("flag,val", [("--cgm-noise-filter", "topk_perm"), ("--cgm-noise-filter", "bogus"), ("--fgm-noise-method", "bogus")])
def test_cli_rejects_unknown_noise_choices(monkeypatch, flag, val):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, [flag, val])


def test_run_cgm_clustering_hdbscan_noise_filter_creates_noise_only_when_native(block_df):
    params = {"min_clust_size": 10, "min_samples": 3, "n_neighbors": 10, "n_components": 4, "min_dist": 0.05}
    none = pl.run_cgm_clustering(block_df, params)
    assert not (none.module == "module_-1").any()
    hdb = pl.run_cgm_clustering(block_df, params, cgm_noise_filter="hdbscan")
    assert list(hdb.columns) == ["module", "core_module"]


def test_process_cgm_forwards_fgm_noise_kwargs(monkeypatch, cgm_setup):
    expr, _ = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    nk = {"kme_fdr": 0.01, "kme_min": 0.5}
    pl._process_cgm("module_2", expr, [], {}, False, [0.2], [2.0], None, 1, "hdbscan", nk)
    kw = calls[0]["kw"]
    assert kw["noise_method"] == "hdbscan" and kw["kme_fdr"] == 0.01 and kw["kme_min"] == 0.5
    calls.clear()
    pl._process_cgm("module_2", expr, [], {}, False, [0.2], [2.0], None, 1)  # default: kme, no kme kwargs
    assert calls[0]["kw"]["noise_method"] == "kme" and "kme_fdr" not in calls[0]["kw"]


def test_extract_all_forwards_fgm_noise_kwargs(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    nk = {"kme_fdr": 0.01, "kme_min": 0.5}
    _run_extract(expr, cgm, fgm_noise_kwargs=nk)
    assert all(c["kw"]["kme_min"] == 0.5 and c["kw"]["noise_method"] == "kme" for c in calls) and calls


def test_extract_all_forwards_noise_method_hdbscan(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    _run_extract(expr, cgm, noise_method="hdbscan")
    assert calls and all(c["kw"]["noise_method"] == "hdbscan" for c in calls)


def test_extract_all_rejects_invalid_noise_method(cgm_setup):
    expr, cgm = cgm_setup
    with pytest.raises(ValueError, match="noise_method"):
        _run_extract(expr, cgm, noise_method="none")


def test_extract_all_rejects_noise_method_inside_fgm_noise_kwargs(cgm_setup):
    expr, cgm = cgm_setup
    with pytest.raises(ValueError, match="fgm_noise_kwargs"):
        _run_extract(expr, cgm, fgm_noise_kwargs={"noise_method": "hdbscan"})


def test_extract_and_save_writes_kme_diagnostics_csv(monkeypatch, cgm_setup, tmp_path):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    diag = tmp_path / "diag.csv"
    pl.extract_and_save_fgms(expr, cgm, {}, [0.1], [1.5], False, None, str(tmp_path / "m"),
                             ["a", "b"], diagnostics_path=str(diag))
    d = pd.read_csv(diag)
    assert list(d.columns) == ["gene", "CGM", "fine_module", "merged_module", "kme", "kme_qval"]
    assert set(d.gene) == {f"g{i}" for i in range(10)}      # CGM-noise genes g8, g9 included
    assert set(d.CGM) == {"module_0", "module_1", "module_-1"}


def test_extract_and_save_without_diagnostics_path_writes_no_csv(monkeypatch, cgm_setup, tmp_path):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    pl.extract_and_save_fgms(expr, cgm, {}, [0.1], [1.5], False, None, str(tmp_path), ["a", "b"])
    assert [p.name for p in tmp_path.glob("*.csv")] == ["a_fgm_attenuation.csv"]  # no kme csv


def test_main_output_dir_receives_all_outputs(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 1.0, 5.0], "c": [3.0, 9.0, 1.0]},
                 index=["m1", "m2", "m3"]).to_csv(data_dir / "in.csv")
    pd.DataFrame({"target": ["a"], "regulator": ["b"]}).to_csv(tmp_path / "grn.csv", index=False)
    out = tmp_path / "custom" / "out"                      # must be created
    seen = {}
    monkeypatch.setattr(rn, "topk_coexpression_filter",
                        lambda expr, **k: pd.DataFrame({"is_noise": [False] * 3}, index=expr.columns))
    monkeypatch.setattr(rn, "get_umap_params", lambda *a, random_state: {"n_neighbors": 10, "n_components": 3, "min_dist": 0.0})
    monkeypatch.setattr(rn, "get_cgm_params", lambda *a, random_state, noise_method: {})
    monkeypatch.setattr(rn, "run_cgm_clustering",
                        lambda expr, p, cgm_noise_filter="none", random_state=None: pd.DataFrame())
    monkeypatch.setattr(rn, "extract_and_save_fgms",
                        lambda *a, **k: seen.update(out_dir=a[7], diag=k["diagnostics_path"]))
    monkeypatch.setattr(sys, "argv", ["prog", "--input-file", "in.csv", "--gene-network-file",
                                      str(tmp_path / "grn.csv"), "--data-dir", str(data_dir),
                                      "--output-dir", str(out), "--output-prefix", "pfx",
                                      "--prefilter-genes"])
    rn.main()
    assert seen["out_dir"] == str(out) and seen["diag"] == str(out / "pfx_fgm_kme.csv")
    assert (out / "pfx_cgm_prefilter.csv").exists()
    assert not (tmp_path / "results").exists()


def test_main_prefilter_genes_subsets_expr_and_saves_diagnostics(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 1.0, 5.0], "c": [3.0, 9.0, 1.0]},
                 index=["m1", "m2", "m3"]).to_csv(data_dir / "in.csv")
    pd.DataFrame({"target": ["a"], "regulator": ["b"]}).to_csv(tmp_path / "grn.csv", index=False)
    seen = {}

    def fake_filter(expr, k, n_perm, fdr, random_state):
        seen["args"] = (k, n_perm, fdr)
        return pd.DataFrame({"is_noise": [False, True, False]}, index=expr.columns)

    monkeypatch.setattr(rn, "topk_coexpression_filter", fake_filter)
    monkeypatch.setattr(rn, "get_umap_params",
                        lambda expr, *a, random_state: seen.update(cols=list(expr.columns)) or {"n_neighbors": 10, "n_components": 3, "min_dist": 0.0})
    monkeypatch.setattr(rn, "get_cgm_params", lambda *a, random_state, noise_method: {})
    monkeypatch.setattr(rn, "run_cgm_clustering",
                        lambda expr, p, cgm_noise_filter="none", random_state=None: pd.DataFrame())
    monkeypatch.setattr(rn, "extract_and_save_fgms", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["prog", "--input-file", "in.csv", "--gene-network-file",
                                      str(tmp_path / "grn.csv"), "--data-dir", str(data_dir),
                                      "--output-dir", str(tmp_path / "out"),
                                      "--output-prefix", "pfx", "--prefilter-genes",
                                      "--prefilter-k", "2", "--prefilter-n-perm", "7",
                                      "--prefilter-fdr", "0.2"])
    rn.main()
    assert seen["args"] == (2, 7, 0.2)
    assert seen["cols"] == ["a", "c"]                      # noise gene b dropped BEFORE UMAP
    assert (tmp_path / "out" / "pfx_cgm_prefilter.csv").exists()


def test_process_cgm_passes_return_raw_embedding_false(monkeypatch, cgm_setup):
    expr, _ = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    pl._process_cgm("module_0", expr.iloc[:, :4], [], {}, False, [0.1], [1.5], None, 1)
    assert calls[0]["kw"]["return_raw_embedding"] is False


def test_process_cgm_return_embeddings_adds_umap_columns(monkeypatch, cgm_setup):
    expr, _ = cgm_setup
    calls = []
    raw, norm = np.arange(8.0).reshape(4, 2), np.arange(12.0).reshape(4, 3)

    def fake(module_expr_df, best_umap_params, parent_module_name, optimize_clust_params, **kw):
        calls.append(kw)
        df, _, _ = _fake_get_fgms()(module_expr_df, best_umap_params, parent_module_name,
                                    optimize_clust_params, **kw)
        return df, raw, norm
    monkeypatch.setattr(pl, "get_fgms_from_cgm", fake)
    out = pl._process_cgm("module_0", expr.iloc[:, :4], [], {}, False, [0.1], [1.5], None, 1,
                          return_embeddings=True)
    assert len(out) == 4 and out[2] is None
    df = out[1]
    assert calls[0]["return_raw_embedding"] is True
    assert list(df.columns[-5:]) == ["raw_umap1", "raw_umap2", "attenuated_umap1", "attenuated_umap2", "attenuated_umap3"]
    assert list(df.index) == ["g0", "g1", "g2", "g3"]
    np.testing.assert_array_equal(df[["raw_umap1", "raw_umap2"]].to_numpy(), raw)
    np.testing.assert_array_equal(df[["attenuated_umap1", "attenuated_umap2", "attenuated_umap3"]].to_numpy(), norm)


def test_process_cgm_return_embeddings_keeps_normalization_settings(monkeypatch, cgm_setup):
    expr, _ = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    out = pl._process_cgm("module_0", expr.iloc[:, :4], [], {}, False, [0.1], [1.5], None, 1,
                          return_embeddings=True)
    assert out[3] == {"corr_thr": 0.9, "k": 2.0, "n_ings": 3, "knowledge_score": 1.5}


def test_extract_all_return_embeddings_real_run_matches_default_labels_and_fallback_is_nan(monkeypatch):
    """Real (unstubbed) tiny run, n_jobs=1: embeddings are opt-in and do not change the labels."""
    expr, truth = make_block_expression(n_samples=60, block_sizes=(15, 15), seed=8)
    cgm = pd.DataFrame({"module": [f"module_{truth[g]}" for g in expr.columns],
                        "core_module": [f"module_{truth[g]}" for g in expr.columns]}, index=expr.columns)
    rng = np.random.default_rng(0)
    pairs = [tuple(rng.choice([g for g in truth if truth[g] == b], 2, replace=False))
             for b in sorted(set(truth.values())) for _ in range(30)]
    kw = dict(best_umap_params={"n_neighbors": 8, "n_components": 4, "min_dist": 0.05},
              optimize_clust_params=True, fgm_min_clust_frac_lst=[0.2, 0.3],
              merge_size_multiplier_lst=[1.5], gene_network=pd.DataFrame(pairs, columns=["t", "r"]), n_jobs=1,
              run_signal_attenuation=True)
    default = pl.extract_all_fgms(expr, cgm, **kw).sort_index()
    emb = pl.extract_all_fgms(expr, cgm, return_embeddings=True, **kw).sort_index()

    labels = ["module", "module_core", "merged_module", "merged_module_core"]
    assert not any("umap" in c for c in default.columns)
    assert len(emb) == expr.shape[1] and emb.index.is_unique
    emb_cols = [c for c in emb.columns if "umap" in c]
    assert any(c.startswith("raw_umap") for c in emb_cols) and any(c.startswith("attenuated_umap") for c in emb_cols)
    assert np.isfinite(emb[emb_cols].to_numpy()).all()
    pd.testing.assert_frame_equal(emb[labels], default[labels])

    # failed CGM: its genes get NaN embeddings, the other CGM keeps real ones, concat still works
    real = pl.get_fgms_from_cgm

    def flaky(module_expr_df, best_umap_params, parent_module_name, optimize_clust_params, **k):
        if parent_module_name == "module_0":
            raise RuntimeError("boom")
        return real(module_expr_df, best_umap_params, parent_module_name, optimize_clust_params, **k)
    monkeypatch.setattr(pl, "get_fgms_from_cgm", flaky)
    out = pl.extract_all_fgms(expr, cgm, return_embeddings=True, **kw)
    bad = [g for g in out.index if truth[g] == 0]
    good = [g for g in out.index if truth[g] != 0]
    assert len(out) == expr.shape[1] and bad and good
    assert out.loc[bad, emb_cols].isna().all().all()
    assert np.isfinite(out.loc[good, emb_cols].to_numpy()).all()


def test_extract_all_records_failed_cgms_in_attrs(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(fail_for=("module_1",)))
    out = _run_extract(expr, cgm)
    assert out.attrs["failed_cgms"] == [{"CGM": "module_1", "n_genes": 3, "error": "RuntimeError: boom"}]


def test_extract_all_no_failures_gives_empty_failed_list(monkeypatch, cgm_setup):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    assert _run_extract(expr, cgm).attrs.get("failed_cgms", []) == []


def test_extract_and_save_writes_failed_cgms_csv_only_on_failure(monkeypatch, cgm_setup, tmp_path):
    expr, cgm = cgm_setup
    umap = {"n_neighbors": 10, "n_components": 4, "min_dist": 0.0}
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(fail_for=("module_1",)))
    d1 = tmp_path / "fail"
    pl.extract_and_save_fgms(expr, cgm, umap, [0.1], [1.5], False, None, str(d1), ["res_raw", "res_filtered"])
    f = pd.read_csv(d1 / "res_raw_failed_cgms.csv")
    assert list(f.columns) == ["CGM", "n_genes", "error"] and f.CGM.tolist() == ["module_1"]
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms())
    d2 = tmp_path / "ok"
    pl.extract_and_save_fgms(expr, cgm, umap, [0.1], [1.5], False, None, str(d2), ["res_raw", "res_filtered"])
    assert not (d2 / "res_raw_failed_cgms.csv").exists()


def test_default_dirs_are_cwd_relative_and_used_as_cli_defaults(monkeypatch):
    assert rn.DEFAULT_DATA_DIR == "."
    assert rn.DEFAULT_OUTPUT_DIR == os.path.join(".", "results", "modules")
    assert _parse(monkeypatch).data_dir == rn.DEFAULT_DATA_DIR
    assert _parse(monkeypatch).output_dir == rn.DEFAULT_OUTPUT_DIR


# ------------------------------------------------- run_signal_attenuation / new defaults
@pytest.mark.parametrize("flag", [False, True])
def test_run_signal_attenuation_is_forwarded_to_every_cgm(monkeypatch, cgm_setup, tmp_path, flag):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    pl.extract_and_save_fgms(expr, cgm, {}, output_dir=str(tmp_path), run_signal_attenuation=flag)
    assert [c["kw"]["run_signal_attenuation"] for c in calls] == [flag, flag]


@pytest.mark.parametrize("kw,msg", [
    (dict(optimize_clust_params=True), "needs a gene_network"),
    (dict(attenuation_kwargs={"tune_attenuation_k": True}, run_signal_attenuation=True), "tune_attenuation_k=True needs"),
    (dict(attenuation_kwargs={"tune_attenuation_k": True}, optimize_clust_params=True, gene_network="NET"), "tune_attenuation_k=True needs"),
    (dict(attenuation_kwargs={"tune_attenuation_k": True}), "tune_attenuation_k=True needs"),
])
def test_extract_all_rejects_invalid_settings_before_any_cgm(monkeypatch, cgm_setup, kw, msg):
    expr, cgm = cgm_setup
    monkeypatch.setattr(pl, "get_fgms_from_cgm", lambda *a, **k: pytest.fail("a CGM was processed"))
    with pytest.raises(ValueError, match=msg):
        _run_extract(expr, cgm, **kw)


@pytest.mark.parametrize("func", [pl.extract_all_fgms, pl.extract_and_save_fgms])
def test_fgm_function_defaults(func):
    d = {n: p.default for n, p in inspect.signature(func).parameters.items()}
    assert d["fgm_min_clust_frac_lst"] == [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
    assert d["merge_size_multiplier_lst"] == [1.5, 2.0, 2.5, 3.0]
    assert d["optimize_clust_params"] is False and d["gene_network"] is None
    assert d["run_signal_attenuation"] is False


def test_extract_and_save_minimal_call_writes_to_default_location(monkeypatch, cgm_setup, tmp_path):
    expr, cgm = cgm_setup
    calls = []
    monkeypatch.setattr(pl, "get_fgms_from_cgm", _fake_get_fgms(calls))
    monkeypatch.chdir(tmp_path)
    pl.extract_and_save_fgms(expr, cgm, {})
    out = tmp_path / "results" / "modules"
    assert {"fgm_results_raw.gmt", "fgm_results_filtered.gmt"} <= {p.name for p in out.iterdir()}
    assert [c["optimize"] for c in calls] == [False, False]

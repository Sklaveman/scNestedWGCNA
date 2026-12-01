"""End-to-end runs of cli/scnested_wgcna.py::main on tiny data, written under tmp_path.

* fast tests                 : real UMAP/HDBSCAN/Optuna code; attenuation off, or on with the
                               Tier-1 attenuation search stubbed to an empty shortlist. Seconds.
* slow tests (--runslow)     : nothing stubbed; real subsampled dataset and loky parallelism."""
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

import scnestedwgcna.parameter_optimization as po
from scnestedwgcna.cli import scnested_wgcna as rn
from scnestedwgcna import pipeline as pl, utils as ut, parameter_optimization as po

from conftest import make_block_expression


def _read_gmt(path):
    out = {}
    for line in open(path).read().splitlines():
        f = line.split("\t")
        out[f[0]] = f[2:]
    return out


def _write_inputs(tmp_path, expr, grn_pairs):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    expr.to_csv(data_dir / "expr.csv")
    pd.DataFrame(grn_pairs, columns=["target", "regulator"]).assign(effect=1.0).to_csv(
        tmp_path / "grn.csv", index=False)
    return data_dir


def _grn_from_blocks(truth, per_block=40, seed=0):
    rng = np.random.default_rng(seed)
    pairs = []
    for b in sorted(set(truth.values())):
        genes = [g for g, t in truth.items() if t == b]
        for _ in range(per_block):
            pairs.append(tuple(rng.choice(genes, size=2, replace=False)))
    return pairs


def _run(monkeypatch, tmp_path, data_dir, *extra):
    monkeypatch.setattr(sys, "argv", [
        "prog", "--input-file", "expr.csv", "--gene-network-file", str(tmp_path / "grn.csv"),
        "--data-dir", str(data_dir), "--output-dir", str(tmp_path / "results" / "modules"),
        "--output-prefix", "t",
        "--optimize-umap", "--optimize-cgm", "--n-trials-umap", "2",
        "--cgm-min-clust-frac-start", "0.08", "--cgm-min-clust-frac-stop", "0.16",
        "--cgm-min-clust-frac-step", "0.08",
        "--fgm-min-clust-frac-start", "0.1", "--fgm-min-clust-frac-stop", "0.2",
        "--fgm-min-clust-frac-step", "0.1",
        "--fgm-merge-multiplier-start", "1.5", "--fgm-merge-multiplier-stop", "2.0",
        "--fgm-merge-multiplier-step", "0.5",
        *extra])
    rn.main()


def test_main_end_to_end_fast(monkeypatch, tmp_path):
    expr, truth = make_block_expression(n_samples=80, block_sizes=(30, 30, 30), seed=3)
    data_dir = _write_inputs(tmp_path, expr, _grn_from_blocks(truth))

    _run(monkeypatch, tmp_path, data_dir)  # default FGM parameters, no attenuation

    mods = tmp_path / "results" / "modules"
    names = sorted(p.name for p in mods.iterdir())
    assert names == ["t_fgm_attenuation.csv", "t_fgm_kme.csv", "t_filtered.gmt", "t_filtered_merged.gmt", "t_raw.gmt", "t_raw_merged.gmt"]
    raw, mraw = _read_gmt(mods / "t_raw.gmt"), _read_gmt(mods / "t_raw_merged.gmt")
    filt, mfilt = _read_gmt(mods / "t_filtered.gmt"), _read_gmt(mods / "t_filtered_merged.gmt")

    all_genes = set(expr.columns)
    for d in (raw, mraw):  # every gene of a non-noise CGM exactly once
        genes = [g for v in d.values() for g in v]
        assert len(genes) == len(set(genes)) and set(genes) <= all_genes
        assert len(genes) >= 0.6 * len(all_genes)  # Q75 CGM outlier filter removes ~25 %
    for d in (filt, mfilt):  # core sets are subsets of the raw ones, no noise sets
        assert not any(k.endswith("-1") for k in d)
        assert {g for v in d.values() for g in v} <= {g for v in raw.values() for g in v}

    # modules recovered: merged labels agree with planted blocks on the genes they contain
    lab = {g: k for k, v in mraw.items() for g in v if not k.endswith("-1")}
    genes = sorted(lab)
    assert adjusted_rand_score([truth[g] for g in genes], [lab[g] for g in genes]) > 0.8


def test_main_does_not_touch_repository_data_dirs(monkeypatch, tmp_path):
    """Guard: outputs only go beneath tmp_path (--output-dir), never the repo data/ or results/."""
    from conftest import DATA_DIR, ROOT
    before = sorted(str(p) for p in (*DATA_DIR.rglob("*"), *(ROOT / "results").rglob("*")))
    expr, truth = make_block_expression(n_samples=60, block_sizes=(25, 25), seed=4)
    data_dir = _write_inputs(tmp_path, expr, _grn_from_blocks(truth))
    _run(monkeypatch, tmp_path, data_dir, "--optimize-fgm")
    assert sorted(str(p) for p in (*DATA_DIR.rglob("*"), *(ROOT / "results").rglob("*"))) == before


def test_main_optimize_fgm_with_empty_shortlist_scores_unattenuated(monkeypatch, tmp_path):
    expr, truth = make_block_expression(n_samples=60, block_sizes=(25, 25), seed=4)
    data_dir = _write_inputs(tmp_path, expr, _grn_from_blocks(truth))
    monkeypatch.setattr(po, "select_attenuation_params", lambda *a, **k: [])  # skip Tier 1 search
    _run(monkeypatch, tmp_path, data_dir, "--optimize-fgm", "--signal-attenuation")
    mods = tmp_path / "results" / "modules"
    norm = pd.read_csv(mods / "t_fgm_attenuation.csv")
    assert len(norm) and (norm.n_ings == 0).all() and norm.corr_thr.isna().all() and norm.k.isna().all()
    assert np.isfinite(norm.knowledge_score).all()
    assert not (mods / "t_raw_failed_cgms.csv").exists()


@pytest.mark.slow
@pytest.mark.real_data
def test_main_real_subsample_unstubbed(monkeypatch, tmp_path, real_subsample):
    expr, truth, grn = real_subsample["expr"], real_subsample["truth"], real_subsample["grn"]
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    expr.to_csv(data_dir / "expr.csv")
    grn.to_csv(tmp_path / "grn.csv", index=False)
    _run(monkeypatch, tmp_path, data_dir, "--optimize-fgm", "--signal-attenuation")
    mods = tmp_path / "results" / "modules"
    assert len(list(mods.iterdir())) == 6  # 4 GMT + fgm_kme.csv + fgm_attenuation.csv
    raw = _read_gmt(mods / "t_raw.gmt")
    genes = [g for v in raw.values() for g in v]
    assert set(genes) <= set(expr.columns) and len(genes) == len(set(genes))


@pytest.fixture(scope="module")
def tiny_cgm_runs():
    """Two tiny CGMs (15 genes each) run through the real extract_all_fgms: sequential x2 and
    loky n_jobs=2 x2 (nothing stubbed; ~1 min in total)."""
    expr, truth = make_block_expression(n_samples=60, block_sizes=(15, 15), seed=8)
    cgm = pd.DataFrame({"module": [f"module_{truth[g]}" for g in expr.columns],
                        "core_module": [f"module_{truth[g]}" for g in expr.columns]}, index=expr.columns)
    net = pd.DataFrame(_grn_from_blocks(truth, per_block=30), columns=["t", "r"])
    kw = dict(best_umap_params={"n_neighbors": 8, "n_components": 4, "min_dist": 0.05},
              optimize_clust_params=True, fgm_min_clust_frac_lst=[0.2, 0.3],
              merge_size_multiplier_lst=[1.5], gene_network=net, run_signal_attenuation=True)
    run = lambda nj: pl.extract_all_fgms(expr, cgm, n_jobs=nj, **kw).sort_index()
    return {"truth": truth, "seq": [run(1), run(1)], "par": [run(2), run(2)]}


@pytest.mark.slow
def test_sequential_extract_all_fgms_is_reproducible(tiny_cgm_runs):
    a, b = tiny_cgm_runs["seq"]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.slow
def test_parallel_loky_output_is_structurally_valid(tiny_cgm_runs):
    truth = tiny_cgm_runs["truth"]
    for par in tiny_cgm_runs["par"]:
        assert set(par.index) == set(truth) and par.index.is_unique
        assert list(par.columns) == ["module", "module_core", "merged_module", "merged_module_core",
                                     "kme", "kme_qval"]
        for gene, row in par.iterrows():
            assert row["module"].startswith(f"module_{truth[gene]}_")
            assert row["merged_module"].startswith(f"module_{truth[gene]}_") or row["merged_module"] == "module_-1"


@pytest.mark.slow
def test_parallel_loky_matches_sequential(tiny_cgm_runs):
    seq = tiny_cgm_runs["seq"][0]
    for par in tiny_cgm_runs["par"]:
        pd.testing.assert_frame_equal(seq, par)

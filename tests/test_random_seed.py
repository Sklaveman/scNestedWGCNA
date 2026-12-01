"""`random_state` / `--random-seed` plumbing. Never asserts that seeds change outputs."""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scnestedwgcna import clustering as cl, pipeline as pl, parameter_optimization as po
from scnestedwgcna.cli import scnested_wgcna as rn

from conftest import make_block_expression


def _tiny_inputs():
    expr, truth = make_block_expression(n_samples=60, block_sizes=(15, 15), seed=8)
    rng = np.random.default_rng(0)
    pairs = [tuple(rng.choice([g for g in truth if truth[g] == b], 2, replace=False))
             for b in (0, 1) for _ in range(30)]
    return expr, pd.DataFrame(pairs, columns=["target", "regulator"])


UMAP = {"n_neighbors": 8, "n_components": 4, "min_dist": 0.05}


def _optimized_run(expr, net, seed, n_jobs=1, after_stage=lambda name: None):
    """CGM sweep -> CGM fit -> optimized FGM extraction."""
    params = po.get_cgm_params(expr, UMAP, True, [0.2, 0.3], net, random_state=seed)
    after_stage("cgm_sweep")
    cgm = pl.run_cgm_clustering(expr, params, random_state=seed)
    after_stage("cgm_fit")
    fgm = pl.extract_all_fgms(
        expr, cgm, UMAP, optimize_clust_params=True, fgm_min_clust_frac_lst=[0.2, 0.3],
        merge_size_multiplier_lst=[1.5], gene_network=net, n_jobs=n_jobs,
        return_embeddings=True, random_state=seed, run_signal_attenuation=True,
    )
    after_stage("fgm")
    return cgm, fgm


def test_optimized_pipeline_passes_seed_to_every_umap_fit_and_tier1(monkeypatch):
    expr, net = _tiny_inputs()
    umap_seeds, tier1_seeds, shortlists, per_stage = [], [], [], {}
    real_embed, real_tier1 = cl._embed, po.select_attenuation_params

    def embed(dissim, n_neighbors, min_dist, n_components, random_state):
        umap_seeds.append(random_state)
        return real_embed(dissim, n_neighbors, min_dist, n_components, random_state)

    def tier1(*args, **kwargs):
        tier1_seeds.append(kwargs["random_state"])
        shortlists.append(real_tier1(*args, **kwargs))
        return shortlists[-1]

    monkeypatch.setattr(cl, "_embed", embed)
    monkeypatch.setattr(po, "select_attenuation_params", tier1)
    _, fgm = _optimized_run(expr, net, 7,
                            after_stage=lambda name: per_stage.update({name: len(umap_seeds)}))

    assert fgm.attrs["failed_cgms"] == []  # a swallowed per-CGM error would hide calls
    assert 0 < per_stage["cgm_sweep"] < per_stage["cgm_fit"] < per_stage["fgm"]
    assert set(umap_seeds) == {7}
    assert tier1_seeds and set(tier1_seeds) == {7}
    assert all(shortlists)
    # finite knowledge_score is only set by Tier 2
    scores = pd.DataFrame(fgm.attrs["attenuation"])["knowledge_score"]
    assert np.isfinite(scores).all()


@pytest.mark.slow
def test_same_non_default_seed_reproduces_frames_across_runs_and_n_jobs():
    expr, net = _tiny_inputs()
    runs = [_optimized_run(expr, net, 7, n_jobs=n) for n in (1, 1, 2, 2)]
    for cgm, fgm in runs:
        assert fgm.attrs["failed_cgms"] == []
        pd.testing.assert_frame_equal(cgm, runs[0][0])
        pd.testing.assert_frame_equal(fgm, runs[0][1])
        # frame comparison: corr_thr/k are NaN where the unattenuated matrix won
        pd.testing.assert_frame_equal(pd.DataFrame(fgm.attrs["attenuation"]),
                                      pd.DataFrame(runs[0][1].attrs["attenuation"]), check_exact=True)


@pytest.mark.parametrize("argv,expected", [([], 42), (["--random-seed", "7"], 7), (["--random-seed", "0"], 0)])
def test_main_random_seed_reaches_every_stage(monkeypatch, tmp_path, argv, expected):
    pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 1.0, 5.0]},
                 index=["m1", "m2", "m3"]).to_csv(tmp_path / "in.csv")
    seen = {}

    def record(name, result):
        def fake(*args, **kwargs):
            seen[name] = kwargs["random_state"]
            return result
        return fake

    monkeypatch.setattr(rn, "topk_coexpression_filter", record(
        "topk_coexpression_filter", pd.DataFrame({"is_noise": [False, False]}, index=["a", "b"])))
    for name in ("get_umap_params", "get_cgm_params", "run_cgm_clustering", "extract_and_save_fgms"):
        monkeypatch.setattr(rn, name, record(name, UMAP))  # main() reads the UMAP keys
    monkeypatch.setattr(sys, "argv", ["prog", "--input-file", "in.csv", "--data-dir", str(tmp_path),
                                      "--output-dir", str(tmp_path / "out"), "--prefilter-genes", *argv])
    rn.main()
    assert seen == dict.fromkeys(
        ["topk_coexpression_filter", "get_umap_params", "get_cgm_params", "run_cgm_clustering",
         "extract_and_save_fgms"], expected)


@pytest.mark.parametrize("seed", ["-1", str(2**32), "1.5"])
def test_main_rejects_invalid_random_seed_before_loading(monkeypatch, seed):
    monkeypatch.setattr(rn, "load_and_filter_data", lambda *a: pytest.fail("data was loaded"))
    monkeypatch.setattr(sys, "argv", ["prog", "--input-file", "x.csv", "--random-seed", seed])
    # non-integers are rejected by argparse, out-of-range integers by validate_args
    with pytest.raises(SystemExit if seed == "1.5" else ValueError):
        rn.main()


def test_validate_args_accepts_largest_seed(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--input-file", "x.csv", "--random-seed", str(2**32 - 1)])
    rn.validate_args(rn.parse_arguments())


@pytest.mark.parametrize("seed", [None, 0, 41, 2**32 - 1])
def test_optimize_umap_params_per_trial_seeds(monkeypatch, seed):
    """get_cgms (the UMAP + HDBSCAN fit) is faked; only the seeds it receives matter."""
    expr, _ = make_block_expression(n_samples=64, block_sizes=(25, 25), seed=1)
    rng = np.random.default_rng(0)
    points = rng.normal(size=(50, 4))
    dissim = np.linalg.norm(points[:, None] - points[None], axis=2)
    modules = pd.DataFrame({"module": ["module_0"] * 25 + ["module_1"] * 25}, index=expr.columns)
    seeds = []

    def fake_get_cgms(expr_df, random_state, **params):
        seeds.append(random_state)
        return dissim, points, modules, None, SimpleNamespace(relative_validity_=0.5)

    monkeypatch.setattr(po, "get_cgms", fake_get_cgms)
    kwargs = {} if seed is None else {"random_state": seed}
    po.optimize_umap_params(expr, n_trials=10, **kwargs)

    offset = 0 if seed is None else seed - 42
    assert seeds == [(offset + k) % 2**32 for k in range(50)]  # k = trial.number * 5 + i
    assert all(0 <= s < 2**32 for s in seeds)
    if seed is None:
        assert seeds[:6] == [0, 1, 2, 3, 4, 5]

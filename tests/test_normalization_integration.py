"""Integration tests for the cell-type-aware poscounts normalization (src/normalization.py)."""
import importlib.util
import shutil
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest

from conftest import DATA_DIR, ROOT
from scnestedwgcna.normalization import (
    celltype_aware_size_factors,
    normalize_counts,
    normalize_seacells_adata,
    poscounts_size_factors,
)
from scnestedwgcna.cli import normalize as run_metacell_normalization

# ---------------------------------------------------------------- 1. synthetic ground truth


def _simulate(seed):
    rng = np.random.default_rng(seed)
    n_genes, n_per, n_groups = 2000, 12, 4
    base = rng.lognormal(1.0, 1.5, n_genes)
    changed = np.zeros(n_genes, bool)
    mean_g = []
    for g in range(n_groups):
        fc = np.ones(n_genes)
        sel = rng.random(n_genes) < 0.2
        fc[sel] = np.exp(rng.uniform(-np.log(4), np.log(4), sel.sum()))
        changed |= sel
        m = base * fc
        if g == 3:
            m[:30] = base[:30] * 20  # composition skew
        mean_g.append(m)
    depth = 5 * np.exp(rng.uniform(0, np.log(20), n_groups * n_per))
    grp = np.repeat([f"g{g}" for g in range(n_groups)], n_per)
    mu = np.vstack([mean_g[g] for g in range(n_groups) for _ in range(n_per)]) * depth[:, None]
    idx = [f"{g}_MC{i:02d}" for i, g in enumerate(grp)]
    counts = pd.DataFrame(rng.poisson(mu), index=idx, columns=[f"gene{i}" for i in range(n_genes)])
    unchanged = ~changed
    unchanged[:30] = False
    return counts, pd.Series(grp, index=idx), depth, unchanged


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_synthetic_ground_truth_beats_total_counts(seed):
    counts, groups, depth, unchanged = _simulate(seed)
    sf_new, _ = celltype_aware_size_factors(counts, groups)
    sf_tot = counts.sum(axis=1)

    def resid(sf):
        r = np.log(sf.values) - np.log(depth)
        return r - r.mean()  # global centering, not per group

    def offsets(r):
        return pd.Series(r).groupby(groups.values).mean()

    r_new, r_tot = resid(sf_new), resid(sf_tot)
    off_new, off_tot = offsets(r_new), offsets(r_tot)
    nums = dict(sd_new=r_new.std(), sd_tot=r_tot.std(), max_off_new=off_new.abs().max(), g3_off_tot=abs(off_tot["g3"]))

    assert np.corrcoef(np.log(sf_new.values), np.log(depth))[0, 1] > 0.98, nums
    assert nums["sd_new"] < 0.02, nums
    assert nums["sd_new"] < 0.5 * nums["sd_tot"], nums
    assert nums["max_off_new"] < 0.02, nums
    assert nums["g3_off_tot"] > 5 * nums["max_off_new"], nums

    # unchanged genes: across-group SD of log group means
    def mean_sd(norm):
        gm = norm.loc[:, unchanged].groupby(groups.values).mean()
        ok = (gm > 0).all(axis=0)  # log needs a positive mean in every group
        return np.log(gm.loc[:, ok]).std(axis=0, ddof=1).mean()

    sd_new = mean_sd(normalize_counts(counts, sf_new))
    sd_tot = mean_sd(normalize_counts(counts, sf_tot))
    assert sd_new < sd_tot, (sd_new, sd_tot, nums)


# ---------------------------------------------------------------- 2./3. real simulated files

SEACELLS_SRC = ROOT / "src" / "scnestedwgcna" / "cli" / "seacells.py"
REAL = {n: DATA_DIR / "metacells" / f"seacells_sum_{n}.csv" for n in ("1140", "2150", "d1k")}
GMT = DATA_DIR / "gene_modules" / "gtmodule_1140_multisim.gmt"


@pytest.fixture(scope="module")
def normalized_real(tmp_path_factory):
    out = {}
    for name, path in REAL.items():
        if not path.exists():
            continue
        o = tmp_path_factory.mktemp(name) / "norm.csv"
        run_metacell_normalization.main(["--input", str(path), "--output", str(o)])
        out[name] = o
    return out


@pytest.mark.parametrize("name", list(REAL))
def test_real_file_cli_output(name, normalized_real):
    if not REAL[name].exists():
        pytest.skip(f"{REAL[name]} not found")
    raw = pd.read_csv(REAL[name], index_col=0)
    out_path = normalized_real[name]
    norm = pd.read_csv(out_path, index_col=0)
    assert norm.shape == raw.shape
    assert list(norm.index) == list(raw.index) and list(norm.columns) == list(raw.columns)
    assert np.isfinite(norm.values).all() and (norm.values >= 0).all()
    assert np.median(norm.sum(axis=1)) == pytest.approx(1e4, rel=1e-6)

    sf = pd.read_csv(str(out_path)[:-4] + "_size_factors.csv")
    assert list(sf.columns) == ["metacell", "group", "size_factor"]
    assert np.isfinite(sf["size_factor"]).all() and (sf["size_factor"] > 0).all()
    scales = pd.read_csv(str(out_path)[:-4] + "_group_scales.csv")
    assert list(scales.columns) == ["group", "scale"]
    assert sorted(scales["group"]) == [f"pop{i}" for i in range(2, 9)]

    plain = poscounts_size_factors(raw.values)
    corr_plain = np.corrcoef(np.log(sf["size_factor"]), np.log(plain))[0, 1]
    corr_total = np.corrcoef(np.log(sf["size_factor"]), np.log(raw.sum(axis=1)))[0, 1]
    print(f"{name}: corr with poscounts {corr_plain:.4f}, with total counts {corr_total:.4f} (report only)")
    assert corr_plain > 0.99


def test_pipeline_compatibility_loader_adjacency_and_dominant_signal_attenuation(normalized_real):
    if not GMT.exists():
        pytest.skip(f"{GMT} not found")
    if "1140" not in normalized_real:
        pytest.skip("1140 metacell file not found")
    from scnestedwgcna.dominant_signal_attenuation import attenuate_dominant_signal, select_ings
    from scnestedwgcna.utils import load_and_filter_data
    from scnestedwgcna.graph import get_adjacency

    for name, path in normalized_real.items():
        df = load_and_filter_data(str(path))
        sub = df.loc[:, df.std() > 0].iloc[:, :200]
        adj = get_adjacency(sub.values, method="spearman")
        assert adj.shape == (sub.shape[1], sub.shape[1]) and not np.isnan(adj).any()

    df = load_and_filter_data(str(normalized_real["1140"]))
    mod1 = next(l.rstrip("\n").split("\t") for l in GMT.read_text().splitlines() if l.startswith("mod1\t"))
    genes = [g for g in mod1[2:] if g in df.columns]
    assert len(genes) > 50
    ings = select_ings(df[genes], corr_thr=0.5)
    assert len(ings) >= 2
    norm = attenuate_dominant_signal(df[genes], ings)
    assert norm.shape == df[genes].shape
    assert np.isfinite(norm.to_numpy()).all()


# ---------------------------------------------------------------- 4. run_seacells.main (stubbed SEACells)


@pytest.fixture
def sea():
    pytest.importorskip("scanpy")
    pytest.importorskip("anndata")
    saved = sys.modules.get("SEACells")
    sys.modules["SEACells"] = types.ModuleType("SEACells")
    try:
        spec = importlib.util.spec_from_file_location("src_run_seacells_norm", SEACELLS_SRC)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        if saved is None:
            sys.modules.pop("SEACells", None)
        else:
            sys.modules["SEACells"] = saved


def _meta_adata(batch=False):
    import anndata
    rng = np.random.default_rng(0)
    n_genes = 120
    base = rng.lognormal(3.0, 0.5, n_genes)
    X = rng.poisson(base * rng.uniform(0.7, 1.5, (18, 1)) * 10).astype(float)
    obs = pd.DataFrame(
        {"celltype": np.repeat(["T", "B", "NK"], 6), "metacell_size": 30},
        index=[f"{c}_MC{i}" for c in ("T", "B", "NK") for i in range(6)],
    )
    if batch:
        obs["batch"] = ["b1", "b2"] * 9
    ad = anndata.AnnData(X=X.copy(), obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]))
    ad.layers["raw"] = X.copy()
    return ad, X


def _run_main(sea, monkeypatch, tmp_path, ad, **kw):
    import anndata
    monkeypatch.setattr(__import__("scanpy"), "read_h5ad", lambda p: anndata.AnnData(X=np.zeros((2, 2))))
    monkeypatch.setattr(sea, "build_group_seacell_adata", lambda a, **k: (ad, None))
    sea.main("ignored.h5ad", "celltype", str(tmp_path / "raw.csv"), **kw)


def test_main_without_norm_flag_writes_only_raw_csv(sea, monkeypatch, tmp_path):
    ad, X = _meta_adata()
    _run_main(sea, monkeypatch, tmp_path, ad)
    assert [p.name for p in tmp_path.iterdir()] == ["raw.csv"]
    np.testing.assert_array_equal(pd.read_csv(tmp_path / "raw.csv", index_col=0).values, X)


@pytest.mark.parametrize("batch", [False, True])
def test_main_with_norm_flag_writes_normalized_outputs(sea, monkeypatch, tmp_path, batch):
    ad, X = _meta_adata(batch=batch)
    kw = {"batch_column": "batch"} if batch else {}
    _run_main(sea, monkeypatch, tmp_path, ad, out_norm_filename=str(tmp_path / "norm.csv"), **kw)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "norm.csv", "norm_group_scales.csv", "norm_size_factors.csv", "raw.csv"]
    # raw CSV unchanged
    np.testing.assert_array_equal(pd.read_csv(tmp_path / "raw.csv", index_col=0).values, X)
    norm = pd.read_csv(tmp_path / "norm.csv", index_col=0)
    expected, sf_df, scale = normalize_seacells_adata(ad, by_batch=batch)
    np.testing.assert_allclose(norm.values, expected.values, rtol=1e-9)
    assert list(norm.index) == list(ad.obs_names)
    sf = pd.read_csv(tmp_path / "norm_size_factors.csv")
    assert list(sf.columns) == ["metacell", "group", "size_factor"]
    if batch:
        assert set(sf["group"]) == {"T__b1", "T__b2", "B__b1", "B__b2", "NK__b1", "NK__b2"}
    sc_ = pd.read_csv(tmp_path / "norm_group_scales.csv")
    assert list(sc_.columns) == ["group", "scale"] and set(sc_["group"]) == set(sf["group"])


def test_main_passes_min_mean_target_total_and_log1p(sea, monkeypatch, tmp_path):
    ad, _ = _meta_adata()
    _run_main(sea, monkeypatch, tmp_path, ad, out_norm_filename=str(tmp_path / "n.csv"),
              target_total=500.0, log1p=True, exclude_regex="^g1")
    got = pd.read_csv(tmp_path / "n.csv", index_col=0)
    expected, _, _ = normalize_seacells_adata(ad, exclude_regex="^g1", target_total=500.0, log1p=True)
    np.testing.assert_allclose(got.values, expected.values, rtol=1e-9)


# ---------------------------------------------------------------- 5. DESeq2 equivalence


def test_poscounts_matches_deseq2(tmp_path):
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript not available; DESeq2 equivalence not verified")
    chk = subprocess.run(["Rscript", "-e", 'q(status = !requireNamespace("DESeq2", quietly=TRUE))'],
                         capture_output=True)
    if chk.returncode != 0:
        pytest.skip("R package DESeq2 is not installed; DESeq2 equivalence not verified")
    path = REAL["1140"]
    if not path.exists():
        pytest.skip(f"{path} not found")
    raw = pd.read_csv(path, index_col=0)
    out = tmp_path / "sf.csv"
    r = (f'm <- t(as.matrix(read.csv("{path}", row.names=1, check.names=FALSE))); '
         'storage.mode(m) <- "integer"; '
         'sf <- DESeq2::estimateSizeFactorsForMatrix(m, type="poscounts") ; '
         f'write.csv(data.frame(sf=sf), "{out}")')
    r = r.replace('DESeq2::estimateSizeFactorsForMatrix(m, type="poscounts")',
                  'sizeFactors(DESeq2::estimateSizeFactors(DESeq2::DESeqDataSetFromMatrix(m, '
                  'data.frame(row.names=colnames(m)), ~1), type="poscounts"))')
    subprocess.run(["Rscript", "-e", r], check=True)
    ref = pd.read_csv(out, index_col=0)["sf"].values
    ours = poscounts_size_factors(raw.values)
    d = np.log(ours) - np.log(ref)
    d = d - d.mean()  # both are only defined up to the geometric-mean convention
    assert np.corrcoef(np.log(ours), np.log(ref))[0, 1] > 0.999
    assert np.abs(d).max() < 0.01

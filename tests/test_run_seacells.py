"""run_seacells.py needs the separate `seacells_env` (SEACells package). Here it is
imported with a stub `SEACells` module, so only its pure helpers and CLI surface are
tested; build_group_seacell_adata()/main() (real SEACells + hard-coded data path) are NOT run."""
import ast
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

SRC = ROOT / "src" / "scnestedwgcna" / "cli" / "seacells.py"


@pytest.fixture(scope="module")
def sea():
    pytest.importorskip("scanpy")
    pytest.importorskip("anndata")
    saved = sys.modules.get("SEACells")
    sys.modules["SEACells"] = types.ModuleType("SEACells")  # stub: real pkg lives in seacells_env
    try:
        spec = importlib.util.spec_from_file_location("src_run_seacells", SRC)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        if saved is None:
            sys.modules.pop("SEACells", None)
        else:
            sys.modules["SEACells"] = saved


def test_source_parses_and_declares_out_filename_cli_arg():
    tree = ast.parse(SRC.read_text())
    flags = [
        c.args[0].value
        for c in ast.walk(tree)
        if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "add_argument"
        and c.args and isinstance(c.args[0], ast.Constant)
    ]
    assert "--out-filename" in flags  # bug fixed relative to run_seacells.py
    assert {"--adata-path", "--celltype-column", "--out-adataname", "--build-kernel-on"} <= set(flags)
    assert {"--out-norm-filename", "--min-mean", "--exclude-regex", "--target-total", "--log1p"} <= set(flags)


def test_cli_numeric_options_are_typed():
    """--min-cells / --min-celltype-size are ints, --use-gpu goes through str2bool."""
    tree = ast.parse(SRC.read_text())
    types_ = {}
    for c in ast.walk(tree):
        if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "add_argument":
            name = c.args[0].value if c.args and isinstance(c.args[0], ast.Constant) else None
            if name in ("--min-cells", "--min-celltype-size", "--use-gpu"):
                types_[name] = {k.arg: getattr(k.value, "id", None) for k in c.keywords}.get("type")
    assert types_ == {"--min-cells": "int", "--min-celltype-size": "int", "--use-gpu": "str2bool"}


def test_str2bool(sea):
    import argparse
    assert [sea.str2bool(v) for v in ("True", "1", "yes", "False", "0", "no")] == [True] * 3 + [False] * 3
    with pytest.raises(argparse.ArgumentTypeError):
        sea.str2bool("maybe")


def test_normalization_helpers_are_removed(sea):
    assert not hasattr(sea, "convert_to_tp")
    assert not hasattr(sea, "normalize_metacells")


def test_main_saves_only_raw_counts_csv(sea, monkeypatch):
    """main() must write exactly one CSV (at out_filename) holding the raw summed
    metacell counts: no TP10K, no per-metacell-size scaling, no *_norm.csv."""
    import anndata
    import scipy.sparse as sp

    X = np.array([[10.0, 20.0, 0.0], [31.0, 61.0, 7.0]])  # not divisible by size: no flooring
    meta = anndata.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"metacell_size": [10, 30]}, index=["m1", "m2"]),
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
    )
    monkeypatch.setattr(__import__("scanpy"), "read_h5ad", lambda path: anndata.AnnData(X=np.zeros((2, 3))))
    monkeypatch.setattr(sea, "build_group_seacell_adata", lambda adata, **kw: (meta, None))

    written = {}
    monkeypatch.setattr(
        pd.DataFrame, "to_csv",
        lambda self, path, **kw: written.__setitem__(str(path), self.copy()),
    )
    sea.main("ignored.h5ad", "celltype", "out.csv")

    assert list(written) == [str(Path(p)) for p in written]  # sanity
    assert len(written) == 1
    (path, df), = written.items()
    assert path == "out.csv" and "_norm" not in path  # out_filename is used as the CSV path
    np.testing.assert_array_equal(df.values, X)
    assert list(df.index) == ["m1", "m2"] and list(df.columns) == ["g1", "g2", "g3"]


def test_suppress_warnings_contextmanager_exists(sea):
    import warnings
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with sea.suppress_warnings([UserWarning]):
            warnings.warn("x", UserWarning)
    assert not rec


def _stub_main(sea, monkeypatch, tmp_path=None):
    import anndata
    import scipy.sparse as sp

    meta = anndata.AnnData(
        X=sp.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0]])),
        obs=pd.DataFrame({"metacell_size": [10, 30]}, index=["m1", "m2"]),
        var=pd.DataFrame(index=["g1", "g2"]),
    )
    seen = {}
    monkeypatch.setattr(__import__("scanpy"), "read_h5ad", lambda path: anndata.AnnData(X=np.zeros((2, 2))))
    monkeypatch.setattr(
        sea, "build_group_seacell_adata", lambda adata, **kw: (seen.update(kw), (meta, None))[1]
    )
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, path, **kw: None)
    return meta, seen


def test_main_returns_adata_and_passes_build_kernel_on(sea, monkeypatch):
    meta, seen = _stub_main(sea, monkeypatch)
    out = sea.main("ignored.h5ad", "celltype", "out", build_kernel_on="X_scvi")
    assert out is meta
    assert seen["build_kernel_on"] == "X_scvi"


def test_main_default_build_kernel_on_and_no_adata_written(sea, monkeypatch, tmp_path):
    meta, seen = _stub_main(sea, monkeypatch)
    sea.main("ignored.h5ad", "celltype", "out")
    assert seen["build_kernel_on"] == "X_pca"
    assert list(tmp_path.iterdir()) == []


def test_main_writes_adata_to_out_adata_path(sea, monkeypatch, tmp_path):
    import anndata
    _stub_main(sea, monkeypatch)
    path = tmp_path / "metacells.h5ad"
    sea.main("ignored.h5ad", "celltype", "out", out_adataname=str(path))
    back = anndata.read_h5ad(path)
    assert list(back.obs_names) == ["m1", "m2"] and list(back.var_names) == ["g1", "g2"]
    np.testing.assert_array_equal(back.X.toarray(), [[1, 2], [3, 4]])


def _fake_seacells(monkeypatch, set_label):
    """Fake SEACells whose fit() optionally writes obs["SEACell"] and then raises RuntimeWarning."""
    import anndata

    class Model:
        def __init__(self, adata, **kw):
            self.adata = adata

        def construct_kernel_matrix(self):
            pass

        def initialize_archetypes(self):
            pass

        def fit(self):
            if set_label:
                self.adata.obs["SEACell"] = [f"SEACell-{i % 2}" for i in range(self.adata.n_obs)]
            raise RuntimeWarning("max_iter reached")

    def summarize(adata, SEACells_label, summarize_layer):
        names = list(adata.obs[SEACells_label].cat.categories)
        return anndata.AnnData(X=np.ones((len(names), adata.n_vars)), obs=pd.DataFrame(index=names))

    mod = types.ModuleType("SEACells")
    mod.core = types.SimpleNamespace(SEACells=Model, summarize_by_SEACell=summarize)
    monkeypatch.setitem(sys.modules, "SEACells", mod)


def _tiny_adata():
    import anndata
    a = anndata.AnnData(X=np.ones((40, 5)))
    a.obs["celltype"] = "A"
    a.obsm["X_pca"] = np.random.default_rng(0).normal(size=(40, 3))
    a.layers["counts"] = np.ones((40, 5))
    return a


def test_nonconvergence_with_assignments_warns_and_continues(sea, monkeypatch):
    _fake_seacells(monkeypatch, set_label=True)
    with pytest.warns(UserWarning, match="did not converge"):
        meta, _ = sea.build_group_seacell_adata(
            _tiny_adata(), min_cells_per_metacell=20, min_celltype_size=10, summarize_layer="counts"
        )
    assert list(meta.obs_names) == ["A_MC000", "A_MC001"]
    assert list(meta.obs["metacell_size"]) == [20, 20]


def test_nonconvergence_without_assignments_reraises(sea, monkeypatch):
    _fake_seacells(monkeypatch, set_label=False)
    with pytest.raises(RuntimeWarning, match="max_iter"):
        sea.build_group_seacell_adata(
            _tiny_adata(), min_cells_per_metacell=20, min_celltype_size=10, summarize_layer="counts"
        )


def test_import_seacells_error_names_github_url(sea, monkeypatch):
    monkeypatch.setitem(sys.modules, "SEACells", None)  # makes `import SEACells` raise ImportError
    with pytest.raises(ImportError) as exc:
        sea._import_seacells()
    assert sea.SEACELLS_URL in str(exc.value)
    assert "github.com/dpeerlab/SEACells" in str(exc.value)
    assert "uv pip install" in str(exc.value)


def test_import_seacells_error_shows_underlying_cause(sea, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name == "SEACells":
            raise ModuleNotFoundError("No module named 'IPython'", name="IPython")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match="IPython"):
        sea._import_seacells()


def test_main_fails_on_missing_seacells_before_reading_input(sea, monkeypatch):
    monkeypatch.setitem(sys.modules, "SEACells", None)
    with pytest.raises(ImportError, match="github.com/dpeerlab/SEACells"):
        sea.main(adata_path="does_not_exist.h5ad", celltype_column="x", out_filename="o.csv")

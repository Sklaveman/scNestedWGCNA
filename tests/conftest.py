"""Shared setup for the src test-suite.

The library is imported as ``scnestedwgcna`` (install with ``pip install -e .``).
Real-data fixtures live in tests/data/.
"""
import os

# Thread caps must be set BEFORE numpy / numba / umap are imported.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ[_v] = "2"

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
FIX_DIR = TESTS_DIR / "data"
REAL_CSV = FIX_DIR / "real_subsample_expr.csv"
DATA_DIR = ROOT / "data"  # optional local-only data (git-ignored); tests using it skip when absent


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: slow test (UMAP/HDBSCAN pipelines); run with --runslow")
    config.addinivalue_line("markers", "real_data: uses the subsampled real 1140 dataset")


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run tests marked slow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow test; use --runslow to enable")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def make_block_expression(n_samples=80, block_sizes=(30, 30, 30), noise=0.3, seed=0):
    """Small synthetic metacell x gene matrix with len(block_sizes) co-expressed
    gene blocks (each driven by one latent factor), strictly positive.
    Columns are named b{block}_g{i}.  Returns (df, truth dict gene->block)."""
    rng = np.random.default_rng(seed)
    cols, truth, parts = [], {}, []
    for b, size in enumerate(block_sizes):
        latent = rng.normal(size=(n_samples, 1))
        loadings = rng.uniform(0.8, 1.2, size=(1, size))
        x = latent * loadings + noise * rng.normal(size=(n_samples, size))
        parts.append(np.exp(x))
        for i in range(size):
            name = f"b{b}_g{i}"
            cols.append(name)
            truth[name] = b
    df = pd.DataFrame(np.hstack(parts), columns=cols,
                      index=[f"mc{i}" for i in range(n_samples)])
    return df, truth


@pytest.fixture(scope="session")
def block_data():
    """80 metacells x 90 genes (3 blocks of 30)."""
    return make_block_expression()


@pytest.fixture(scope="session")
def block_df(block_data):
    return block_data[0]


@pytest.fixture(scope="session")
def block_pathways(block_data):
    """gene -> set(pathway) where pathway == true block (so knowledge edges
    exactly match the planted modules)."""
    _, truth = block_data
    return {g: {f"P{b}"} for g, b in truth.items()}


@pytest.fixture(scope="session")
def real_subsample():
    """Subsample of the real 1140 dataset (committed in tests/data): 120 metacells x
    170 genes (3 ground-truth modules x 50 genes + 20 noise genes), plus a
    GRN restricted to those genes and the gene -> ground-truth-module map."""
    expr = pd.read_csv(REAL_CSV, index_col=0)
    truth = pd.read_csv(FIX_DIR / "real_subsample_truth.csv", index_col=0)["module"].to_dict()
    grn = pd.read_csv(FIX_DIR / "real_subsample_grn.csv")
    return {"expr": expr, "truth": truth, "grn": grn}

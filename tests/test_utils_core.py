"""Pure-numpy / pandas helpers (graph.py, utils.py) (fast, no UMAP)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from scnestedwgcna.graph import (
    core_decomposition,
    errode_clusters,
    get_adjacency,
    symmetrize,
)
from scnestedwgcna.utils import save_modules_to_gmt, suppress_warnings


# ---------------------------------------------------------------- get_adjacency
@pytest.fixture
def perfect_corr_matrix():
    # col0 and col1 perfectly positively correlated, col2 perfectly negative to col0
    x = np.arange(10, dtype=float)
    return np.column_stack([x, 2 * x + 1, -x])


def test_adjacency_unsigned_pearson_values(perfect_corr_matrix):
    adj = get_adjacency(perfect_corr_matrix, alpha=2, signed=False, method="pearson")
    # |r| == 1 everywhere -> adjacency 1 everywhere
    np.testing.assert_allclose(adj, np.ones((3, 3)), atol=1e-6)


def test_adjacency_signed_maps_negative_corr_to_zero(perfect_corr_matrix):
    adj = get_adjacency(perfect_corr_matrix, alpha=2, signed=True, method="pearson")
    # r=+1 -> ((1+1)/2)^2 = 1 ; r=-1 -> 0
    assert adj[0, 1] == pytest.approx(1.0, abs=1e-6)
    assert adj[0, 2] == pytest.approx(0.0, abs=1e-6)


def test_adjacency_alpha_is_the_power():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 4))
    a1 = get_adjacency(x, alpha=1, signed=False)
    a3 = get_adjacency(x, alpha=3, signed=False)
    np.testing.assert_allclose(a3, a1**3, atol=1e-5)  # float32 rounding


def test_adjacency_is_float64_symmetric_unit_diagonal():
    rng = np.random.default_rng(2)
    adj = get_adjacency(rng.normal(size=(30, 6)), signed=True, method="spearman")
    assert adj.dtype == np.float64
    assert adj.shape == (6, 6)
    np.testing.assert_allclose(adj, adj.T, atol=1e-6)
    np.testing.assert_allclose(np.diag(adj), 1.0, atol=1e-6)
    assert adj.min() >= 0 and adj.max() <= 1 + 1e-6


def test_adjacency_spearman_is_rank_based_monotone_invariant():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 3))
    y = x.copy()
    y[:, 0] = np.exp(3 * y[:, 0])  # monotone transform leaves ranks unchanged
    np.testing.assert_allclose(
        get_adjacency(x, method="spearman"), get_adjacency(y, method="spearman"), atol=1e-5
    )
    # ...but Pearson is NOT invariant
    assert not np.allclose(get_adjacency(x, method="pearson"), get_adjacency(y, method="pearson"), atol=1e-3)


def test_adjacency_method_is_case_insensitive(perfect_corr_matrix):
    np.testing.assert_allclose(
        get_adjacency(perfect_corr_matrix, method="Pearson"),
        get_adjacency(perfect_corr_matrix, method="pearson"),
    )


def test_adjacency_unknown_method_raises(perfect_corr_matrix):
    with pytest.raises(ValueError, match="not supported"):
        get_adjacency(perfect_corr_matrix, method="kendall")


def test_adjacency_constant_gene_gives_nan_row():
    # Documenting behaviour: a zero-variance gene yields NaN correlation
    x = np.column_stack([np.arange(10.0), np.ones(10)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adj = get_adjacency(x, method="pearson")
    assert np.isnan(adj[0, 1]) and np.isnan(adj[1, 1])


# ------------------------------------------------------------------- symmetrize
def test_symmetrize_averages_with_transpose():
    m = np.array([[1.0, 2.0], [4.0, 3.0]])
    out = symmetrize(m)
    np.testing.assert_allclose(out, [[1.0, 3.0], [3.0, 3.0]])
    np.testing.assert_allclose(out, out.T)


def test_symmetrize_idempotent_on_symmetric_input():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(symmetrize(m), m)


# ------------------------------------------------------------ core_decomposition
def _clique_plus_pendant():
    """4-clique (nodes 0-3, weight 1) plus node 4 attached to node 0 only (weight 1)."""
    a = np.zeros((5, 5))
    for i in range(4):
        for j in range(4):
            if i != j:
                a[i, j] = 1
    a[0, 4] = a[4, 0] = 1
    return a


def test_core_decomposition_removes_pendant_first():
    a = _clique_plus_pendant()
    idx, deg = core_decomposition(a)
    assert idx[0] == 4  # lowest-connectivity node peeled first
    assert sorted(idx.tolist()) == [0, 1, 2, 3, 4]  # a permutation
    # degeneracy[i] is the node's connectivity at the moment it is peeled: pendant has weight 1
    assert deg[0] == pytest.approx(1.0)
    assert deg.tolist() == [1.0, 3.0, 2.0, 1.0, 0.0]  # hand-derived: pendant 1, then clique 3,2,1,0


def test_core_decomposition_degeneracy_peaks_in_the_clique():
    a = _clique_plus_pendant()
    idx, deg = core_decomposition(a)
    # the max-degeneracy position marks the start of the dense core: {0,1,2,3}
    core = set(idx[np.argmax(deg):].tolist())
    assert core == {0, 1, 2, 3}


def test_core_decomposition_does_not_mutate_input():
    a = _clique_plus_pendant()
    before = a.copy()
    core_decomposition(a)
    np.testing.assert_array_equal(a, before)


# -------------------------------------------------------------- errode_clusters
def _dissim_two_blocks():
    """Genes 0-4: tight block A (dissim .1), genes 5-9: tight block B (.1),
    one loosely attached gene in each block (index 4 and 9, dissim .8 to peers)."""
    n = 10
    d = np.full((n, n), 1.0)
    for blk in (range(0, 5), range(5, 10)):
        for i in blk:
            for j in blk:
                d[i, j] = 0.1
    for loose in (4, 9):
        blk = range(0, 5) if loose == 4 else range(5, 10)
        for j in blk:
            if j != loose:
                d[loose, j] = d[j, loose] = 0.8
    np.fill_diagonal(d, 0.0)
    return d


def test_errode_integer_labels_drops_loose_gene_to_noise():
    d = _dissim_two_blocks()
    labels = np.array([0] * 5 + [1] * 5)
    out = errode_clusters(labels, d)
    assert out[4] == -1 and out[9] == -1
    assert set(out[:4]) == {0} and set(out[5:9]) == {1}


def test_errode_does_not_mutate_input_labels():
    d = _dissim_two_blocks()
    labels = np.array([0] * 5 + [1] * 5)
    before = labels.copy()
    errode_clusters(labels, d)
    np.testing.assert_array_equal(labels, before)


def test_errode_core_is_subset_of_original_cluster():
    d = _dissim_two_blocks()
    labels = np.array([0] * 5 + [1] * 5)
    out = errode_clusters(labels, d)
    # every gene is either noise or keeps its own original label
    assert np.all((out == labels) | (out == -1))


def test_errode_string_labels_uses_string_minus_one():
    d = _dissim_two_blocks()
    labels = np.array(["a"] * 5 + ["b"] * 5, dtype=object)
    out = errode_clusters(labels, d)
    assert out[4] == "-1" and out[9] == "-1"
    assert out[0] == "a" and out[5] == "b"


def test_errode_integer_labels_skips_noise_minus_one_rows_gracefully():
    # integer branch iterates range(max+1) -> -1 noise genes are untouched
    d = _dissim_two_blocks()
    labels = np.array([0] * 4 + [-1] + [1] * 5)
    out = errode_clusters(labels, d)
    assert out[4] == -1


def test_errode_integer_labels_with_gap_label():
    d = _dissim_two_blocks()
    labels = np.array([0] * 5 + [2] * 5)
    out = errode_clusters(labels, d)  # should ideally just work
    assert out[0] == 0 and out[5] == 2


def test_errode_singleton_cluster():
    d = _dissim_two_blocks()
    labels = np.array(["a"] * 9 + ["b"], dtype=object)
    out = errode_clusters(labels, d)
    assert len(out) == 10
    assert out[9] == "-1"  # <2 genes: no core


# ---------------------------------------------------------- save_modules_to_gmt
def test_gmt_roundtrip_from_dict(tmp_path):
    f = tmp_path / "m.gmt"
    save_modules_to_gmt({"m1": ["g1", "g2"], "m2": ["g3"]}, str(f))
    lines = f.read_text().splitlines()
    assert lines == ["m1\tm1\tg1\tg2", "m2\tm2\tg3"]


def test_gmt_from_dataframe_groups_by_module(tmp_path):
    f = tmp_path / "m.gmt"
    df = pd.DataFrame({"gene": ["a", "b", "c"], "module": ["x", "y", "x"]})
    save_modules_to_gmt(df, str(f))
    lines = sorted(f.read_text().splitlines())
    assert lines == ["x\tx\ta\tc", "y\ty\tb"]


def test_gmt_dataframe_missing_columns_raises(tmp_path):
    with pytest.raises(ValueError):
        save_modules_to_gmt(pd.DataFrame({"Gene": ["a"], "Module": ["x"]}), str(tmp_path / "m.gmt"))


def test_gmt_missing_columns_message_mentions_gene_and_module(tmp_path):
    with pytest.raises(ValueError) as e:
        save_modules_to_gmt(pd.DataFrame({"Gene": ["a"], "Module": ["x"]}), str(tmp_path / "m.gmt"))
    assert "gene" in str(e.value) and "module" in str(e.value)


def test_gmt_bad_type_raises(tmp_path):
    with pytest.raises(TypeError):
        save_modules_to_gmt([("m", ["g"])], str(tmp_path / "m.gmt"))


def test_gmt_empty_dict_writes_empty_file(tmp_path):
    f = tmp_path / "m.gmt"
    try:
        save_modules_to_gmt({}, str(f))
    except Exception as e:  # document actual behaviour rather than assume
        pytest.fail(f"empty dict should not crash, got {type(e).__name__}: {e}")
    assert f.read_text() == ""


# -------------------------------------------------------------- suppress_warnings
def test_suppress_warnings_silences_only_listed_categories():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with suppress_warnings([UserWarning]):
            warnings.warn("hidden", UserWarning)
            warnings.warn("shown", RuntimeWarning)
    msgs = [str(w.message) for w in rec]
    assert "hidden" not in msgs and "shown" in msgs

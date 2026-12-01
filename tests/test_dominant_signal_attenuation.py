"""src/dominant_signal_attenuation.py: select_ings and attenuate_dominant_signal.

Synthetic data Y_ij = a_j + b_j * f_i + noise on the log scale, X = expm1(Y) (a_j = 6 keeps X >= 0).
The brute-force helpers below re-implement the method of prompt_v2.txt section 2 with explicit
per-gene loops, as an oracle for the vectorized code."""
import numpy as np
import pandas as pd
import pytest

from scnestedwgcna.dominant_signal_attenuation import attenuate_dominant_signal, select_ings

N, G, N_INGS = 300, 40, 8
INGS = [f"g{i}" for i in range(N_INGS)]


def make_data(seed=0):
    """Returns (X linear, Y log, f latent, b slopes). INGS genes g0..g7 have slope 1; the other
    32 genes have slopes from -1.5 to 1.5 (negative and near-zero included)."""
    rng = np.random.default_rng(seed)
    f = rng.normal(size=N)
    b = np.concatenate([np.ones(N_INGS), np.linspace(-1.5, 1.5, G - N_INGS)])
    Y = 6.0 + np.outer(f, b) + 0.3 * rng.normal(size=(N, G))
    cols = [f"g{i}" for i in range(G)]
    X = pd.DataFrame(np.expm1(Y), columns=cols, index=[f"mc{i}" for i in range(N)])
    return X, Y, f, b


def loo_dominant_signal(Y, idx):
    """n x G matrix of dominant signals: mean over INGS, leave-one-out for INGS genes (explicit loop)."""
    p = len(idx)
    f = Y[:, idx].mean(axis=1)
    F = np.tile(f[:, None], (1, Y.shape[1]))
    for j in idx:
        F[:, j] = (p * f - Y[:, j]) / (p - 1)
    return F


def brute_force(Y, idx, k):
    """Per-gene loop; returns (corrected, r per gene, F)."""
    F = loo_dominant_signal(Y, idx)
    out, rs = Y.copy(), np.zeros(Y.shape[1])
    for j in range(Y.shape[1]):
        fc, yc = F[:, j] - F[:, j].mean(), Y[:, j] - Y[:, j].mean()
        sff, syy = (fc**2).sum(), (yc**2).sum()
        if sff == 0 or syy == 0:
            continue
        b = (fc * yc).sum() / sff
        rs[j] = (fc * yc).sum() / np.sqrt(sff * syy)
        out[:, j] = Y[:, j] - abs(rs[j]) ** k * b * fc
    return out, rs, F


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


@pytest.fixture(scope="module")
def data():
    return make_data()


# 1 ------------------------------------------------------------------------------------
def test_k0_decorrelates_non_ings_genes_and_recovers_slopes(data):
    X, Y, f, b = data
    out = attenuate_dominant_signal(X, INGS, k=0)
    f_ings = np.log1p(X[INGS].to_numpy()).mean(axis=1)
    removed = np.log1p(X.to_numpy()) - out.to_numpy()
    fc = f_ings - f_ings.mean()
    for j in range(N_INGS, G):
        assert abs(corr(out.iloc[:, j].to_numpy(), f_ings)) < 1e-8
        # removed part = slope * centered dominant signal, so removed / fc is the constant slope
        slope = removed[:, j] / fc
        np.testing.assert_allclose(slope, slope[0], atol=1e-8)
        # tolerance: sd of the OLS slope is 0.3/sqrt(300) = 0.017 plus ~1% attenuation from the
        # noise in f_ings; 0.08 is ~4 sd
        assert slope[0] == pytest.approx(b[j], abs=0.08)


# 2 ------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [0, 2])
def test_vectorized_equals_brute_force_loop(data, k):
    X, _, _, _ = data
    Y = np.log1p(X.to_numpy())
    idx = [X.columns.get_loc(g) for g in INGS]
    expected, _, _ = brute_force(Y, idx, k)
    got = attenuate_dominant_signal(X, INGS, k=k)
    np.testing.assert_allclose(got.to_numpy(), expected, atol=1e-10)


def test_ings_order_does_not_matter(data):
    X = data[0]
    a = attenuate_dominant_signal(X, INGS, k=2)
    b = attenuate_dominant_signal(X, INGS[::-1], k=2)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-12)


# 3 ------------------------------------------------------------------------------------
def test_leave_one_out_ings_gene_is_orthogonal_to_loo_but_not_to_full_dominant_signal(data):
    X = data[0]
    Y = np.log1p(X.to_numpy())
    idx = list(range(N_INGS))
    out = attenuate_dominant_signal(X, INGS, k=0).to_numpy()
    f_full = Y[:, idx].mean(axis=1)
    F = loo_dominant_signal(Y, idx)
    for j in idx:
        assert abs(corr(out[:, j], F[:, j])) < 1e-8          # orthogonal to what was used
        # the gene's own noise is in f_full (weight 1/8), so it must NOT be orthogonal to it
        assert abs(corr(out[:, j], f_full)) > 1e-2


# 4 ------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [0, 1, 2, 4])
def test_column_means_are_preserved(data, k):
    X = data[0]
    out = attenuate_dominant_signal(X, INGS, k=k)
    np.testing.assert_allclose(out.mean().to_numpy(), np.log1p(X).mean().to_numpy(), atol=1e-10)


# 5 ------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_variance_fraction_after_correction(data, k):
    X = data[0]
    Y = np.log1p(X.to_numpy())
    idx = list(range(N_INGS))
    _, r, _ = brute_force(Y, idx, k)
    out = attenuate_dominant_signal(X, INGS, k=k).to_numpy()
    w = np.abs(r) ** k
    expected = 1 - r**2 * (2 * w - w**2)
    np.testing.assert_allclose(out.var(axis=0) / Y.var(axis=0), expected, atol=1e-10)


# 6 ------------------------------------------------------------------------------------
def test_abs_correlation_with_dominant_signal_is_non_decreasing_in_k(data):
    X = data[0]
    Y = np.log1p(X.to_numpy())
    idx = list(range(N_INGS))
    _, r, _ = brute_force(Y, idx, 0)
    genes = [j for j in range(N_INGS, G) if 0 < abs(r[j]) < 1]
    assert len(genes) > 20
    f = Y[:, idx].mean(axis=1)  # the dominant signal of every non-INGS gene
    ks = [0, 0.5, 1, 2, 3, 4]
    c = np.array([[abs(corr(attenuate_dominant_signal(X, INGS, k=k).iloc[:, j].to_numpy(), f))
                   for k in ks] for j in genes])
    assert (np.diff(c, axis=1) >= -1e-12).all()
    assert (c[:, 0] < 1e-8).all() and (c[:, -1] > c[:, 0]).all()


# 7 ------------------------------------------------------------------------------------
def test_anticorrelated_gene_is_decorrelated_at_k0(data):
    X, _, _, b = data
    j = int(np.argmin(b))                                  # slope -1.5
    assert b[j] < 0
    f = np.log1p(X[INGS].to_numpy()).mean(axis=1)
    assert corr(np.log1p(X.iloc[:, j].to_numpy()), f) < -0.9
    out = attenuate_dominant_signal(X, INGS, k=0)
    assert abs(corr(out.iloc[:, j].to_numpy(), f)) < 1e-8
    # removed part has the negative slope
    removed = np.log1p(X.iloc[:, j].to_numpy()) - out.iloc[:, j].to_numpy()
    assert np.polyfit(f - f.mean(), removed, 1)[0] < -1.0


# 8 ------------------------------------------------------------------------------------
def test_constant_gene_is_unchanged_and_output_is_finite(data):
    X = data[0].copy()
    X["const"] = 3.0
    out = attenuate_dominant_signal(X, INGS, k=2)
    np.testing.assert_allclose(out["const"].to_numpy(), np.log1p(3.0), atol=1e-12)
    assert np.isfinite(out.to_numpy()).all()


def test_gene_with_zero_dominant_signal_variance_is_unchanged():
    # INGS = {a, c} with c constant: a's leave-one-out dominant signal is c, i.e. constant
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.uniform(1, 5, 50), "c": 2.0, "d": rng.uniform(1, 5, 50)})
    out = attenuate_dominant_signal(X, ["a", "c"], k=2)
    np.testing.assert_allclose(out["a"].to_numpy(), np.log1p(X["a"].to_numpy()), atol=1e-12)
    np.testing.assert_allclose(out["c"].to_numpy(), np.log1p(2.0), atol=1e-12)
    assert np.isfinite(out.to_numpy()).all()


# 9 ------------------------------------------------------------------------------------
def test_sparse_genes_with_many_zeros_give_finite_output(data):
    X = data[0].copy()
    rng = np.random.default_rng(3)
    mask = rng.random(X.shape) < 0.7
    mask[:, N_INGS:N_INGS + 2] = True                      # two all-zero (non-INGS) genes
    X = X.mask(mask, 0.0)
    for k in (0, 2):
        out = attenuate_dominant_signal(X, INGS, k=k)
        assert np.isfinite(out.to_numpy()).all()
    assert (out.iloc[:, N_INGS] == 0).all()                # all-zero gene stays 0 (log1p(0))


# 10 -----------------------------------------------------------------------------------
def test_duplicate_row_labels_input_not_mutated_and_labels_restored(data):
    X = data[0]
    rng = np.random.default_rng(4)
    boot = X.iloc[rng.choice(N, size=N)]                    # duplicated labels, as in a bootstrap
    assert boot.index.has_duplicates
    snapshot = boot.copy()
    out = attenuate_dominant_signal(boot, INGS, k=2)
    pd.testing.assert_frame_equal(boot, snapshot)           # not mutated
    assert out.index.equals(boot.index) and out.columns.equals(boot.columns)
    # same numbers as with unique labels
    ref = attenuate_dominant_signal(boot.reset_index(drop=True), INGS, k=2)
    np.testing.assert_allclose(out.to_numpy(), ref.to_numpy(), atol=1e-12)


# 11 -----------------------------------------------------------------------------------
def test_input_is_log_skips_the_log(data):
    X = data[0]
    L = np.log1p(X)
    a = attenuate_dominant_signal(L, INGS, k=2, input_is_log=True)
    b = attenuate_dominant_signal(X, INGS, k=2)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-10)
    # no second log: regressing X as if it were already log scale gives something different
    c = attenuate_dominant_signal(X, INGS, k=2, input_is_log=True)
    assert not np.allclose(c.to_numpy(), b.to_numpy())


def test_negative_values_raise_unless_input_is_log(data):
    X = data[0].copy()
    X.iloc[0, 0] = -1.0
    with pytest.raises(ValueError):
        attenuate_dominant_signal(X, INGS)
    with pytest.raises(ValueError):
        select_ings(X)
    assert np.isfinite(attenuate_dominant_signal(X, INGS, input_is_log=True).to_numpy()).all()


# 12 -----------------------------------------------------------------------------------
def test_select_ings_finds_planted_genes_sorted(data):
    X = data[0]
    ings = select_ings(X, corr_thr=0.9)
    assert ings == sorted(ings)
    assert set(INGS) <= set(ings)
    assert set(ings) <= set(X.columns)


def test_select_ings_honors_core(data):
    X = data[0]
    core = ["g2", "g3", "g4", "g5", "g20", "g25", "g30"]
    ings = select_ings(X, core=core, corr_thr=0.5)
    assert len(ings) >= 2 and set(ings) <= set(core)


def test_select_ings_returns_empty_when_fewer_than_two_pass(data):
    X = data[0]
    assert select_ings(X, corr_thr=0.99999) == []
    assert select_ings(X, core=["g0"], corr_thr=0.5) == []   # single-gene core
    noise = pd.DataFrame(np.random.default_rng(5).uniform(1, 2, size=(60, 8)))
    noise.columns = [f"n{i}" for i in range(8)]
    assert select_ings(noise, corr_thr=0.95) == []


def test_select_ings_is_monotone_in_corr_thr(data):
    X = data[0]
    sets = [set(select_ings(X, corr_thr=t)) for t in (0.3, 0.5, 0.7, 0.9, 0.95)]
    for lower, higher in zip(sets, sets[1:]):
        assert higher <= lower
    assert len(sets[0]) > len(sets[-1])


def test_select_ings_input_is_log_matches_log_of_input(data):
    X = data[0]
    assert select_ings(X, corr_thr=0.8) == select_ings(np.log1p(X), corr_thr=0.8, input_is_log=True)


# 13 -----------------------------------------------------------------------------------
def test_negative_k_raises(data):
    with pytest.raises(ValueError):
        attenuate_dominant_signal(data[0], INGS, k=-0.1)


@pytest.mark.parametrize("ings", [[], ["g0"], ["g0", "g0"], ["g0", "not_a_gene"], ["nope1", "nope2"]])
def test_bad_ings_raise(data, ings):
    with pytest.raises(ValueError):
        attenuate_dominant_signal(data[0], ings)


def test_fractional_k_is_allowed(data):
    out = attenuate_dominant_signal(data[0], INGS, k=0.5)
    assert np.isfinite(out.to_numpy()).all()

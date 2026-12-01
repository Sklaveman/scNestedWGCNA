"""Noise-gene tests: CGM top-k co-expression pre-filter and FGM-stage kME test."""
import numpy as np
import pandas as pd
from typing import Optional
from scipy.linalg import eigh
from scipy.stats import false_discovery_control, norm, rankdata


def _rank_zscore(values: np.ndarray) -> np.ndarray:
    """Rank-transform each column (average ties), centre it and divide by its
    ddof=0 std, so Pearson on the result equals Spearman (consistent with
    `get_adjacency(method="spearman")`). Zero-variance columns become all zeros."""
    ranks = rankdata(values, axis=0)
    ranks = ranks - ranks.mean(axis=0)
    sd = ranks.std(axis=0)
    sd[sd == 0] = 1.0
    return ranks / sd


def topk_coexpression_filter(
    expr_df: pd.DataFrame,
    k: int = 5,
    n_perm: int = 20,
    n_sparsity_bins: int = 10,
    fdr: float = 0.1,
    chunk_size: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Flag genes with no detectable co-expression partner (CGM-level pre-filter).

    Statistic: mean of a gene's `k` largest Spearman correlations (signed, self
    excluded) with all other genes, computed in chunks of `chunk_size` genes so
    the G x G matrix is never held in memory (float32).

    Null: for each of `n_perm` permutations ONE full matrix is drawn with every
    gene's metacell values permuted independently (so results do not depend on
    `chunk_size`); each permuted gene is correlated with the UNPERMUTED other
    genes and gets the same top-k mean. Only an `n_perm x G` array of null
    statistics is kept. Null statistics are pooled within quantile bins of the
    gene's zero fraction; p = (1 + #pooled_null >= observed) / (1 + n_pooled);
    BH across genes; `is_noise = qval > fdr`. Zero-variance genes (constant but
    non-zero genes are not removed by `load_and_filter_data`) get p = 1 and are
    always noise.

    Caveats:
      - Pooling assumes genes of similar sparsity share a null distribution.
      - Metacells are not independent, so the p-values are somewhat
        anticonservative.
      - `k` must stay below the smallest module size you want to keep: a gene
        in a module of fewer than ~k+1 genes cannot have k real partners.
      - With few genes (G < ~300) the pooled null is small and BH can only
        reject if several genes are strongly co-expressed.
      - Genes with weak true partners (r ~ 0.3) can be dropped when G is large,
        since the null top-k mean grows with G; the removal is irreversible
        (done before UMAP / CGM clustering).

    Returns a DataFrame indexed by gene with `topk_mean, zero_frac,
    sparsity_bin, pval, qval, is_noise`.
    """
    n, G = expr_df.shape
    if G <= k:
        raise ValueError(f"need more than k={k} genes, got {G}")
    Z = _rank_zscore(expr_df.values).astype(np.float32)
    zero_var = ~Z.any(axis=0)
    rng = np.random.default_rng(random_state)

    def topk_means(query: np.ndarray) -> np.ndarray:
        out = np.empty(G, dtype=np.float32)
        for s in range(0, G, chunk_size):
            e = min(s + chunk_size, G)
            corr = query[:, s:e].T @ Z / n
            corr[np.arange(e - s), np.arange(s, e)] = -np.inf  # exclude self
            out[s:e] = np.partition(corr, G - k, axis=1)[:, G - k :].mean(axis=1)
        return out

    observed = topk_means(Z)
    null = np.empty((n_perm, G), dtype=np.float32)
    for b in range(n_perm):
        null[b] = topk_means(rng.permuted(Z, axis=0))

    zero_frac = (expr_df.values == 0).mean(axis=0)
    if np.ptp(zero_frac) == 0:
        bins = np.zeros(G, dtype=int)
    else:
        bins = pd.qcut(zero_frac, n_sparsity_bins, labels=False, duplicates="drop")
        bins = np.nan_to_num(np.asarray(bins, dtype=float), nan=0).astype(int)

    pval = np.empty(G)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        pooled = np.sort(null[:, idx].ravel())
        count_ge = len(pooled) - np.searchsorted(pooled, observed[idx], side="left")
        pval[idx] = (1 + count_ge) / (1 + len(pooled))
    pval[zero_var] = 1.0

    qval = false_discovery_control(pval)
    return pd.DataFrame(
        {
            "topk_mean": observed,
            "zero_frac": zero_frac,
            "sparsity_bin": bins,
            "pval": pval,
            "qval": qval,
            "is_noise": (qval > fdr) | zero_var,
        },
        index=expr_df.columns,
    )


def kme_noise(
    expr_df: pd.DataFrame,
    labels: np.ndarray,
    tested: Optional[np.ndarray] = None,
    fdr: float = 0.05,
    min_kme: float = 0.3,
) -> pd.DataFrame:
    """
    Flag genes that are not related to their own module (FGM-level noise test).
    It is an alternative to the HDBSCAN's native noise (outlier) detection method.

    `expr_df` (metacells x genes) must be RAW, unattenuated expression: kME
    computed on attenuated expression cannot detect noise (measured on
    ImmFocus-normalized data: decoys keep a median kME of ~0.5 there, while on
    raw expression decoys sit at ~0.07 vs ~0.87 for real genes; not re-measured
    for dominant-signal attenuation, see evaluation/decoy_noise_eval.py).
    `labels` (int per gene, `expr_df.columns` order) defines each gene's
    eigengene; `get_fgms_from_cgm` passes the FINE FGM labels, so that a gene of
    a small FGM is tested against its own FGM rather than against the PC1 of a
    merged module that a larger constituent may dominate. Label -1 means "no
    module".

    Per module (label != -1), ALL genes carrying that label build the
    eigengene: PC1 of the rank-z-scored genes, sign-aligned with their mean.
    kME is the Spearman correlation of a gene with its leave-one-out eigengene
    (recomputed without the gene, for every module size). The p-value is the
    upper tail of the exact permutation null (standardised gene vs. fixed
    standardised eigengene has mean 0 and variance 1/(n-1)):
    `norm.sf(arctanh(kme) * sqrt(n_metacells - 3))`, no permutations needed.
    BH runs over the tested genes of THIS call only, so it is per CGM when
    called once per CGM. `is_noise = (qval > fdr) | (kme < min_kme)`.

    This asks "is this gene related to its module at all"; it is not an FDR on
    module membership (genes were selected into the module because they
    correlate). `min_kme=0.3` was chosen on one benchmark (multisim 1140, where
    the floor removed 0.5% of real genes); re-check it with
    `evaluation/decoy_noise_eval.py` on other data.

    `tested` (bool per gene, default all) selects the genes that get a p-value,
    enter BH and can be flagged. Genes that are not tested, or have label -1,
    or sit in a module with fewer than 4 genes (not testable; label left as
    is) get NaN statistics and `is_noise=False`: the caller decides what to do
    with them. A tested zero-variance gene in a testable module is noise with
    NaN statistics.

    Returns a DataFrame indexed by gene with `module, kme, pval, qval, is_noise`.
    """
    n, G = expr_df.shape
    labels = np.asarray(labels)
    tested = np.ones(G, dtype=bool) if tested is None else np.asarray(tested, dtype=bool)
    Z = _rank_zscore(expr_df.values)
    zero_var = ~Z.any(axis=0)

    kme = np.full(G, np.nan)
    testable = np.zeros(G, dtype=bool)
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        if lab == -1 or len(idx) < 4:
            continue
        testable[idx] = True
        Zm = Z[:, idx]
        Zc = Zm - Zm.mean(axis=0)
        Zm_sum = Zm.sum(axis=1)
        gram = Zc @ Zc.T                     # n x n; leave-one-out PC1 = top eigenvector of gram - x x^T
        for pos, g in enumerate(idx):
            if not tested[g] or zero_var[g]:
                continue
            x = Zc[:, pos]
            _w, vec = eigh(gram - np.outer(x, x), subset_by_index=[n - 1, n - 1])
            e = vec[:, 0]
            rest_mean = (Zm_sum - Zm[:, pos]) / (len(idx) - 1)
            if np.dot(e, rest_mean - rest_mean.mean()) < 0:
                e = -e
            e = _rank_zscore(e[:, None])[:, 0]
            kme[g] = Zm[:, pos] @ e / n

    pval = np.full(G, np.nan)
    qval = np.full(G, np.nan)
    has_stat = ~np.isnan(kme)
    if has_stat.any():
        pval[has_stat] = norm.sf(
            np.arctanh(np.clip(kme[has_stat], -0.999999, 0.999999)) * np.sqrt(n - 3)
        )
        qval[has_stat] = false_discovery_control(pval[has_stat])

    is_noise = np.zeros(G, dtype=bool)
    is_noise[has_stat] = (qval[has_stat] > fdr) | (kme[has_stat] < min_kme)
    is_noise |= testable & tested & zero_var
    return pd.DataFrame(
        {"module": labels, "kme": kme, "pval": pval, "qval": qval, "is_noise": is_noise},
        index=expr_df.columns,
    )

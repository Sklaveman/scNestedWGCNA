"""Gene-gene adjacency and dense-core (graph degeneracy) erosion."""
import numpy as np
from scipy.stats import rankdata
from typing import Tuple


def get_adjacency(
    expressions: np.ndarray,
    alpha: float = 2,
    signed: bool = False,
    method: str = "pearson",
) -> np.ndarray:
    """Compute adjacency matrix from gene expression data."""
    if method.lower() == "pearson":
        # Pearson correlation
        correlations = np.corrcoef(expressions, rowvar=False)
    elif method.lower() == "spearman":
        # Spearman correlation - convert to ranks first
        # Rank each gene across samples
        ranked_expr = rankdata(expressions, axis=0)

        # Compute Pearson correlation on ranks
        correlations = np.corrcoef(ranked_expr, rowvar=False)
    else:
        raise ValueError(
            f"Method '{method}' not supported. Use 'pearson' or 'spearman'."
        )

    # Apply soft thresholding
    if signed:
        # Signed network: scale correlations from [-1, 1] to [0, 1]
        adj = ((1 + correlations) / 2) ** alpha
    else:
        # Unsigned network: use absolute correlations
        adj = np.abs(correlations) ** alpha

    return adj.astype(np.float64)


def symmetrize(square_sym_matrix: np.ndarray) -> np.ndarray:
    return (square_sym_matrix + square_sym_matrix.T) / 2


def core_decomposition(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    connectivity = data.sum(axis=0)
    indexes = np.zeros(len(connectivity), dtype=int)
    degeneracy = np.zeros(len(connectivity))
    for i in range(len(data)):
        idx = np.argmin(connectivity)
        connectivity -= data[idx]
        indexes[i] = idx
        degeneracy[i] = connectivity[idx]
        connectivity[idx] = np.inf
    return indexes, degeneracy


def errode_clusters(clusters: np.ndarray, dissim: np.ndarray) -> np.ndarray:
    new_clusters = clusters.copy()
    for i in (
        np.unique(clusters)
        if clusters.dtype.kind in ("S", "U", "O")
        else range(clusters.max() + 1)
    ):
        cluster = np.where(clusters == i)[0]
        if len(cluster) == 0:  # gap in integer labels (e.g. cluster emptied by noise calls)
            continue
        new_clusters[cluster] = "-1" if type(i) is str else -1
        if len(cluster) < 2:  # no core to extract from a singleton
            continue
        genes = dissim[cluster][:, cluster]
        indexes, degeneracy = core_decomposition(1 - genes)
        new_clusters[cluster[indexes[np.argmax(degeneracy) :]]] = i
    return new_clusters

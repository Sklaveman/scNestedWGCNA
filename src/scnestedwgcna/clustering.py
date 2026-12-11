"""DensMAP UMAP + HDBSCAN clustering: CGMs (`get_cgms`) and FGMs (`get_fgms_from_cgm`)."""
import copy
import numpy as np
import pandas as pd
import hdbscan
import umap
from typing import Dict, List, Optional, Sequence, Set, Tuple

from scnestedwgcna.utils import FGM_MIN_CLUST_SIZES_ABS, NOISE_MODULE, _prefix
from scnestedwgcna.graph import get_adjacency, symmetrize, errode_clusters
from scnestedwgcna.noise import kme_noise
from scnestedwgcna.dominant_signal_attenuation import attenuate_dominant_signal


def _dissimilarity(data: pd.DataFrame) -> np.ndarray:
    """sqrt(1 - signed Spearman adjacency) between the columns of `data`, float32."""
    sim = get_adjacency(data.values, alpha=2, signed=True, method="spearman")
    dissim = np.sqrt(np.round(symmetrize(1 - sim), 12)).astype(np.float32)
    del sim  # free ~N² × 4 bytes
    return dissim


def _embed(dissim: np.ndarray, n_neighbors: int, min_dist: float, n_components: int, random_state: int) -> np.ndarray:
    """DensMAP UMAP of a precomputed dissimilarity matrix."""
    return umap.UMAP(
        densmap=True,
        dens_lambda=1.0,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=n_components,
        random_state=random_state,
        low_memory=False,
        metric="precomputed",
    ).fit_transform(dissim)


def _embed_dissim(data: pd.DataFrame, n_neighbors: int, min_dist: float, n_components: int, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
    """Spearman dissimilarity (sqrt(1 - signed adjacency)) -> DensMAP UMAP.
    Returns `(dissim, embedding)`; shared by `get_clust`, `get_clust_hierarchy`
    and the parameter sweeps (which call it once and reuse the embedding)."""
    if n_components is None:
        n_components = np.around(np.log2(data.shape[0]), 0) + 1

    dissim = _dissimilarity(data)
    return dissim, _embed(dissim, n_neighbors, min_dist, n_components, random_state)


def get_clust(
    data: pd.DataFrame,
    min_clust_size: int = 30,
    n_neighbors: Optional[int] = None,
    min_dist: float = 0.0,
    n_components: Optional[int] = None,
    min_samples: Optional[int] = None,
    random_state: int = 42,
    hdbscan_n_jobs: int = -1,
) -> Tuple[np.ndarray, np.ndarray, "hdbscan.HDBSCAN"]:
    """
    Single-resolution embed-and-cluster call, used for the final fit at the
    chosen parameters (soft assignment + errode_clusters downstream), both for
    CGM extraction and for the FGM base clustering inside a CGM.

    For searching over min_cluster_size / min_samples, see
    `get_clust_hierarchy()` + `recondense_labels()` below, which build one
    HDBSCAN tree per min_samples and re-condense it per min_cluster_size.

    Returns `(dissim, embedding, clusterer)` — not the raw `clusterer.labels_`
    from this fit, since every caller immediately discards it in favor of a
    soft-reassignment pass (`hdbscan.all_points_membership_vectors`) computed
    from `clusterer` right after this call; it's already accessible via
    `clusterer.labels_` for anyone who does want the raw fit.
    """

    dissim, embedding = _embed_dissim(
        data,
        n_neighbors if n_neighbors else 2 * min_clust_size,
        min_dist,
        n_components,
        random_state,
    )

    clusterer = hdbscan.HDBSCAN(
        metric="euclidean",
        min_cluster_size=min_clust_size,
        min_samples=min_clust_size // 2 if min_samples is None else min_samples,
        prediction_data=True,
        approx_min_span_tree=False,
        gen_min_span_tree=True,
        core_dist_n_jobs=hdbscan_n_jobs,
    )
    clusterer.fit(embedding)

    return dissim, embedding, clusterer


def get_clust_hierarchy(
    data: pd.DataFrame,
    min_samples: int,
    n_neighbors: Optional[int] = None,
    min_dist: float = 0.0,
    n_components: Optional[int] = None,
    random_state: int = 42,
    hdbscan_n_jobs: int = -1,
    base_min_cluster_size: int = 5,
    embedding: Optional[np.ndarray] = None,
) -> "hdbscan.HDBSCAN":
    """
    Fit ONE HDBSCAN mutual-reachability hierarchy for a fixed `min_samples` on
    the UMAP embedding of `data`, or on `embedding` if given (then no UMAP is
    fit and the UMAP arguments are ignored; the sweeps pass the same embedding
    for every `min_samples`). `base_min_cluster_size` only seeds the initial fit's
    condensed tree (HDBSCAN's constructor requires *some* min_cluster_size) —
    it does not restrict which min_cluster_size can later be extracted via
    `recondense_labels()`, since re-condensing operates on the single-linkage
    tree, which is min_cluster_size-independent (only `min_samples` affects
    the underlying mutual-reachability graph / MST, via core distances).

    This is the primitive of the CGM/FGM parameter search: every call fits one
    HDBSCAN tree (the sweeps call it once per min_samples on a shared,
    precomputed embedding), and min_cluster_size is then swept by
    re-condensing that tree many times.

    Returns just the fitted `clusterer` — its callers (the CGM/FGM parameter
    sweeps) only ever need `clusterer.single_linkage_tree_` via
    `recondense_labels()`; the dissimilarity matrix and embedding used to get
    there aren't consumed downstream, unlike in `get_clust()`.
    """
    if embedding is None:
        _dissim, embedding = _embed_dissim(
            data,
            n_neighbors if n_neighbors else 2 * base_min_cluster_size,
            min_dist,
            n_components,
            random_state,
        )

    clusterer = hdbscan.HDBSCAN(
        metric="euclidean",
        min_cluster_size=base_min_cluster_size,
        min_samples=min_samples,
        prediction_data=False,
        approx_min_span_tree=False,
        gen_min_span_tree=True,
        core_dist_n_jobs=hdbscan_n_jobs,
    )
    clusterer.fit(embedding)

    return clusterer


def recondense_labels(
    clusterer: "hdbscan.HDBSCAN",
    min_cluster_size: int,
    cluster_selection_method: str = "eom",
    allow_single_cluster: bool = False,
    cluster_selection_epsilon: float = 0.0,
) -> np.ndarray:
    """
    Re-extract a flat, stability-optimal (excess-of-mass) HDBSCAN clustering
    at a *different* min_cluster_size from an already-fitted clusterer,
    reusing its `single_linkage_tree_` instead of recomputing the
    mutual-reachability graph / minimum spanning tree.

    This is the mechanism behind both (a) cheap min_cluster_size grid search
    (`get_clust_hierarchy()` fits the tree, this re-condenses it many times), and
    (b) the density-native FGM merge step (in `get_fgms_from_cgm()`): 
    re-condensing the same per-CGM tree at a coarser min_cluster_size
    merges fragments that are really one density-connected structure viewed
    at a lower resolution, rather than relying on eigengene correlation
    between two already-independently-extracted sub-clusters.

    Verified against the installed `hdbscan` package (see
    `hdbscan.flat._tree_to_labels`, `hdbscan.hdbscan_.HDBSCAN.dbscan_clustering`,
    and `SingleLinkageTree.get_clusters` in `hdbscan/plots.py`), which
    together confirm `single_linkage_tree_` is always populated after `.fit()`
    (independent of `min_cluster_size`) and that `condense_tree` /
    `compute_stability` / `get_clusters` from `hdbscan._hdbscan_tree` are the
    exact primitives HDBSCAN itself uses internally to go from a
    single-linkage tree to flat labels. Confirm the import path still holds
    for whatever `hdbscan` version is installed on the remote server before
    relying on this in production — it is not a fully public/versioned API.

    Returns only the labels — every caller in this codebase scores/merges by
    label alone; the per-point membership probabilities `get_clusters()` also
    produces aren't consumed anywhere here.
    """
    from hdbscan._hdbscan_tree import condense_tree, compute_stability, get_clusters

    single_linkage_tree = clusterer.single_linkage_tree_.to_numpy()
    condensed_tree = condense_tree(single_linkage_tree, min_cluster_size)
    stability_dict = compute_stability(condensed_tree)
    labels, _probabilities, _stabilities = get_clusters(
        condensed_tree,
        stability_dict,
        cluster_selection_method,
        allow_single_cluster,
        False,  # match_reference_implementation
        cluster_selection_epsilon,
        0,  # max_cluster_size (0 = unlimited)
    )
    return labels


def _soft_labels(clusterer: hdbscan.HDBSCAN) -> np.ndarray:
    """Soft-assignment label of every point: argmax of its HDBSCAN membership vector.
    If the fit selected no cluster, all points are `-1` (as in `recondense_soft_labels`)."""
    if (clusterer.labels_ == -1).all():
        return np.full(len(clusterer.labels_), -1)
    soft = hdbscan.all_points_membership_vectors(clusterer)
    return np.array([int(np.argmax(x)) for x in soft])


def recondense_soft_labels(clusterer: hdbscan.HDBSCAN, min_cluster_size: int) -> np.ndarray:
    """
    Soft-assignment version of `recondense_labels`: every point gets the argmax
    of its HDBSCAN membership vector at the re-condensed `min_cluster_size`, so
    there is no native `-1`. Works on a shallow copy of `clusterer` whose
    condensed tree, `labels_` and prediction data are replaced (the original is
    not modified), so it also works on a `prediction_data=False` fit. `labels_`
    must be replaced too: hdbscan 0.8.44 derives the selected clusters from it.
    Cluster numbering matches `recondense_labels` (sorted selected clusters).
    If no cluster is selected at this cut, all points are `-1`.
    """
    from hdbscan._hdbscan_tree import condense_tree

    labels = recondense_labels(clusterer, min_cluster_size=min_cluster_size)
    n = len(labels)
    if (labels == -1).all():  # no cluster at this cut
        return np.full(n, -1)
    c2 = copy.copy(clusterer)
    c2.condensed_tree_ = condense_tree(
        clusterer.single_linkage_tree_.to_numpy(), min_cluster_size
    )
    c2.labels_ = labels
    c2.generate_prediction_data()
    soft = hdbscan.all_points_membership_vectors(c2)
    if soft.ndim != 2:  # no cluster selected: hdbscan returns a 1-D zero array
        return np.full(n, -1)
    return soft.argmax(axis=1)


def _union_of_fine(fine_int: np.ndarray, coarse_int: np.ndarray) -> np.ndarray:
    """
    Merge by union: every fine cluster goes, as a whole, to the coarse cluster
    that most of its genes fall into (ties: smallest label). Coarse `-1` genes
    do not vote; a fine cluster whose genes are all coarse `-1` becomes `-1`,
    and genes with fine label `-1` stay `-1`. The result therefore never has
    more clusters than `fine_int` and each merged cluster is a union of fine
    clusters (the coarse cut alone can split a fine cluster or give more
    clusters, because HDBSCAN's cluster selection is not monotonic in
    `min_cluster_size`).
    """
    fine_int, coarse_int = np.asarray(fine_int), np.asarray(coarse_int)
    merged = np.full(len(fine_int), -1, dtype=coarse_int.dtype)
    for f in np.unique(fine_int):
        if f == -1:
            continue
        idx = fine_int == f
        votes = coarse_int[idx][coarse_int[idx] != -1]
        if len(votes):
            merged[idx] = np.bincount(votes).argmax()
    return merged


def get_cgms(
    expr_df: pd.DataFrame,
    min_clust_size: int,
    min_samples: int = 3,
    n_components: Optional[int] = None,
    n_neighbors: Optional[int] = None,
    min_dist: float = 0.05,
    random_state: int = 42,
    noise_method: str = "none",
) -> Tuple[
    np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, "hdbscan.HDBSCAN"
]:
    """
    CGM extraction. `noise_method="none"`: every gene goes to its soft-argmax
    cluster (`module_-1` only if HDBSCAN finds no cluster at all). `"hdbscan"`: genes with HDBSCAN-native noise
    labels (`clusterer.labels_ == -1`) become `module_-1` and all others keep
    their native HDBSCAN label. `core_module` is the eroded dense core in both.
    Returns `(dissim, embedding, modules_df, module_counts, clusterer)`.
    """
    if noise_method not in ("none", "hdbscan"):
        raise ValueError(f"noise_method must be 'none' or 'hdbscan', got {noise_method!r}")

    print(f"Clustering with {min_clust_size = } and {min_samples = }.")
    dissim, embedding, clusterer = get_clust(
        expr_df,
        min_clust_size=min_clust_size,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        min_samples=min_samples,
        n_components=n_components,
        random_state=random_state,
    )

    if noise_method == "hdbscan":
        clusters = np.asarray(clusterer.labels_).astype(int)
    else:
        clusters = _soft_labels(clusterer)
    core_clusters = errode_clusters(clusters, dissim)

    print("Clustering done.")
    modules_df = pd.DataFrame(
        {"module": clusters, "core_module": core_clusters}, index=expr_df.columns
    )
    modules_df.module = _prefix("module", modules_df.module)
    modules_df.core_module = _prefix("module", modules_df.core_module)

    module_counts = (
        modules_df.module.value_counts()
        .to_frame()
        .reset_index()
        .sort_values("count", ascending=False)
    )
    module_counts.module = module_counts.module.astype("category")

    return dissim, embedding, modules_df, module_counts, clusterer


def _kme_test(raw_expr_df: pd.DataFrame, fine_int: np.ndarray, merged_int: np.ndarray, kme_fdr: float, kme_min: float) -> pd.DataFrame:
    """FGM-stage kME test, shared by the output and the FGM parameter sweep: raw
    expression, fine-FGM eigengenes, only genes that have a merged module are tested."""
    return kme_noise(raw_expr_df, fine_int, tested=(merged_int != -1), fdr=kme_fdr, min_kme=kme_min)


def _assemble_merged_labels(
    merged_int: np.ndarray,
    fine_int: np.ndarray,
    module_expr_df: pd.DataFrame,
    dissim: np.ndarray,
    parent_module_name: str,
    noise_method: str = "kme",
    kme_fdr: float = 0.05,
    kme_min: float = 0.3,
) -> pd.DataFrame:
    """
    Merged-FGM label assembly: integer merged labels -> kME noise calls with
    `noise_method="kme"` (`fine_int` only defines each gene's eigengene and is
    not modified here; the caller applies the calls to the fine labels) -> core erosion on INTEGER labels ->
    prefixing. With `noise_method="hdbscan"` the merged labels are used as they
    are (their native `-1` is the noise). Returns `merged_module`,
    `merged_module_core`, `kme`, `kme_qval` indexed by `module_expr_df.columns`
    (kme columns are NaN with `noise_method="hdbscan"`).
    Noise (kME calls, and non-core genes in the core column) is `NOISE_MODULE`,
    not a per-CGM label.
    """
    if noise_method not in ("hdbscan", "kme"):
        raise ValueError(f"noise_method must be 'hdbscan' or 'kme', got {noise_method!r}")

    merged = np.asarray(merged_int).copy()
    kme = np.full(len(merged), np.nan)
    kme_qval = np.full(len(merged), np.nan)
    if noise_method == "kme":
        result = _kme_test(module_expr_df, fine_int, merged, kme_fdr, kme_min)
        merged[result.is_noise.to_numpy()] = -1
        kme = result.kme.to_numpy()
        kme_qval = result.qval.to_numpy()

    core = errode_clusters(merged, dissim)
    return pd.DataFrame(
        {
            "merged_module": _prefix(parent_module_name, merged),
            "merged_module_core": _prefix(parent_module_name, core),
            "kme": kme,
            "kme_qval": kme_qval,
        },
        index=module_expr_df.columns,
    )


def _select_attenuation(
    module_expr_df: pd.DataFrame,
    best_umap_params: Dict,
    optimize_clust_params: bool,
    min_clust_frac_lst: Optional[List[float]],
    min_samples_lst: Optional[List[int]],
    merge_size_multiplier_lst: Optional[List[float]],
    gene_network: Optional[pd.DataFrame],
    gene_pathway_dict: Optional[Dict[str, Set[str]]],
    min_clust_size: int,
    min_samples: int,
    merge_size_multiplier: float,
    method: str,
    core: Optional[List[str]],
    hdbscan_n_jobs: int,
    attenuation_k: float,
    tune_attenuation_k: bool,
    attenuation_k_lst: List[float],
    attenuation_corr_thr_lst: Optional[List[float]],
    input_is_log: bool,
    random_state: int = 42,
    run_signal_attenuation: bool = False,
    noise_method: str = "kme",
    kme_fdr: float = 0.05,
    kme_min: float = 0.3,
    min_clust_sizes_abs: Sequence[int] = FGM_MIN_CLUST_SIZES_ABS,
) -> Tuple[pd.DataFrame, Dict, Dict]:
    """
    Tier 1 / Tier 2 dominant-signal attenuation choice of `get_fgms_from_cgm()` (same arguments).
    Returns `(attenuated_module, attenuation_settings, final_cluster_params)`;
    `final_cluster_params` has `min_clust_size`, `min_samples`,
    `merge_size_multiplier`, `n_neighbors`, `n_components`, `min_dist` for the
    final fit (UMAP values from `best_umap_params` unless Tier 2 ran).
    """
    # lazy: parameter_optimization imports this module; resolved at call time
    from scnestedwgcna.parameter_optimization import (
        _fgm_size_candidates,
        optimize_fgm_clustering_params,
        select_attenuation_params,
    )

    n_genes_in_cgm = module_expr_df.shape[1]
    final_cluster_params = None  # set by Tier 2 only

    shortlist = []
    if run_signal_attenuation:
        print("Attenuation parameter selection (Tier 1: INGS bootstrap stability).")
        tier1_kwargs = {} if attenuation_corr_thr_lst is None else {"corr_thr_lst": attenuation_corr_thr_lst}
        shortlist = select_attenuation_params(
            module_expr_df,
            core=core,
            method=method,
            input_is_log=input_is_log,
            random_state=random_state,
            **tier1_kwargs,
        )
        if not shortlist:
            print("WARNING: no valid INGS candidates. Using the unattenuated module expression.")

    # `ings=None` marks the unattenuated candidate
    unattenuated = {"corr_thr": np.nan, "ings": None, "n_ings": 0}

    def _attenuate(ings: Optional[List[str]], k: float) -> pd.DataFrame:
        if ings is None:
            return module_expr_df.copy()
        return attenuate_dominant_signal(module_expr_df, ings, k=k, input_is_log=input_is_log)

    attenuation_settings = {
        "corr_thr": np.nan,
        "k": np.nan,
        "n_ings": np.nan,
        "knowledge_score": np.nan,
    }

    if not optimize_clust_params and not shortlist:
        attenuated_module = module_expr_df.copy()
    elif not optimize_clust_params:
        # No downstream clustering optimization requested: Tier 2 (which needs
        # a full clustering-parameter sweep per candidate) doesn't run. Take
        # Tier 1's best candidate by stability as-is.
        chosen = shortlist[0]
        attenuated_module = _attenuate(chosen["ings"], attenuation_k)
        attenuation_settings.update(corr_thr=chosen["corr_thr"], k=attenuation_k, n_ings=chosen["n_ings"])
        print(
            f"Attenuation (no clustering optimization): corr_thr={chosen['corr_thr']}, "
            f"k={attenuation_k}, n_INGS={chosen['n_ings']}"
        )
    else:
        if min_clust_frac_lst is None:
            min_clust_frac_lst = [0.03, 0.05, 0.07, 0.10, 0.15, 0.20]
        if min_samples_lst is None:
            min_samples_lst = list(range(1, 4))
        if merge_size_multiplier_lst is None:
            merge_size_multiplier_lst = [1.5, 2.0, 2.5, 3.0]

        min_clust_size_lst = _fgm_size_candidates(min_clust_frac_lst, n_genes_in_cgm, min_clust_sizes_abs)

        # attenuation_k first, so ties (strict >) fall back to the default k
        k_lst = [attenuation_k] + [k for k in attenuation_k_lst if k != attenuation_k] if tune_attenuation_k else [attenuation_k]

        print(
            f"Submodules identification (Tier 2: scoring the unattenuated matrix and "
            f"{len(shortlist)} corr_thr x {len(k_lst)} k candidates by downstream knowledge_score)."
        )
        best_overall = None
        table = []
        # unattenuated first: ties (strict >) keep it; k has no meaning there
        for candidate in [unattenuated] + shortlist:
            for k in k_lst if candidate["ings"] is not None else [np.nan]:
                # matrices are built per candidate and dropped, never all held at once
                params, score = optimize_fgm_clustering_params(
                    _attenuate(candidate["ings"], k),
                    best_umap_params=best_umap_params,
                    min_clust_size_lst=min_clust_size_lst,
                    min_samples_lst=min_samples_lst,
                    merge_size_multiplier_lst=merge_size_multiplier_lst,
                    gene_network=gene_network,
                    gene_pathway_dict=gene_pathway_dict,
                    hdbscan_n_jobs=hdbscan_n_jobs,
                    random_state=random_state,
                    noise_method=noise_method,
                    kme_fdr=kme_fdr,
                    kme_min=kme_min,
                    raw_expr_df=module_expr_df,
                )
                table.append((candidate["corr_thr"], k, score))
                print(
                    f"Candidate corr_thr={candidate['corr_thr']}, k={k}: "
                    f"best knowledge_score={score:.4f}"
                )
                if best_overall is None or score > best_overall["score"]:
                    best_overall = {
                        "candidate": candidate,
                        "k": k,
                        "clust_params": params,
                        "score": score,
                    }

        if tune_attenuation_k:
            print(
                pd.DataFrame(table, columns=["corr_thr", "k", "knowledge_score"])
                .round(4)
                .to_string(index=False)
            )
        chosen = best_overall["candidate"]
        print(
            f"Selected attenuation: corr_thr={chosen['corr_thr']}, k={best_overall['k']}, "
            f"n_INGS={chosen['n_ings']} "
            f"(overall best knowledge_score={best_overall['score']:.4f})"
        )
        attenuation_settings.update(
            corr_thr=chosen["corr_thr"],
            k=best_overall["k"],
            n_ings=chosen["n_ings"],
            knowledge_score=best_overall["score"],
        )

        attenuated_module = _attenuate(chosen["ings"], best_overall["k"])
        final_cluster_params = {
            key: best_overall["clust_params"][key]
            for key in (
                "min_clust_size", "min_samples", "merge_size_multiplier",
                "n_neighbors", "n_components", "min_dist",
            )
        }

    if final_cluster_params is None:
        final_cluster_params = {
            "min_clust_size": min_clust_size,
            "min_samples": min_samples,
            "merge_size_multiplier": merge_size_multiplier,
            "n_neighbors": best_umap_params["n_neighbors"] // 2 + 1,
            "n_components": best_umap_params["n_components"],
            "min_dist": best_umap_params["min_dist"],
        }
    return attenuated_module, attenuation_settings, final_cluster_params


def get_fgms_from_cgm(
    module_expr_df: pd.DataFrame,
    best_umap_params: Dict,
    parent_module_name: str,
    optimize_clust_params: bool,
    min_clust_frac_lst: List[float] = None,
    min_samples_lst: List[int] = None,
    merge_size_multiplier_lst: List[float] = None,
    gene_network: Optional[pd.DataFrame] = None,
    gene_pathway_dict: Optional[Dict[str, Set[str]]] = None,
    min_clust_size: int = 5,
    min_samples: int = 3,
    merge_size_multiplier: float = 2.5,
    method: str = "spearman",
    core: Optional[List[str]] = None,
    hdbscan_n_jobs: int = -1,
    noise_method: str = "kme",
    kme_fdr: float = 0.05,
    kme_min: float = 0.3,
    return_raw_embedding: bool = True,
    attenuation_k: float = 2.0,
    tune_attenuation_k: bool = False,
    attenuation_k_lst: List[float] = [0, 1, 2, 3, 4],
    attenuation_corr_thr_lst: Optional[List[float]] = None,
    input_is_log: bool = False,
    random_state: int = 42,
    run_signal_attenuation: bool = False,
    min_clust_sizes_abs: Sequence[int] = FGM_MIN_CLUST_SIZES_ABS,
) -> Tuple[pd.DataFrame, Optional[np.ndarray], np.ndarray]:
    """
    Variant B FGM extraction for one CGM. Returns `(submodules_df, embedding_raw,
    embedding_attenuated)`.

    `submodules_df` (indexed by gene): fine `module` / `module_core`,
    `merged_module` / `merged_module_core` (see Merge) and the diagnostics
    `kme` / `kme_qval` (NaN with `noise_method="hdbscan"`). `noise_method`
    (same name as in `get_cgms`) picks the noise behaviour of the whole stage:
      * `"hdbscan"`: hard HDBSCAN labels for the fine and the merged cut, their
        native `-1` is `module_-1`; no kME.
      * `"kme"` (default): soft assignments (argmax membership vector) for the
        fine and the merged cut, so neither has native noise; the kME test
        (`kme_fdr`, `kme_min`) then sets `module_-1` in both the fine and the
        merged labels.
    Labels are `{parent_module_name}_{label}`; noise is `NOISE_MODULE`. The chosen attenuation settings are in
    `submodules_df.attrs["attenuation"]` (`corr_thr`, `k`, `n_ings`,
    `knowledge_score`; NaN where not applicable, all NaN on the raw fallback).
    `embedding_attenuated` is the UMAP fit on the attenuated expression
    that was clustered; `embedding_raw` the same fit on the unattenuated
    `module_expr_df` (None with `return_raw_embedding=False`), for `plot_3d()`.

    Dominant-signal attenuation (only with `run_signal_attenuation=True`; default False, the
    module is clustered unattenuated): log-space per-gene regression on the module's dominant
    signal (`attenuate_dominant_signal()`, removal weight `|r|^attenuation_k`).
    `select_attenuation_params()` (Tier 1) shortlists `corr_thr` values by
    bootstrap stability of the INGS set; no shortlist falls back to the raw
    expression. `input_is_log=True` skips the `log1p` step.
    `random_state` seeds every UMAP fit and the Tier 1 bootstrap.

    Two regimes:
      * `optimize_clust_params=False`: the best Tier 1 candidate with
        `k = attenuation_k` (the raw expression without `run_signal_attenuation`), clustering with `min_clust_size` / `min_samples` /
        `merge_size_multiplier`, UMAP from `best_umap_params` (`n_neighbors`
        halved + 1).
      * `optimize_clust_params=True` (Tier 2): the unattenuated matrix and, with
        `run_signal_attenuation`, every shortlisted candidate (x
        `attenuation_k_lst` with `tune_attenuation_k=True`; `attenuation_k` first, ties keep the
        earlier candidate, strict `>`) is scored by the `knowledge_score` of
        `optimize_fgm_clustering_params()`, which searches `min_clust_size` as
        fractions of the CGM's gene count (`min_clust_frac_lst`) plus the absolute
        sizes in `min_clust_sizes_abs` (only those up to the largest fractional
        size; an empty sequence gives the fractions alone),
        `min_samples_lst` and `merge_size_multiplier_lst`; the winner's
        parameters (UMAP included) are used. The unattenuated matrix comes first
        (ties keep it); if it wins, `corr_thr` / `k` are NaN and `n_ings` 0.
        `tune_attenuation_k` without `optimize_clust_params` and
        `run_signal_attenuation` raises ValueError.

    Merge: `merged_module` re-condenses the SAME HDBSCAN tree as the fine
    labels at `max(min_clust_size + 1, round(min_clust_size *
    merge_size_multiplier))` (`recondense_labels` for `"hdbscan"`,
    `recondense_soft_labels` for `"kme"`). That coarse cut is only a vote:
    `_union_of_fine` sends each fine FGM as a whole to the coarse cluster most
    of its genes fall into, so every merged FGM is a union of fine FGMs and
    there are never more merged than fine FGMs.
    The kME noise calls (see `kme_noise()`) are computed against the fine
    eigengenes before any gene is removed, and apply to the fine and the merged
    labels alike; both cores are eroded afterwards. Noise genes are labelled
    `NOISE_MODULE` (`module_-1`), the same for every CGM. The same label marks the non-core genes of `module_core` /
    `merged_module_core`.
    """

    if noise_method not in ("hdbscan", "kme"):
        raise ValueError(f"noise_method must be 'hdbscan' or 'kme', got {noise_method!r}")
    if tune_attenuation_k and not optimize_clust_params:
        raise ValueError(
            "tune_attenuation_k=True needs optimize_clust_params=True "
            "(k is scored by the clustering search)"
        )
    if tune_attenuation_k and not run_signal_attenuation:
        raise ValueError("tune_attenuation_k=True needs run_signal_attenuation=True")

    attenuated_module, attenuation_settings, final = _select_attenuation(
        module_expr_df, best_umap_params, optimize_clust_params,
        min_clust_frac_lst, min_samples_lst, merge_size_multiplier_lst,
        gene_network, gene_pathway_dict, min_clust_size, min_samples,
        merge_size_multiplier, method, core, hdbscan_n_jobs, attenuation_k,
        tune_attenuation_k, attenuation_k_lst, attenuation_corr_thr_lst, input_is_log, random_state,
        run_signal_attenuation, noise_method=noise_method, kme_fdr=kme_fdr, kme_min=kme_min,
        min_clust_sizes_abs=min_clust_sizes_abs,
    )
    min_clust_size, min_samples = final["min_clust_size"], final["min_samples"]
    merge_size_multiplier = final["merge_size_multiplier"]
    n_neighbors_final = final["n_neighbors"]
    n_components_final = final["n_components"]
    min_dist_final = final["min_dist"]

    # Final, proper single fit at the chosen (or default) parameters — same
    # codepath as CGM extraction, so soft-assignment / errode_clusters parity
    # with the rest of the pipeline is preserved regardless of how the
    # parameters were chosen.
    dissim, embedding_attenuated, clusterer = get_clust(
        attenuated_module,
        min_clust_size=min_clust_size,
        min_samples=min_samples,
        n_neighbors=n_neighbors_final,
        min_dist=min_dist_final,
        n_components=n_components_final,
        random_state=random_state,
        hdbscan_n_jobs=hdbscan_n_jobs,
    )

    # Same fit, on the CGM's unattenuated expression instead of the
    # attenuated one, purely for visual before/after comparison
    # (see plot_3d() in the docstring above); only the UMAP part is needed.
    # Skipped (None) with return_raw_embedding=False, as the CLI does.
    embedding_raw = None
    if return_raw_embedding:
        _dissim_raw, embedding_raw = _embed_dissim(
            module_expr_df, n_neighbors_final, min_dist_final, n_components_final, random_state
        )

    subclusters = clusterer.labels_ if noise_method == "hdbscan" else _soft_labels(clusterer)

    coarse_min_cluster_size = max(
        min_clust_size + 1, round(min_clust_size * merge_size_multiplier)
    )
    recondense = recondense_labels if noise_method == "hdbscan" else recondense_soft_labels
    merged_int = _union_of_fine(
        subclusters, recondense(clusterer, min_cluster_size=coarse_min_cluster_size)
    )
    merged_df = _assemble_merged_labels(
        merged_int,
        subclusters,
        module_expr_df,
        dissim,
        parent_module_name,
        noise_method=noise_method,
        kme_fdr=kme_fdr,
        kme_min=kme_min,
    )

    fine_labels = subclusters.copy()
    if noise_method == "kme":
        # kME calls: tested genes (they had a merged module) that are noise afterwards
        fine_labels[(merged_int != -1) & (merged_df.merged_module == NOISE_MODULE).to_numpy()] = -1
    core_subclusters = errode_clusters(fine_labels, dissim)  # after the noise calls

    print("Clustering done.\n")

    submodules_df = pd.DataFrame(
        {
            "module": _prefix(parent_module_name, fine_labels),
            "module_core": _prefix(parent_module_name, core_subclusters),
        },
        index=attenuated_module.columns,
    )
    submodules_df = pd.concat([submodules_df, merged_df], axis=1)
    submodules_df.attrs["attenuation"] = attenuation_settings  # after concat, which may drop attrs

    return submodules_df, embedding_raw, embedding_attenuated

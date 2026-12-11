"""Orchestration of the nested CGM -> FGM workflow (library code used by the
`scnestedwgcna` CLI; no argument parsing here)."""
import os
import numpy as np
import pandas as pd
from functools import partial
from joblib import Parallel, delayed, cpu_count
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scnestedwgcna.utils import (
    _banner,
    frac_range,
    FGM_MIN_CLUST_SIZES_ABS,
    NOISE_MODULE,
    save_modules_to_gmt,
)
from scnestedwgcna.clustering import get_cgms, get_fgms_from_cgm


def run_cgm_clustering(
    expr_df: pd.DataFrame, cgm_params: Dict, cgm_noise_filter: str = "none",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Returns just `modules_df`; the dissimilarity matrix, embedding, module
    counts and clusterer `get_cgms()` also produces are discarded.
    """
    _banner("CGM Clustering")

    _dissim, _embedding, modules_df, module_counts, _clusterer = get_cgms(
        expr_df,
        min_clust_size=cgm_params["min_clust_size"],
        min_samples=cgm_params["min_samples"],
        n_neighbors=cgm_params["n_neighbors"],
        n_components=cgm_params["n_components"],
        min_dist=cgm_params["min_dist"],
        noise_method="hdbscan" if cgm_noise_filter == "hdbscan" else "none",
        random_state=random_state,
    )

    n_noise = int((modules_df.module == NOISE_MODULE).sum())
    print(f"\nResults:")
    print(f"  Number of modules: {(module_counts.module != NOISE_MODULE).sum()}")
    if cgm_noise_filter == "hdbscan":
        print(f"  HDBSCAN-native noise genes: {n_noise} ({n_noise / len(modules_df):.1%})")
    print(f"  Module distribution:")
    print(module_counts)

    return modules_df


ATTENUATION_COLUMNS = ["CGM", "corr_thr", "k", "n_ings", "knowledge_score"]
_NAN_ATTENUATION = dict.fromkeys(["corr_thr", "k", "n_ings", "knowledge_score"], np.nan)


def _process_cgm(
    module: str,
    module_expr_df: pd.DataFrame,
    core_genes: List[str],
    best_umap_params: Dict,
    optimize_clust_params: bool,
    fgm_min_clust_frac_lst: List[float],
    merge_size_multiplier_lst: List[float],
    gene_network: Optional[pd.DataFrame],
    hdbscan_n_jobs: int,
    noise_method: str = "kme",
    fgm_noise_kwargs: Optional[Dict] = None,
    attenuation_kwargs: Optional[Dict] = None,
    return_embeddings: bool = False,
    random_state: int = 42,
    run_signal_attenuation: bool = False,
    fgm_min_clust_sizes_abs: Sequence[int] = FGM_MIN_CLUST_SIZES_ABS,
) -> Tuple[str, pd.DataFrame, Optional[str], Dict[str, Any]]:
    """
    Module-level (picklable) per-CGM worker, used both for sequential
    (n_jobs=1) and joblib-parallel (n_jobs>1) dispatch in `extract_all_fgms`.
    A failure on one CGM does not abort the run: that CGM's genes are kept as
    a single unrefined block.

    Returns `(module, submodules_df, error, attenuation_settings)` — `error` is `None`
    on success, or the exception message on failure, so `extract_all_fgms()`
    can report which CGMs (if any) fell back to the unrefined block. The
    unattenuated/attenuated embeddings `get_fgms_from_cgm()` also returns are
    dropped unless `return_embeddings=True`; then they are appended to
    `submodules_df` as columns `raw_umap1..d` / `attenuated_umap1..d` (each CGM is
    its own UMAP fit, so coordinates are not comparable across CGMs). Costs one
    extra UMAP fit per CGM.
    """
    print(f"Processing CGM: {module}")
    try:
        submodules_df, embedding_raw, embedding_attenuated = get_fgms_from_cgm(
            module_expr_df,
            best_umap_params=best_umap_params,
            parent_module_name=module,
            optimize_clust_params=optimize_clust_params,
            min_clust_frac_lst=fgm_min_clust_frac_lst,
            min_clust_sizes_abs=fgm_min_clust_sizes_abs,
            merge_size_multiplier_lst=merge_size_multiplier_lst,
            gene_network=gene_network,
            core=core_genes,
            hdbscan_n_jobs=hdbscan_n_jobs,
            return_raw_embedding=return_embeddings,
            noise_method=noise_method,
            random_state=random_state,
            run_signal_attenuation=run_signal_attenuation,
            **(fgm_noise_kwargs or {}),
            **(attenuation_kwargs or {}),
        )
        # carried explicitly: attrs do not survive pickling / concat / join
        attenuation_settings = submodules_df.attrs.get("attenuation", _NAN_ATTENUATION)
        if return_embeddings:
            submodules_df = submodules_df.join(
                [
                    pd.DataFrame(
                        emb,
                        index=submodules_df.index,
                        columns=[f"{prefix}_umap{i + 1}" for i in range(emb.shape[1])],
                    )
                    for prefix, emb in (("raw", embedding_raw), ("attenuated", embedding_attenuated))
                ]
            )
        print(f"Done: {module}\n")
        return module, submodules_df, None, attenuation_settings
    except Exception as e:
        print(f"Error during FGM extraction for {module}: {e}")
        fallback_df = pd.DataFrame(
            {
                "module": module,
                "module_core": module,
                "merged_module": module,
                "merged_module_core": module,
                "kme": np.nan,
                "kme_qval": np.nan,
            },
            index=module_expr_df.columns,
        )
        return module, fallback_df, f"{type(e).__name__}: {e}", _NAN_ATTENUATION


def extract_all_fgms(
    expr_df: pd.DataFrame,
    cgm_df: pd.DataFrame,
    best_umap_params: Dict[str, int],
    optimize_clust_params: bool = False,
    fgm_min_clust_frac_lst: List[float] = frac_range(start=0.03, stop=0.1, step=0.01),
    merge_size_multiplier_lst: List[float] = frac_range(start=1.5, stop=3.0, step=0.5),
    gene_network: Optional[pd.DataFrame] = None,
    n_jobs: int = 1,
    noise_method: str = "kme",
    fgm_noise_kwargs: Optional[Dict] = None,
    attenuation_kwargs: Optional[Dict] = None,
    return_embeddings: bool = False,
    extra_noise_genes: Optional[List[str]] = None,
    random_state: int = 42,
    run_signal_attenuation: bool = False,
    fgm_min_clust_sizes_abs: Sequence[int] = FGM_MIN_CLUST_SIZES_ABS,
) -> pd.DataFrame:
    """
    Extract all FGMs from given CGMs. Returns just `fgm_df` (the per-CGM
    attenuation settings are in `fgm_df.attrs["attenuation"]`, stored as
    `DataFrame.to_dict()`: a DataFrame in `.attrs` breaks pandas, so rebuild it
    with `pd.DataFrame(attrs["attenuation"], columns=ATTENUATION_COLUMNS)`).
    With `return_embeddings=True` it also has the per-CGM `raw_umap*` /
    `attenuated_umap*` columns (see `_process_cgm`; NaN for a CGM that fell back).

    `run_signal_attenuation` (default False) turns the per-CGM dominant-signal
    attenuation on. With `optimize_clust_params=True` the unattenuated matrix
    competes with the Tier 1 candidates by knowledge_score; without it the top
    Tier 1 candidate is used. False: CGMs are clustered unattenuated.

    `noise_method` (same name as in `get_cgms`) is the FGM-stage noise method,
    see `get_fgms_from_cgm`: `"hdbscan"` = hard HDBSCAN labels for the fine and
    the merged cut with their native `-1` as `module_-1`; `"kme"` = soft
    assignments plus the kME test on the merged cut. `fgm_noise_kwargs` carries
    only the kME settings `kme_fdr` / `kme_min` (used with `"kme"`).

    Noise genes get no FGMs but are kept: genes of the CGM noise set
    (`NOISE_MODULE`, `cgm_noise_filter="hdbscan"`) and `extra_noise_genes`
    (e.g. removed by the top-k pre-filter) are appended with `NOISE_MODULE` in
    all four label columns (kme / embeddings NaN).

    CGMs are processed via `_process_cgm()`, sorted by
    descending size first for better load balancing under joblib, and
    `hdbscan_n_jobs` (per-CGM internal HDBSCAN thread count) is throttled
    against `n_jobs` to avoid oversubscription: n_jobs=1 gets all cores for
    HDBSCAN internally, n_jobs>1 splits cores roughly evenly across workers.
    """
    if noise_method not in ("hdbscan", "kme"):
        raise ValueError(f"noise_method must be 'hdbscan' or 'kme', got {noise_method!r}")
    if fgm_noise_kwargs and "noise_method" in fgm_noise_kwargs:
        raise ValueError("pass noise_method as its own argument, not inside fgm_noise_kwargs")
    # checked here: _process_cgm would turn these into one unrefined block per CGM
    if optimize_clust_params and gene_network is None:
        raise ValueError("optimize_clust_params=True needs a gene_network")
    if (attenuation_kwargs or {}).get("tune_attenuation_k") and not (optimize_clust_params and run_signal_attenuation):
        raise ValueError("tune_attenuation_k=True needs optimize_clust_params=True and run_signal_attenuation=True")
    fgm_dict = {}
    is_cgm_noise = cgm_df.module == NOISE_MODULE
    noise_genes = cgm_df.index[is_cgm_noise].append(pd.Index([] if extra_noise_genes is None else extra_noise_genes))
    cgm_df = cgm_df[~is_cgm_noise].copy()

    modules = list(cgm_df.module.unique())
    module_sizes = cgm_df.module.value_counts().to_dict()
    modules.sort(key=lambda m: module_sizes[m], reverse=True)

    if n_jobs == 1:
        hdbscan_n_jobs = -1
    else:
        available = cpu_count()
        effective_workers = n_jobs if n_jobs > 0 else available
        hdbscan_n_jobs = max(1, available // max(1, effective_workers))

    members = cgm_df.groupby("module").groups
    core_members = cgm_df.groupby("core_module").groups
    tasks = [
        (
            module,
            expr_df[members[module]],
            core_members[module].to_list() if module in core_members else [],
        )
        for module in modules
    ]

    process = partial(
        _process_cgm,
        best_umap_params=best_umap_params,
        optimize_clust_params=optimize_clust_params,
        fgm_min_clust_frac_lst=fgm_min_clust_frac_lst,
        fgm_min_clust_sizes_abs=fgm_min_clust_sizes_abs,
        merge_size_multiplier_lst=merge_size_multiplier_lst,
        gene_network=gene_network,
        hdbscan_n_jobs=hdbscan_n_jobs,
        noise_method=noise_method,
        fgm_noise_kwargs=fgm_noise_kwargs,
        attenuation_kwargs=attenuation_kwargs,
        return_embeddings=return_embeddings,
        random_state=random_state,
        run_signal_attenuation=run_signal_attenuation,
    )
    if n_jobs == 1:
        results = [process(*task) for task in tasks]
    else:
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(process)(*task) for task in tasks
        )

    failed = []
    attenuation_rows = []
    for module, submodules_df, error, attenuation_settings in results:
        fgm_dict[module] = submodules_df
        attenuation_rows.append({"CGM": module, **attenuation_settings})
        if error is not None:
            failed.append(
                {"CGM": module, "n_genes": int(module_sizes[module]), "error": error}
            )

    if failed:
        print(
            f"WARNING: {len(failed)} CGM(s) fell back to an unrefined "
            f"block (no kME noise step, whole CGM as core) after FGM extraction "
            f"failed: {[f['CGM'] for f in failed]}"
        )
        for f in failed:
            print(f"  {f['CGM']} ({f['n_genes']} genes): {f['error']}")

    noise_df = pd.DataFrame(
        {c: NOISE_MODULE for c in ("module", "module_core", "merged_module", "merged_module_core")},
        index=noise_genes,
    )
    fgm_df = pd.concat([*fgm_dict.values(), noise_df], axis=0)
    fgm_df.attrs["failed_cgms"] = failed
    fgm_df.attrs["attenuation"] = pd.DataFrame(attenuation_rows, columns=ATTENUATION_COLUMNS).to_dict()

    return fgm_df


def _report_fgms(fgm_df: pd.DataFrame, cgm_df: pd.DataFrame) -> None:
    print(f"\nResults:")
    print(f"  Number of fine FGMs: {len(np.unique(fgm_df.module))}")
    print(f"  Fine FGM distribution:")
    print(fgm_df.module.value_counts())
    print(f"  Number of merged FGMs: {len(np.unique(fgm_df.merged_module))}")
    print(f"  Merged FGM distribution:")
    print(fgm_df.merged_module.value_counts())

    merged_noise = fgm_df.merged_module == NOISE_MODULE
    print(
        f"  Merged-FGM noise genes: {int(merged_noise.sum())} of {len(fgm_df)} "
        f"({merged_noise.mean():.1%})"
    )
    per_cgm_noise = merged_noise.groupby(cgm_df.module.reindex(fgm_df.index).fillna(NOISE_MODULE)).agg(["sum", "mean"])
    print("  Merged-FGM noise per CGM (count, fraction):")
    print(per_cgm_noise.rename(columns={"sum": "n_noise", "mean": "fraction"}).round(3))


def _write_fgm_outputs(fgm_df: pd.DataFrame, output_dir: str, output_file_names: List[str]) -> None:
    # (column, drop noise sets, file stem, printed label); order = write order
    specs = [
        ("module", False, output_file_names[0], "Fine raw modules"),
        ("module_core", True, output_file_names[1], "Fine filtered modules"),
        ("merged_module", False, f"{output_file_names[0]}_merged", "Merged raw modules"),
        ("merged_module_core", True, f"{output_file_names[1]}_merged", "Merged filtered modules"),
    ]
    outputs = []
    for column, exclude_noise, stem, label in specs:
        d = {
            key: fgm_df[fgm_df[column] == key].index.to_list()
            for key in fgm_df[column].unique()
        }
        if exclude_noise:
            d = {k: v for k, v in d.items() if not k.endswith("-1")}
        outputs.append((d, os.path.join(output_dir, f"{stem}.gmt"), label))

    for d, path, _ in outputs:
        save_modules_to_gmt(d, path)

    print(f"\nSaved results to:")
    for _, path, label in outputs:
        print(f"  {label}: {path}")


def extract_and_save_fgms(
    expr_df: pd.DataFrame,
    cgm_df: pd.DataFrame,
    best_umap_params: Dict,
    fgm_min_clust_frac_lst: List[float] = frac_range(start=0.03, stop=0.1, step=0.01),
    merge_size_multiplier_lst: List[float] = frac_range(start=1.5, stop=3.0, step=0.5),
    optimize_clust_params: bool = False,
    gene_network: Optional[pd.DataFrame] = None,
    output_dir: str = os.path.join(".", "results", "modules"),
    output_file_names: List[str] = ["fgm_results_raw", "fgm_results_filtered"],
    n_jobs: int = 1,
    noise_method: str = "kme",
    fgm_noise_kwargs: Optional[Dict] = None,
    diagnostics_path: Optional[str] = None,
    attenuation_kwargs: Optional[Dict] = None,
    return_embeddings: bool = False,
    extra_noise_genes: Optional[List[str]] = None,
    random_state: int = 42,
    run_signal_attenuation: bool = False,
    fgm_min_clust_sizes_abs: Sequence[int] = FGM_MIN_CLUST_SIZES_ABS,
) -> pd.DataFrame:
    """
    Extract and save FGMs.

    Saves BOTH the fine (unmerged) and the merged labeling:
    `{prefix}_raw.gmt` / `{prefix}_filtered.gmt` (fine `module`/`module_core`)
    and `{prefix}_raw_merged.gmt` / `{prefix}_filtered_merged.gmt`
    (`merged_module`/`merged_module_core`, from the re-condensing merge).
    """
    _banner("FGM Extraction")

    os.makedirs(output_dir, exist_ok=True)

    fgm_df = extract_all_fgms(
        expr_df,
        cgm_df,
        best_umap_params=best_umap_params,
        optimize_clust_params=optimize_clust_params,
        fgm_min_clust_frac_lst=fgm_min_clust_frac_lst,
        merge_size_multiplier_lst=merge_size_multiplier_lst,
        gene_network=gene_network,
        n_jobs=n_jobs,
        noise_method=noise_method,
        fgm_noise_kwargs=fgm_noise_kwargs,
        attenuation_kwargs=attenuation_kwargs,
        return_embeddings=return_embeddings,
        extra_noise_genes=extra_noise_genes,
        random_state=random_state,
        run_signal_attenuation=run_signal_attenuation,
        fgm_min_clust_sizes_abs=fgm_min_clust_sizes_abs,
    )

    attenuation_path = os.path.join(
        output_dir, f"{output_file_names[0].removesuffix('_raw')}_fgm_attenuation.csv"
    )
    pd.DataFrame(fgm_df.attrs["attenuation"], columns=ATTENUATION_COLUMNS).to_csv(attenuation_path, index=False)
    print(f"  FGM attenuation settings per CGM: {attenuation_path}")

    failed_cgms = fgm_df.attrs.get("failed_cgms", [])
    if failed_cgms:
        failed_path = os.path.join(output_dir, f"{output_file_names[0]}_failed_cgms.csv")
        pd.DataFrame(failed_cgms).to_csv(failed_path, index=False)
        print(f"  Failed CGMs (kept as unrefined blocks): {failed_path}")

    _report_fgms(fgm_df, cgm_df)

    if diagnostics_path is not None:
        diagnostics = pd.DataFrame(
            {
                "gene": fgm_df.index,
                "CGM": cgm_df.module.reindex(fgm_df.index).fillna(NOISE_MODULE).to_numpy(),
                "fine_module": fgm_df.module.to_numpy(),
                "merged_module": fgm_df.merged_module.to_numpy(),
                "kme": fgm_df.kme.to_numpy(),
                "kme_qval": fgm_df.kme_qval.to_numpy(),
            }
        )
        diagnostics.to_csv(diagnostics_path, index=False)
        print(f"  FGM kME diagnostics: {diagnostics_path}")

    _write_fgm_outputs(fgm_df, output_dir, output_file_names)

    return fgm_df

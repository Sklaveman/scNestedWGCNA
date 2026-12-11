import os
import optuna
import warnings
import argparse
import pandas as pd

from scnestedwgcna.utils import (
    _banner,
    suppress_warnings,
    load_and_filter_data,
    load_gene_network,
    frac_range,
    FGM_MIN_CLUST_SIZES_ABS,
)
from scnestedwgcna.noise import topk_coexpression_filter
from scnestedwgcna.parameter_optimization import get_umap_params, get_cgm_params
from scnestedwgcna.pipeline import run_cgm_clustering, extract_and_save_fgms

from typing import Dict, List, Optional

# Only UserWarning/FutureWarning are silenced, not a blanket "ignore".
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Relative to the current working directory (not the install location).
DEFAULT_DATA_DIR = "."
DEFAULT_OUTPUT_DIR = os.path.join(".", "results", "modules")


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments (Variant B: src)."""
    parser = argparse.ArgumentParser(
        description=(
            "scNestedWGCNA: hierarchical gene-module detection from single-cell "
            "RNA-seq.\n"
            "Input: normalized SEACells metacell expression (metacells x genes).\n\n"
            "How it works:\n"
            "  1. Genes are clustered on a sqrt(1-R^2) co-expression dissimilarity "
            "(DensMAP UMAP + HDBSCAN) into coarse-grained modules (CGMs).\n"
            "  2. Each CGM is re-clustered, optionally (--signal-attenuation) after "
            "attenuating its dominant signal, into "
            "fine-grained modules (FGMs), which are merged by re-condensing the HDBSCAN tree.\n"
            "  3. Noise genes are removed (optional gene pre-filter, kME test) and "
            "the dense core of each module is kept (graph-degeneracy erosion).\n\n"
            "Parameters use fixed defaults, or are tuned with --optimize-umap/-cgm/-fgm "
            "(the CGM/FGM sweeps score by knowledge_score against a known gene regulatory "
            "network, so --gene-network-file is needed only for those).\n"
            "Output: GMT files (_raw, _filtered, _raw_merged, _filtered_merged) and "
            "diagnostics CSVs in --output-dir."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--input-file",
        type=str,
        required=True,
        help="Input CSV file name containing expression data (should be in data directory)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Directory containing the input data",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for all produced files (GMTs and diagnostics CSVs); "
        "created if missing. Default: <project>/results/modules",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="fgm_results",
        help="Prefix for output files",
    )
    parser.add_argument(
        "--gene-network-file",
        type=str,
        default=None,
        help=(
            "Path to a gene-regulatory-network CSV (columns: target, "
            "regulator, effect; see data/grns/grn_multisim_*.csv) for "
            "knowledge_score optimization. Required only with --optimize-cgm / "
            "--optimize-fgm."
        ),
    )

    parser.add_argument(
        "--optimize-umap",
        action="store_true",
        help="Optimize UMAP parameters with Optuna. Default: off, the --umap-* values are used.",
    )
    parser.add_argument(
        "--min-clust-size-umap", type=int, default=30,
        help="HDBSCAN min_cluster_size used to score each UMAP trial (with --optimize-umap).",
    )
    parser.add_argument(
        "--min-samples-umap", type=int, default=3,
        help="HDBSCAN min_samples used to score each UMAP trial (with --optimize-umap).",
    )
    parser.add_argument(
        "--n-trials-umap", type=int, default=50,
        help="Number of Optuna trials for --optimize-umap.",
    )
    parser.add_argument(
        "--umap-n-neighbors", type=int, default=15,
        help="UMAP n_neighbors used when --optimize-umap is absent.",
    )
    parser.add_argument(
        "--umap-n-components", type=int, default=10,
        help="UMAP n_components used when --optimize-umap is absent.",
    )
    parser.add_argument(
        "--umap-min-dist", type=float, default=0.1,
        help="UMAP min_dist used when --optimize-umap is absent.",
    )

    parser.add_argument(
        "--optimize-cgm",
        action="store_true",
        help="Optimize CGM clustering parameters (knowledge_score sweep; needs "
        "--gene-network-file). Default: off, the --cgm-* values are used.",
    )
    parser.add_argument(
        "--cgm-min-clust-frac-start",
        type=float,
        default=0.03,
        help="CGM min_cluster_size search start, as a fraction of total gene count",
    )
    parser.add_argument(
        "--cgm-min-clust-frac-stop",
        type=float,
        default=0.10,
        help="CGM min_cluster_size search stop, as a fraction of total gene count",
    )
    parser.add_argument(
        "--cgm-min-clust-frac-step",
        type=float,
        default=0.02,
        help="CGM min_cluster_size search step, as a fraction of total gene count",
    )

    parser.add_argument(
        "--cgm-min-clust-size", type=int, default=50,
        help="CGM HDBSCAN min_cluster_size (gene count) used when --optimize-cgm is absent.",
    )
    parser.add_argument(
        "--cgm-min-samples", type=int, default=3,
        help="CGM HDBSCAN min_samples used when --optimize-cgm is absent.",
    )

    parser.add_argument(
        "--fgm-min-clust-frac-start",
        type=float,
        default=0.03,
        help="FGM min_cluster_size search start, as a fraction of the CGM's own gene count",
    )
    parser.add_argument(
        "--fgm-min-clust-frac-stop",
        type=float,
        default=0.10,
        help="FGM min_cluster_size search stop, as a fraction of the CGM's own gene count",
    )
    parser.add_argument(
        "--fgm-min-clust-frac-step",
        type=float,
        default=0.01,
        help="FGM min_cluster_size search step, as a fraction of the CGM's own gene count",
    )
    parser.add_argument(
        "--fgm-min-clust-sizes",
        type=int,
        nargs="*",
        default=list(FGM_MIN_CLUST_SIZES_ABS),
        help="Absolute FGM min_cluster_size values added to the fraction sweep (only those up to the largest "
        "fractional size are used, so small CGMs get none that are too large). Give no values to use the fractions only.",
    )
    parser.add_argument(
        "--fgm-merge-multiplier-start",
        type=float,
        default=1.5,
        help=(
            "Start of the merge_size_multiplier search grid. The coarse "
            "'merge' cut re-condenses the same per-CGM tree at "
            "min_cluster_size * merge_size_multiplier."
        ),
    )
    parser.add_argument(
        "--fgm-merge-multiplier-stop", type=float, default=3.0,
        help="FGM merge multiplier grid: last value (merged min_cluster_size = fine size x multiplier)",
    )
    parser.add_argument(
        "--fgm-merge-multiplier-step", type=float, default=0.5,
        help="FGM merge multiplier grid: step",
    )
    parser.add_argument(
        "--optimize-fgm",
        action="store_true",
        help="Optimize FGM clustering parameters (knowledge_score sweep; needs "
        "--gene-network-file). Default: off, default FGM parameters are used.",
    )

    parser.add_argument(
        "--cgm-noise-filter",
        choices=["none", "hdbscan"],
        default="none",
        help=(
            "CGM-level noise handling. none: every gene goes to its soft-argmax "
            "CGM. hdbscan: HDBSCAN-native noise genes become module_-1."
        ),
    )
    parser.add_argument(
        "--prefilter-genes",
        action="store_true",
        help=(
            "Drop genes without a detectable co-expression partner (top-k "
            "permutation test) BEFORE UMAP/CGM clustering; CGM min_clust_size "
            "fractions are then relative to the filtered gene count. Off by default."
        ),
    )
    parser.add_argument(
        "--prefilter-k", type=int, default=5,
        help="Gene pre-filter: number of strongest correlations averaged per gene (with --prefilter-genes).",
    )
    parser.add_argument(
        "--prefilter-n-perm", type=int, default=20,
        help="Gene pre-filter: number of permutations for the null (with --prefilter-genes).",
    )
    parser.add_argument(
        "--prefilter-fdr", type=float, default=0.1,
        help="Gene pre-filter: genes with a BH q-value above this are removed (with --prefilter-genes).",
    )
    parser.add_argument(
        "--fgm-noise-method",
        choices=["hdbscan", "kme"],
        default="kme",
        help=(
            "FGM-stage noise method (the `noise_method` of extract_all_fgms). "
            "kme: soft assignments for the fine and merged FGMs, then kME of "
            "raw expression against each gene's own fine-FGM eigengene (exact "
            "null + floor); failing genes become module_-1 in both. hdbscan: hard HDBSCAN "
            "labels for the fine and merged FGMs, native -1 = module_-1, no kME."
        ),
    )
    parser.add_argument(
        "--kme-fdr", type=float, default=0.05,
        help="kME noise test: BH FDR level (with --fgm-noise-method kme)",
    )
    parser.add_argument(
        "--kme-min", type=float, default=0.3,
        help="kME noise test: minimum kME a gene needs to stay in its module (with --fgm-noise-method kme)",
    )

    parser.add_argument(
        "--attenuation-k",
        type=float,
        default=2.0,
        help="Exponent k of the main dominant-signal-removal weight w = |r|^k (0 = full "
        "regression removal; larger k removes less). Default 2.",
    )
    parser.add_argument(
        "--signal-attenuation",
        action="store_true",
        help="Attenuate the dominant signal of each CGM before FGM clustering. With "
        "--optimize-fgm the unattenuated matrix competes by knowledge_score. "
        "Default: off. The --attenuation-* options apply only with this flag.",
    )
    parser.add_argument(
        "--tune-attenuation-k",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Choose k per CGM from --attenuation-k-grid by knowledge_score (needs "
        "--optimize-fgm; the FGM stage is up to ~5x slower with the default grid).",
    )
    parser.add_argument(
        "--attenuation-k-grid",
        type=float,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Candidate k values when --tune-attenuation-k is set.",
    )
    parser.add_argument(
        "--attenuation-corr-thr-grid",
        type=float,
        nargs="+",
        default=[0.95, 0.9, 0.85, 0.8, 0.75],
        help="Candidate INGS correlation thresholds (Tier 1 of the attenuation).",
    )
    parser.add_argument(
        "--input-is-log",
        action="store_true",
        help="The input matrix is already log-transformed (e.g. normalization "
        "run with --log1p); skip the log1p step.",
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of parallel jobs for CGM-level FGM extraction. -1 for all cores, 1 for sequential (default).",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Seed for UMAP, the UMAP optimizer, the attenuation bootstrap and "
        "the gene pre-filter permutations (default: 42).",
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Validate CLI arguments: the attenuation settings, and that the
    knowledge_score optimizations have a gene network."""
    if not 0 <= args.random_seed < 2**32:
        raise ValueError("--random-seed must be between 0 and 2**32 - 1")
    if any(s < 2 for s in args.fgm_min_clust_sizes):
        raise ValueError("--fgm-min-clust-sizes values must be >= 2")
    if args.attenuation_k < 0 or any(k < 0 for k in args.attenuation_k_grid):
        raise ValueError("--attenuation-k and --attenuation-k-grid values must be >= 0")
    if not args.attenuation_k_grid or not args.attenuation_corr_thr_grid:
        raise ValueError("--attenuation-k-grid and --attenuation-corr-thr-grid must not be empty")
    if args.tune_attenuation_k and not args.optimize_fgm:
        raise ValueError("--tune-attenuation-k requires --optimize-fgm")
    if args.tune_attenuation_k and not args.signal_attenuation:
        raise ValueError("--tune-attenuation-k requires --signal-attenuation")
    if (args.optimize_cgm or args.optimize_fgm) and not args.gene_network_file:
        raise ValueError(
            "--gene-network-file is required when --optimize-cgm / --optimize-fgm is "
            "used: knowledge_score optimization needs a gene network"
        )


def _print_run_config(args: argparse.Namespace, cgm_min_clust_frac_lst: List[float], fgm_min_clust_frac_lst: List[float], merge_size_multiplier_lst: List[float]) -> None:
    _banner("scNestedWGCNA Variant B - Single-Hierarchy CGM/FGM Extraction", 60)
    print(f"\nInput file: {args.input_file}")
    print(f"Output prefix: {args.output_prefix}")
    print(f"Gene network: {args.gene_network_file or 'not used'}")
    print(f"UMAP optimization: {'ON' if args.optimize_umap else 'OFF'}")
    print(f"CGM optimization: {'ON' if args.optimize_cgm else 'OFF'}")
    print(f"FGM optimization: {'ON' if args.optimize_fgm else 'OFF'}")
    print(f"CGM min_clust_size fractions: {cgm_min_clust_frac_lst}")
    print(f"FGM min_clust_size fractions: {fgm_min_clust_frac_lst}")
    print(f"FGM min_clust_size absolute sizes: {args.fgm_min_clust_sizes}")
    print(f"FGM merge_size multipliers: {merge_size_multiplier_lst}")
    print(f"CGM noise filter: {args.cgm_noise_filter}")
    print(f"Random seed: {args.random_seed}")
    if args.prefilter_genes:
        print(
            f"Gene pre-filter ON:  k={args.prefilter_k}, n_perm={args.prefilter_n_perm}, "
            f"fdr={args.prefilter_fdr} (CGM min_clust_size fractions are relative "
            "to the FILTERED gene count)"
        )
    print(f"FGM noise method: {args.fgm_noise_method}")
    if args.fgm_noise_method == "kme":
        print(f"  kME: fdr={args.kme_fdr}, min_kme={args.kme_min}")
    if not args.signal_attenuation:
        print("Dominant-signal attenuation: OFF")
        return
    print(
        f"Dominant-signal attenuation: k={args.attenuation_k}"
        + (f", tuning k over {args.attenuation_k_grid}" if args.tune_attenuation_k else "")
        + f", corr_thr grid {args.attenuation_corr_thr_grid}"
        + (", input already log" if args.input_is_log else "")
    )


def _prefilter_genes(expr_df: pd.DataFrame, args: argparse.Namespace, output_dir: str) -> pd.DataFrame:
    if not args.prefilter_genes:
        return expr_df
    print("Pre-filtering genes without co-expression partners (top-k permutation)...")
    prefilter = topk_coexpression_filter(
        expr_df,
        k=args.prefilter_k,
        n_perm=args.prefilter_n_perm,
        fdr=args.prefilter_fdr,
        random_state=args.random_seed,
    )
    prefilter.to_csv(
        os.path.join(output_dir, f"{args.output_prefix}_cgm_prefilter.csv")
    )
    n_removed = int(prefilter.is_noise.sum())
    print(
        f"Removed {n_removed} of {len(prefilter)} genes "
        f"({n_removed / len(prefilter):.1%}); {len(prefilter) - n_removed} remain."
    )
    return expr_df.loc[:, ~prefilter.is_noise.to_numpy()]


def _provided_umap_params(args: argparse.Namespace) -> Optional[Dict]:
    if args.optimize_umap:
        return None
    return {
        "n_neighbors": args.umap_n_neighbors,
        "n_components": args.umap_n_components,
        "min_dist": args.umap_min_dist,
    }


def _provided_cgm_params(args: argparse.Namespace, umap_params: Dict) -> Optional[Dict]:
    """CGM params from the CLI; the embedding always uses the UMAP params."""
    if args.optimize_cgm:
        return None
    return {
        "min_clust_size": args.cgm_min_clust_size,
        "min_samples": args.cgm_min_samples,
        "n_neighbors": umap_params["n_neighbors"],
        "n_components": umap_params["n_components"],
        "min_dist": umap_params["min_dist"],
    }


def main() -> None:
    args = parse_arguments()
    validate_args(args)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    input_path = os.path.join(args.data_dir, args.input_file)
    output_files = [f"{args.output_prefix}_raw", f"{args.output_prefix}_filtered"]

    gene_network = load_gene_network(args.gene_network_file)

    cgm_min_clust_frac_lst = frac_range(
        args.cgm_min_clust_frac_start,
        args.cgm_min_clust_frac_stop,
        args.cgm_min_clust_frac_step,
    )
    fgm_min_clust_frac_lst = frac_range(
        args.fgm_min_clust_frac_start,
        args.fgm_min_clust_frac_stop,
        args.fgm_min_clust_frac_step,
    )
    merge_size_multiplier_lst = frac_range(
        args.fgm_merge_multiplier_start,
        args.fgm_merge_multiplier_stop,
        args.fgm_merge_multiplier_step,
    )

    _print_run_config(args, cgm_min_clust_frac_lst, fgm_min_clust_frac_lst, merge_size_multiplier_lst)

    try:
        print("\n" + "-" * 40)
        print("Loading and filtering data...")
        expr_df = load_and_filter_data(input_path)
        print(f"Data shape: {expr_df.shape}")

        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        all_genes = expr_df.columns
        expr_df = _prefilter_genes(expr_df, args, output_dir)

        best_umap_params = get_umap_params(
            expr_df,
            args.optimize_umap,
            args.min_clust_size_umap,
            args.min_samples_umap,
            args.n_trials_umap,
            _provided_umap_params(args),
            random_state=args.random_seed,
        )

        best_cgm_params = get_cgm_params(
            expr_df,
            best_umap_params,
            args.optimize_cgm,
            cgm_min_clust_frac_lst,
            gene_network,
            _provided_cgm_params(args, best_umap_params),
            random_state=args.random_seed,
            noise_method=args.cgm_noise_filter,
        )

        cgm_final_df = run_cgm_clustering(
            expr_df, best_cgm_params, cgm_noise_filter=args.cgm_noise_filter,
            random_state=args.random_seed,
        )

        fgm_df = extract_and_save_fgms(
            expr_df,
            cgm_final_df,
            best_umap_params,
            fgm_min_clust_frac_lst,
            merge_size_multiplier_lst,
            args.optimize_fgm,
            gene_network,
            output_dir,
            output_files,
            n_jobs=args.n_jobs,
            noise_method=args.fgm_noise_method,
            fgm_noise_kwargs={
                "kme_fdr": args.kme_fdr,
                "kme_min": args.kme_min,
            },
            diagnostics_path=os.path.join(output_dir, f"{args.output_prefix}_fgm_kme.csv"),
            extra_noise_genes=all_genes.difference(expr_df.columns).to_list(),
            random_state=args.random_seed,
            run_signal_attenuation=args.signal_attenuation,
            fgm_min_clust_sizes_abs=args.fgm_min_clust_sizes,
            attenuation_kwargs={
                "attenuation_k": args.attenuation_k,
                "tune_attenuation_k": args.tune_attenuation_k,
                "attenuation_k_lst": args.attenuation_k_grid,
                "attenuation_corr_thr_lst": args.attenuation_corr_thr_grid,
                "input_is_log": args.input_is_log,
            },
        )

        _banner("Workflow completed successfully!", 60)

    except Exception as e:
        print(f"\nERROR: Workflow failed with error: {str(e)}")
        raise


if __name__ == "__main__":
    with suppress_warnings([UserWarning, FutureWarning]):
        main()

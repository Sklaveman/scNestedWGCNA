# Tests for `scnestedwgcna`

pytest suite for the current implementation (`src/scnestedwgcna/`). The archived `data/old/src/` is not tested here.
Nothing in the package is modified; all outputs go to pytest `tmp_path`.

## Running (from the project root)

```bash
# fast suite (default, ~1-1.5 min): slow tests are skipped
conda run -n sc_analysis python -m pytest tests

# everything, including slow end-to-end / real-data / loky tests (several extra minutes)
conda run -n sc_analysis python -m pytest tests --runslow

# one file / one marker / show xfail reasons
conda run -n sc_analysis python -m pytest tests/test_genfocus.py
conda run -n sc_analysis python -m pytest tests -m real_data --runslow
conda run -n sc_analysis python -m pytest tests -rx
```

Needs `pytest` in `sc_analysis` (`pip install pytest`; it was not installed originally).
Run serially (no pytest-xdist). `conftest.py` caps OMP/BLAS/NUMBA threads at 2.

## Benchmark tests (separate)

`benchmarks/` is dev-only (extras `dbcv`, `ctxcore`); its tests live in `benchmarks/tests/` (`test_metrics.py` for `metrics.py`, `test_run_validation.py` for `load_gmt`, CLI and `main` on a synthetic h5ad; own `conftest.py` with `REAL_GT`; skipped if the extras are missing) and are run separately:

```bash
conda run -n sc_analysis python -m pytest benchmarks/tests
```

## Layout

| file | covers |
|---|---|
| `conftest.py` | thread caps (package must be installed: `pip install -e .`), `--runslow`, fixtures (synthetic block data, real-data subsample) |
| `pytest.ini` | markers, quiet output |
| `test_utils_core.py` | (`graph.py`, `utils.py`) `get_adjacency`, `symmetrize`, `core_decomposition`, `errode_clusters`, `save_modules_to_gmt`, `suppress_warnings` |
| `test_clustering.py` | (`clustering.py`) `get_clust`, `get_clust_hierarchy`, `recondense_labels` (incl. coarse-cut merging, integer labels), `get_cgms`, `get_fgms_from_cgm` (incl. an unstubbed 2-module integration test) |
| `test_noise_handling.py` | noise rework: `topk_coexpression_filter` (planted structure, sparsity, calibration, chunk invariance, zero variance), `kme_noise` (nulls, `tested`/-1/<4-gene rules, BH scope, uniform p-values, determinism), small-constituent case and kme_noise call arguments (stubbed) via `_assemble_merged_labels` and `get_fgms_from_cgm`, `errode_clusters` robustness, `get_cgms` noise modes, `recondense_soft_labels` (incl. the fine-fit vs direct coarse-fit regression on `examples/` data), merged-core prefixes (all noise is the single `module_-1`; `_prefix`), `fgm_noise_method="none"` equivalence, fallback-DataFrame alignment |
| `test_dominant_signal_attenuation.py` | `select_ings`, `attenuate_dominant_signal` (slope recovery, brute-force oracle, leave-one-out, mean preservation, variance fraction, monotone in `k`, degenerate genes, duplicates, `input_is_log`, validation) |
| `test_parameter_optimization_attenuation.py` | `select_attenuation_params` (Tier 1) and the `(corr_thr, k)` Tier-2 search in `get_fgms_from_cgm` with a fake clustering optimizer (default/tuning regimes, the `run_signal_attenuation` x `optimize_clust_params` combinations, unattenuated candidate winning/tying/alone, ties, `attenuation_k` added to grid, raw fallback, `attrs["attenuation"]`) |
| `test_parameter_optimization.py` | knowledge score (MCC: hand values, range, self-loops, degenerate cases, oracle), CGM/FGM/UMAP optimizers, sweep-score == output-score parity per noise mode, noise-setting wiring and validation, `select_attenuation_params` smoke tests |
| `test_run_nested_wgcna.py` | loaders, `frac_range`, `_process_cgm` (4-tuple with attenuation settings; opt-in `return_embeddings` adds `raw_umap*`/`attenuated_umap*` columns, real-run label equality with the default call, NaN columns for a failed CGM), `extract_all_fgms` (noise CGM / `extra_noise_genes` kept as `module_-1`, also as a pandas Index incl. empty; only-noise CGMs no longer raise), `extract_and_save_fgms` (one `module_-1` set in raw GMTs, none in filtered; incl. kME diagnostics CSV, `fgm_attenuation.csv`, `fgm_noise_kwargs`, `attenuation_kwargs`), CLI (incl. noise and `--norm-*` flags), `validate_args`, `main` wiring incl. `--prefilter-genes` pre-filter (fake FGM engine) |
| `test_run_seacells.py` | CLI surface (typed args, `str2bool`) and raw-counts-only `main()` of `cli/seacells.py` with a **stubbed** `SEACells` module (real SEACells lives in `seacells_env`) |
| `test_normalization.py` | `normalization.py` (poscounts / cell-type-aware size factors, `normalize_counts`, `groups_from_metacell_names`, `normalize_seacells_adata`) |
| `test_normalization_integration.py` | synthetic ground-truth depth recovery, the three real metacell files via `cli/normalize.py`, pipeline compatibility (`get_adjacency`, `select_ings` + `attenuate_dominant_signal`), `run_seacells.main --out-norm-filename` with stubbed SEACells, optional DESeq2 comparison (skipped when not installed) |
| `test_equivalence_knowledge_cache.py` | `compute_knowledge_score` with/without `knowledge_cache` vs an independent MCC reference (`sklearn.metrics.matthews_corrcoef` on pair indicators; 360 seeded random cases, hand case, fallbacks), CGM/FGM sweeps with vs without the cache |
| `test_equivalence_ings.py` | `select_ings` == `_ings_from_correlations(_ings_correlations(...))` over thresholds/methods/core/log; `select_attenuation_params` == per-threshold `select_ings` + recomputed bootstrap Jaccard; degenerate inputs |
| `test_equivalence_embedding.py` | `_embed_dissim` determinism and == `_embed(_dissimilarity())`; `get_clust_hierarchy(embedding=)` == refit; sweeps embed once per call; sweep results == per-`min_samples` refit |
| `test_pipeline_e2e.py` | `cli/scnested_wgcna.main` end-to-end (fast version stubs the attenuation Tier-1; slow versions use real subsampled data and real loky) |

## Data

* Mostly small synthetic matrices (80 metacells x 90 genes, 3 planted blocks).
* `real_subsample` fixture: deterministic 120 metacells x 170 genes drawn from
  `data/old/seacells_tp10k_grouped_data_1140.csv` (3 ground-truth modules x 50 genes + 20 noise genes) with the
  matching slice of `data/grns/grn_multisim_1140.csv`. Read-only.

## xfail policy

Tests marked `xfail(strict=True)` document suspected source bugs (reason string says what is wrong).
If a bug is fixed the test XPASSes and, being strict, fails loudly: remove the marker then.
Run `pytest tests -rx` to list them.


Real-data fixtures (120 metacells x 170 genes of the 1140 simulation, truth map, GRN) are committed in `tests/data/`; tests that need the full local `data/` skip when it is absent.

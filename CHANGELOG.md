# Changelog

## 0.1.0 (unreleased)
- **Behaviour change:** the FGM `min_cluster_size` sweep now also tries the absolute sizes 5, 10 and 20 (new
  `--fgm-min-clust-sizes`; library argument `fgm_min_clust_sizes_abs` / `min_clust_sizes_abs`; give no values to use the
  fractions alone). Only sizes up to the largest fractional size are added, so small CGMs are unaffected. In tests on the
  multisim CGMs the optimizer preferred 5-10 genes regardless of CGM size, and the default 3-10% fractions were too coarse for
  CGMs of about 1000 genes or more; the sweep gains sizes only for CGMs of about 110 genes or more (always above about
  175), so smaller CGMs are unchanged; where it changes, selected parameters and FGMs can differ, and the sweep has about
  40% more settings for large CGMs. Sizes below 5 were not tested.
- **Behaviour change:** with `noise_method="kme"` the kME noise calls now also apply to the fine FGMs: failing
  genes are `module_-1` in `module` / `module_core` (and the fine GMTs), and the fine core is eroded after the
  calls. `fine_module` in `{prefix}_fgm_kme.csv` no longer records which fine FGM a noise gene was tested against.
- **Behaviour change:** `knowledge_score` is now the Matthews correlation coefficient between "gene pair is
  co-clustered" and "gene pair is known" (range -1 to 1). A clustering that groups no gene pair or every pair
  scores -1.0; otherwise the score is 0.0 if no pair or every pair is known. The odds ratio was removed, there is no
  option to switch back, and scores are not comparable with earlier ones; selected parameters can differ. A
  clustering that matches the knowledge exactly now scores 1 (before: 0). Self-pairs in a gene network are ignored
  (before: counted as known pairs that were not co-clustered; the 2150 simulation GRN has 10).
- **Fix:** the `gene_pathway_dict` knowledge score no longer depends on the dictionary key order (known pairs are
  now sorted like co-clustered pairs).
- **Fix:** when HDBSCAN selects no cluster, soft labelling (`get_cgms` with `noise_method="none"`, fine FGMs with
  `"kme"`) now labels every gene `module_-1` instead of putting all genes into module 0.
- **Fix:** with `noise_method="kme"` the merged FGM cut was wrong on `hdbscan` 0.8.44, which selects clusters for
  soft membership from `labels_`; `recondense_soft_labels` now replaces them. Merged FGM results change.
- **Fix / behaviour change:** the CGM and FGM parameter sweeps score the labels the pipeline outputs for the chosen
  noise method (soft labels, soft labels + kME, or hard HDBSCAN labels) instead of always hard labels, so selected
  parameters can differ.
- **Breaking rename:** the FGM-stage step formerly called "confounder regression" is now **dominant-signal
  attenuation**. Module `confounder_regression` -> `dominant_signal_attenuation`; `regress_out_confounder` ->
  `attenuate_dominant_signal`; `select_confounder_params` -> `select_attenuation_params`;
  `run_cgm_normalization` -> `run_signal_attenuation`; `norm_kwargs` -> `attenuation_kwargs`; `norm_k`,
  `tune_norm_k`, `norm_k_lst`, `norm_corr_thr_lst` -> `attenuation_k`, `tune_attenuation_k`,
  `attenuation_k_lst`, `attenuation_corr_thr_lst`; CLI `--cgm-normalization`, `--norm-*`, `--tune-norm-k` ->
  `--signal-attenuation`, `--attenuation-*`, `--tune-attenuation-k`; `attrs["normalization"]` ->
  `attrs["attenuation"]`; `norm_umap*` columns -> `attenuated_umap*`; `{prefix}_fgm_normalization.csv` ->
  `{prefix}_fgm_attenuation.csv`. Count normalization (`normalization.py`) is unchanged.
- **Behaviour change:** FGM-stage dominant-signal attenuation is now opt-in (`run_signal_attenuation=False` by default,
  CLI `--signal-attenuation`). With FGM optimization the unnormalized matrix is also a candidate.
- **Behaviour change:** default FGM grids are min_cluster_size fractions 0.03-0.10 step 0.01 (CLI stop/step
  were 0.20/0.03) and merge multipliers 1.5-3.0 step 0.5. `extract_all_fgms` defaults to
  `optimize_clust_params=False` and raises if optimization is requested without a gene network.
- New `--random-seed` CLI option and `random_state` argument through the CGM/FGM pipeline
  (UMAP, UMAP optimizer, attenuation bootstrap, gene pre-filter). The default, 42, matches the previous fixed seeds.
- Restructured as an installable package `scnestedwgcna` (src layout) with console commands
  `scnestedwgcna`, `scnestedwgcna-normalize`, `scnestedwgcna-seacells`.
- **Behaviour change:** `--data-dir` now defaults to the current directory and `--output-dir`
  to `./results/modules` (previously relative to the repository/script location).
- Internal modules split: `utils` (basics), `graph`, `noise`, `clustering`, `plotting`, `pipeline`; moved functions are no longer importable from `scnestedwgcna.utils`.
- Requires Python >= 3.11 (SEACells needs it and is installed in the same environment). Install docs are
  uv-first, with SEACells installed from GitHub; the draft Bioconda recipe was removed.
- `scnestedwgcna-seacells --help` no longer requires SEACells/scanpy/anndata to be installed.

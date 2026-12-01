# scNestedWGCNA

Hierarchical gene module detection from single-cell RNA-seq metacells. Genes are clustered
in two levels: **coarse-grained modules (CGMs)** (DensMAP UMAP + HDBSCAN on a
sqrt(1-R²) gene-gene dissimilarity), then **fine-grained modules (FGMs)** inside each CGM
by re-clustering, optionally after dominant-signal
attenuation (off by default). See [docs/method_desc.md](docs/method_desc.md).

## Install

Requires Python >= 3.11. The recommended route is [uv](https://docs.astral.sh/uv/), with
everything (including SEACells, for building metacells) in one environment:

```bash
uv venv ~/envs/scnested --python 3.12            # create the environment (downloads Python if missing)
source ~/envs/scnested/bin/activate              # activate it
git clone https://github.com/Sklaveman/scNestedWGCNA && cd scNestedWGCNA
uv pip install .                                 # scNestedWGCNA and its dependencies
uv pip install "git+https://github.com/dpeerlab/SEACells.git" ipython "anndata<0.12" "zarr<3" "pandas<3"
```
For development use `uv pip install -e ".[dev]"` instead of `uv pip install .`. If you bring your
own metacell table (see below), skip the last command; plain `pip install .` also works.

### New to uv?
uv is a fast Python package and environment manager, independent of conda.
- Install it: `curl -LsSf https://astral.sh/uv/install.sh | sh` (or `brew install uv` on macOS).
  Check with `uv --version`.
- Create an environment: `uv venv <folder> --python 3.12` (uv downloads that Python if needed).
- Activate it: `source <folder>/bin/activate` (Windows: `<folder>\Scripts\activate`, not tested);
  leave it with `deactivate`.
- Install packages into the active environment: `uv pip install <package>`.
- Remove everything: delete the folder.
- Do not keep a conda environment active at the same time (run `conda deactivate` first).

### Metacells and SEACells
`scnestedwgcna` and `scnestedwgcna-normalize` only need a **metacell x gene table of summed
counts** (CSV); any metacell method can produce it. `scnestedwgcna-seacells` is a convenience
wrapper that builds the metacells with [SEACells](https://github.com/dpeerlab/SEACells). It needs
SEACells and `scnestedwgcna` in the **same** environment; the other two commands only need the CSV.
If SEACells is missing, the command stops with the install command above.

Install SEACells from GitHub as shown, not from PyPI: the `SEACells` on PyPI is an older release
(2023).

**The extra pins are specific to SEACells 0.3.3.**
- `ipython`: imported by SEACells but not declared;
- `anndata<0.12`: anndata 0.13 removed an argument SEACells passes;
- `zarr<3`: required by anndata 0.11;
- `pandas<3`: lets anndata 0.11 write `.h5ad` files.

Future SEACells versions may make a pin unnecessary or wrong. If the install or
`scnestedwgcna-seacells` fails, or a pin conflicts with a newer SEACells, install without the pins
first and add back only those the error message asks for. Linux and Windows are untested.

## Quickstart

```bash
# 1. (optional) metacells from a cell-level .h5ad, in the SEACells environment
scnestedwgcna-seacells --adata-path cells.h5ad --celltype-column celltype \
    --out-filename metacells_sum.csv

# 2. cell-type-aware normalization of summed metacell counts
scnestedwgcna-normalize --input examples/seacells_sum_1140.csv --output metacells_norm.csv

# 3. nested module detection
scnestedwgcna --input-file metacells_norm.csv --output-prefix fgm_results \
    --output-dir results/modules
```
`--data-dir` (where `--input-file` is looked up) defaults to the current directory and
`--output-dir` to `./results/modules`. Run `scnestedwgcna --help` for all options
(UMAP/CGM/FGM optimization, noise filters, `--gene-network-file`, `--n-jobs`, `--random-seed`; default 42).
Per-CGM dominant-signal attenuation before FGM clustering is off unless `--signal-attenuation`
is given; with `--optimize-fgm` the unattenuated matrix also competes, chosen by knowledge score.
Outputs are GMT files (`*_raw`, `*_filtered`, `*_raw_merged`, `*_filtered_merged`) plus diagnostics CSVs.

A walkthrough is in [examples/tutorial.ipynb](examples/tutorial.ipynb) (uses the small files in `examples/`).

## Package layout and Python API

| Module | Contents |
|---|---|
| `scnestedwgcna.utils` | loaders (`load_and_filter_data`, `load_gene_network`), `frac_range`, GMT writer, small helpers |
| `scnestedwgcna.graph` | gene-gene adjacency, dense-core erosion |
| `scnestedwgcna.noise` | top-k co-expression pre-filter, kME noise test |
| `scnestedwgcna.clustering` | UMAP + HDBSCAN: CGMs (`get_cgms`) and FGMs (`get_fgms_from_cgm`) |
| `scnestedwgcna.parameter_optimization` | UMAP / CGM / FGM parameter search, knowledge score |
| `scnestedwgcna.pipeline` | CGM -> FGM workflow used by the CLI (`extract_and_save_fgms`) |
| `scnestedwgcna.normalization`, `dominant_signal_attenuation` | metacell count normalization, FGM-stage dominant-signal attenuation |
| `scnestedwgcna.plotting` | plotting helpers (`plot_3d`) |
| `scnestedwgcna.cli` | the three console commands |

```python
from scnestedwgcna.utils import load_and_filter_data
from scnestedwgcna.clustering import get_cgms

expr = load_and_filter_data("metacells_norm.csv")      # metacells x genes
dissim, embedding, cgm_df, counts, clusterer = get_cgms(expr, min_clust_size=50, min_samples=3)
```

## Development

```bash
uv pip install -e ".[dev]"   # or pip, in a Python >= 3.11 environment
pytest tests            # fast suite
pytest tests --runslow  # + UMAP/HDBSCAN pipeline tests
```

## License / citation
MIT, see [LICENSE](LICENSE). Citation: TODO.

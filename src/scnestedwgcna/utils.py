"""Basic helpers: noise-module label, file loaders, GMT writer, small utilities."""
import warnings
import pandas as pd
from contextlib import contextmanager
from typing import Iterable, Iterator, List, Optional, Type, Union


FGM_MIN_CLUST_SIZES_ABS = (5, 10, 20)  # absolute FGM min_cluster_size candidates added to the fraction sweep
NOISE_MODULE = "module_-1"  # the one noise module: CGM, kME and core-erosion noise all end here


def _prefix(name: str, labels: Iterable[int]) -> list:
    """`name_label` string for every label; label -1 (noise) is always `NOISE_MODULE`."""
    return [NOISE_MODULE if label == -1 else f"{name}_{label}" for label in labels]


def save_modules_to_gmt(
    data: Union[pd.DataFrame, dict[str, list[str]]],
    output_filename: str = "gene_modules.gmt",
) -> None:
    """
    Saves gene modules from a DataFrame or a dictionary to a GMT file.

    Args:
        data: Pandas DataFrame with columns `gene` and `module` (written sorted
              by module), or a dictionary where keys are module names and values
              are lists of gene symbols (written in dict order).
        output_filename: Name of the output GMT file (with a default: "gene_modules.gmt").
    """

    if isinstance(data, pd.DataFrame):
        if not all(col in data.columns for col in ["gene", "module"]):
            raise ValueError(
                "DataFrame must contain columns named 'gene' and 'module'."
            )

        modules = data.groupby("module")["gene"].apply(list).items()

    elif isinstance(data, dict):
        modules = data.items()

    else:
        raise TypeError("Input data must be a Pandas DataFrame or a dictionary.")

    with open(output_filename, "w") as f:
        for module_name, genes in modules:
            genes_str = "\t".join(genes)
            f.write(f"{module_name}\t{module_name}\t{genes_str}\n")


@contextmanager
def suppress_warnings(categories: Iterable[Type[Warning]]) -> Iterator[None]:
    with warnings.catch_warnings():
        for category in categories:
            warnings.filterwarnings("ignore", category=category)
        yield


def _banner(title: str, width: int = 50) -> None:
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def load_and_filter_data(input_path: str) -> pd.DataFrame:
    """Load the expression CSV and drop all-zero genes."""
    expr_df = pd.read_csv(input_path, index_col=0)
    zero_genes = expr_df.loc[:, (expr_df == 0).all()].columns
    return expr_df.loc[:, ~expr_df.columns.isin(zero_genes)]


def load_gene_network(path: Optional[str]) -> Optional[pd.DataFrame]:
    """
    Load a gene-regulatory-network CSV (e.g. data/grns/grn_multisim_*.csv,
    columns: target, regulator, effect) for use as `gene_network` in
    knowledge_score optimization. `compute_knowledge_score()` reads the
    first two columns positionally, so no column-name handling is needed.

    knowledge_score is the only supported objective, so the CLI requires this
    file (`--gene-network-file`).
    """
    if path is None:
        return None
    return pd.read_csv(path)


def frac_range(start: float, stop: float, step: float) -> List[float]:
    """Inclusive float range, rounded to avoid classic np.arange fencepost
    drift (e.g. stop being excluded/included inconsistently near boundaries)."""
    n_steps = int(round((stop - start) / step)) + 1
    return [round(start + i * step, 6) for i in range(n_steps) if start + i * step <= stop + 1e-9]

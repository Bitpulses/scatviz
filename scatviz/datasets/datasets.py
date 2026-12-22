"""
Example datasets

This module provides functions for loading and generating example datasets
for testing and demonstration.
"""

from anndata import AnnData
from pathlib import Path


def load_pbmc3k() -> AnnData:
    try:
        import scanpy as sc

        return sc.datasets.pbmc3k()
    except Exception as err:
        raise RuntimeError(f"Failed to load pbmc3k dataset: {err}") from err


def load_example_data() -> AnnData:
    """
    Load example data from local pancreas_day15.h5ad file.

    The file must be located in the same directory as this module.

    Returns:
        AnnData object with the example pancreas dataset

    Examples:
        >>> import scatviz as scv
        >>> adata = scv.datasets.load_example_data()
    """
    file_path = Path(__file__).resolve().parent / "pancreas_day15.h5ad"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Example file not found: {file_path}\n"
            "Please place pancreas_day15.h5ad in the scatviz/datasets directory."
        )

    import scanpy as sc
    return sc.read_h5ad(str(file_path))

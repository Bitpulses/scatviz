"""
Example datasets

This module provides functions for loading and generating example datasets
for testing and demonstration.
"""

from anndata import AnnData
from pathlib import Path
from scanpy import read_h5ad

def load_pbmc3k() -> AnnData:
    """
    Load the PBMC 3k dataset.
    
    This is a classic dataset of 3k PBMCs from 10x Genomics.
    
    Returns:
        AnnData object with PBMC 3k data
        
    Examples:
        >>> import pysckit as pys
        >>> adata = pys.datasets.load_pbmc3k()
    """
    # This would normally download the data
    # For now, we'll create a placeholder or use scanpy's version
    try:
        import scanpy as sc
        adata = sc.datasets.pbmc3k()
        return adata
    except:
        print("Could not load pbmc3k dataset. Please install scanpy.")
        # Return simulated data instead
        return simulate_data(n_cells=3000, n_genes=2000)


def load_example_data() -> AnnData:
    """
    Load example data from local pancreas_day15.h5ad file.

    The file must be located in the same directory as this module.
    """
    file_path = Path(__file__).resolve().parent / "pancreas_day15.h5ad"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Example file not found: {file_path}\n"
            "Please place pancreas_day15.h5ad in the pysckit/datasets directory."
        )

    import scanpy as sc
    return sc.read_h5ad(str(file_path))
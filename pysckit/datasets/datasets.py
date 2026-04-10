"""
Example datasets

This module provides functions for loading and generating example datasets
for testing and demonstration.
"""

from typing import Optional

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix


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


def load_example_data(
    n_cells: int = 1000,
    n_genes: int = 2000,
    n_clusters: int = 5
) -> AnnData:
    """
    Load or generate example data.
    
    Parameters:
        n_cells: Number of cells
        n_genes: Number of genes
        n_clusters: Number of clusters
        
    Returns:
        AnnData object with example data
        
    Examples:
        >>> import pysckit as pys
        >>> adata = pys.datasets.load_example_data()
    """
    return simulate_data(n_cells, n_genes, n_clusters)


def simulate_data(
    n_cells: int = 1000,
    n_genes: int = 2000,
    n_clusters: int = 5,
    n_markers: int = 50,
    random_state: int = 42,
    sparse: bool = False
) -> AnnData:
    """
    Simulate single-cell RNA-seq data.
    
    This function generates simulated single-cell data with cluster-specific
    marker genes for testing and demonstration purposes.
    
    Parameters:
        n_cells: Number of cells to simulate
        n_genes: Number of genes to simulate
        n_clusters: Number of clusters
        n_markers: Number of marker genes per cluster
        random_state: Random seed for reproducibility
        sparse: Whether to return sparse matrix
        
    Returns:
        AnnData object with simulated data
        
    Examples:
        >>> import pysckit as pys
        >>> adata = pys.datasets.simulate_data(n_cells=1000, n_genes=2000)
    """
    np.random.seed(random_state)
    
    # Generate cluster assignments
    clusters = np.random.randint(0, n_clusters, n_cells)
    
    # Generate expression data
    # Base expression: mostly zeros with some noise
    data = np.random.negative_binomial(
        n=10,
        p=0.3,
        size=(n_cells, n_genes)
    ).astype(float)
    
    # Add cluster-specific markers
    for cluster in range(n_clusters):
        cluster_cells = clusters == cluster

        # Select marker genes for this cluster
        marker_start = cluster * n_markers
        marker_end = marker_start + n_markers
        
        # Calculate actual number of marker genes available
        actual_marker_genes = max(0, min(marker_end, n_genes) - marker_start)
        
        if actual_marker_genes > 0:
            # Upregulate markers in cluster cells
            data[np.ix_(cluster_cells, range(marker_start, marker_start + actual_marker_genes))] += \
                np.random.negative_binomial(n=50, p=0.3, size=(cluster_cells.sum(), actual_marker_genes))
    
    # Create sparse matrix if requested
    if sparse:
        data = csr_matrix(data)
    
    # Create gene names
    gene_names = [f'Gene{i}' for i in range(n_genes)]
    
    # Create cell names
    cell_names = [f'Cell{i}' for i in range(n_cells)]
    
    # Create AnnData object
    adata = AnnData(
        X=data,
        obs=pd.DataFrame({
            'cluster': pd.Categorical(clusters.astype(str)),
            'n_counts': data.sum(axis=1).A1 if sparse else data.sum(axis=1),
            'n_genes': (data > 0).sum(axis=1).A1 if sparse else (data > 0).sum(axis=1)
        }, index=cell_names),
        var=pd.DataFrame({
            'gene_name': gene_names,
            'n_cells': (data > 0).sum(axis=0).A1 if sparse else (data > 0).sum(axis=0)
        }, index=gene_names)
    )
    
    # Add fake PCA and UMAP coordinates
    n_pcs = 50
    adata.obsm['X_pca'] = np.random.randn(n_cells, n_pcs)
    adata.obsm['X_umap'] = np.random.randn(n_cells, 2)
    
    # Add cluster colors
    from ..plotting._utils import get_color_palette
    colors = get_color_palette(n_clusters)
    adata.uns['cluster_colors'] = colors
    
    return adata

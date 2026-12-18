"""
Example datasets

This module provides functions for loading and generating example datasets
for testing and demonstration.
"""

import numpy as np
import pandas as pd
from anndata import AnnData
from pathlib import Path
from scipy.sparse import csr_matrix


def load_pbmc3k() -> AnnData:
    """
    Load the PBMC 3k dataset.

    This is a classic dataset of 3k PBMCs from 10x Genomics, downloaded
    through scanpy. If the download fails, a simulated dataset with the
    same size is returned instead.

    Returns:
        AnnData object with PBMC 3k data

    Examples:
        >>> import scatviz as pys
        >>> adata = pys.datasets.load_pbmc3k()
    """
    try:
        import scanpy as sc
        return sc.datasets.pbmc3k()
    except Exception as err:  # noqa: BLE001 - any download/cache problem falls back
        print(f"Could not load pbmc3k dataset ({err}). Returning simulated data instead.")
        return simulate_data(n_cells=3000, n_genes=2000)


def load_example_data() -> AnnData:
    """
    Load example data from local pancreas_day15.h5ad file.

    The file must be located in the same directory as this module.

    Returns:
        AnnData object with the example pancreas dataset

    Examples:
        >>> import scatviz as pys
        >>> adata = pys.datasets.load_example_data()
    """
    file_path = Path(__file__).resolve().parent / "pancreas_day15.h5ad"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Example file not found: {file_path}\n"
            "Please place pancreas_day15.h5ad in the scatviz/datasets directory."
        )

    import scanpy as sc
    return sc.read_h5ad(str(file_path))


def simulate_data(
    n_cells: int = 1000,
    n_genes: int = 2000,
    n_clusters: int = 5,
    n_markers: int = 50,
    random_state: int = 42,
) -> AnnData:
    """
    Simulate a scRNA-seq dataset with cluster-specific marker genes.

    The expression matrix holds raw counts generated from a Poisson model.
    Each cluster has its own set of ``n_markers`` genes with a higher
    expression rate, so that ``find_markers`` can recover them. In addition
    to the counts, a PCA embedding (``X_pca``) and a simple two-dimensional
    layout (``X_umap``) are stored in ``adata.obsm``.

    Parameters:
        n_cells: Number of cells (spread evenly over the clusters)
        n_genes: Number of genes
        n_clusters: Number of cell clusters
        n_markers: Number of marker genes per cluster
        random_state: Random seed for reproducibility

    Returns:
        AnnData object with the simulated data. ``adata.obs['cluster']``
        holds the cluster labels as a categorical.

    Examples:
        >>> import scatviz as pys
        >>> adata = pys.datasets.simulate_data(n_cells=500, n_genes=1000, n_clusters=3)
    """
    if n_genes < n_clusters:
        raise ValueError(f"Need at least {n_clusters} genes for {n_clusters} clusters, got {n_genes}")
    n_markers = min(n_markers, n_genes // n_clusters)

    rng = np.random.default_rng(random_state)

    # Cluster assignment
    clusters = np.array([f"c{i}" for i in range(n_clusters)])
    cluster_codes = rng.integers(0, n_clusters, size=n_cells)

    # Baseline expression rate plus a strong boost for each cluster's marker genes
    rates = np.full(n_genes, 0.05)
    rates += rng.uniform(0, 0.3, size=n_genes)
    gene_cluster = np.full(n_genes, -1)
    for i in range(n_clusters):
        marker_idx = np.arange(i * n_markers, (i + 1) * n_markers)
        rates[marker_idx] = 0.3
        gene_cluster[marker_idx] = i

    lam = rates[None, :] * np.repeat(rng.uniform(0.5, 2.0, size=(n_cells, 1)), n_genes, axis=1)
    for i in range(n_clusters):
        rows = cluster_codes == i
        lam[np.ix_(rows, gene_cluster == i)] *= 8.0

    X = csr_matrix(rng.poisson(lam).astype(np.float32))

    obs = pd.DataFrame(
        {"cluster": pd.Categorical.from_codes(cluster_codes, categories=clusters)},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {"gene_ids": [f"ENSG{i:011d}" for i in range(n_genes)], "gene_cluster": gene_cluster},
        index=[f"gene_{i}" for i in range(n_genes)],
    )
    adata = AnnData(X=X, obs=obs, var=var)

    # PCA on log-normalized counts (plain SVD, so no scanpy call is needed)
    row_sums = np.asarray(X.sum(axis=1)).ravel()
    n_pca_cells = min(n_cells, max(1, 5_000_000 // n_genes))
    dense = X[:n_pca_cells].toarray() * (1e4 / np.maximum(row_sums[:n_pca_cells], 1))[:, None]
    dense = np.log1p(dense)
    centered = dense - dense.mean(axis=0)
    n_comps = int(min(50, *centered.shape))
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    pca = u[:, :n_comps] * s[:n_comps]
    if n_pca_cells < n_cells:
        pca = np.vstack([pca, np.zeros((n_cells - n_pca_cells, n_comps))])
    adata.obsm["X_pca"] = pca

    # Simple two-dimensional layout: cluster centres on a circle with noise
    angles = np.linspace(0, 2 * np.pi, n_clusters, endpoint=False)
    centres = np.column_stack([np.cos(angles), np.sin(angles)]) * 6
    adata.obsm["X_umap"] = centres[cluster_codes] + rng.normal(0, 1.0, size=(n_cells, 2))

    return adata

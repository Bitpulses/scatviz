"""
Tests for utils module
"""

import pytest
import numpy as np
from anndata import AnnData

import scviztk as pys


@pytest.fixture
def adata():
    """Create test AnnData object"""
    return pys.datasets.simulate_data(n_cells=100, n_genes=200, n_clusters=3)


def test_simulate_data():
    """Test simulate_data function"""
    adata = pys.datasets.simulate_data(
        n_cells=50,
        n_genes=100,
        n_clusters=2
    )
    
    assert isinstance(adata, AnnData)
    assert adata.n_obs == 50
    assert adata.n_vars == 100
    assert 'cluster' in adata.obs.columns
    assert 'X_pca' in adata.obsm
    assert 'X_umap' in adata.obsm


def test_load_example_data():
    """Test load_example_data function"""
    try:
        adata = pys.datasets.load_example_data()
    except FileNotFoundError:
        pytest.skip("pancreas_day15.h5ad is not available in this checkout")

    assert isinstance(adata, AnnData)
    assert adata.n_obs > 0
    assert adata.n_vars > 0


def test_subsample_adata(adata):
    """Test subsample_adata function"""
    pys.utils.subsample_adata(adata, n_obs=50)
    
    assert adata.n_obs == 50
    
    # Test with fraction
    adata2 = pys.datasets.simulate_data(n_cells=100, n_genes=50)
    pys.utils.subsample_adata(adata2, fraction=0.5)
    
    assert adata2.n_obs == 50


def test_normalize_counts(adata):
    """Test normalize_counts function"""
    pys.utils.normalize_counts(adata, target_sum=1e4)
    
    # Check that counts are normalized
    counts = np.array(adata.X.sum(axis=1)).flatten()
    assert np.allclose(counts, 1e4, rtol=0.01)


def test_log_transform(adata):
    """Test log_transform function"""
    pys.utils.log_transform(adata, base=2)
    
    # Check that data is transformed
    assert adata.X.min() >= 0  # log1p should give non-negative values


def test_merge_adata():
    """Test merge_adata function"""
    adata1 = pys.datasets.simulate_data(n_cells=50, n_genes=100, n_clusters=2)
    adata2 = pys.datasets.simulate_data(n_cells=50, n_genes=100, n_clusters=2)
    
    merged = pys.utils.merge_adata(
        [adata1, adata2],
        batch_categories=['batch1', 'batch2']
    )
    
    assert merged.n_obs == 100
    assert 'batch' in merged.obs.columns

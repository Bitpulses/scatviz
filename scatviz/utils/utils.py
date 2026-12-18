"""
Common utility functions

This module provides common utility functions for data I/O, manipulation,
and preprocessing.
"""

from pathlib import Path
from typing import Optional, Union, List

import numpy as np
from anndata import AnnData
from scipy.sparse import issparse
import scanpy as sc


def read_10x_mtx(
    path: Union[str, Path],
    var_names: str = 'gene_symbols',
    cache: bool = True,
    **kwargs
) -> AnnData:
    """
    Read 10x Genomics mtx format data.
    
    Parameters:
        path: Path to directory containing mtx files
        var_names: Use 'gene_symbols' or 'gene_ids' as var names
        cache: Whether to cache results
        **kwargs: Additional arguments for scanpy.read_10x_mtx
        
    Returns:
        AnnData object
        
    Examples:
        >>> import scatviz as pys
        >>> adata = pys.utils.read_10x_mtx('path/to/10x/data/')
    """
    return sc.read_10x_mtx(path, var_names=var_names, cache=cache, **kwargs)


def read_h5ad(
    filename: Union[str, Path],
    backed: Optional[str] = None
) -> AnnData:
    """
    Read h5ad format AnnData file.
    
    Parameters:
        filename: Path to h5ad file
        backed: If 'r', load in backed mode
        
    Returns:
        AnnData object
        
    Examples:
        >>> import scatviz as pys
        >>> adata = pys.utils.read_h5ad('data.h5ad')
    """
    return sc.read_h5ad(filename, backed=backed)


def write_h5ad(
    adata: AnnData,
    filename: Union[str, Path],
    compression: Optional[str] = None
) -> None:
    """
    Write AnnData to h5ad file.
    
    Parameters:
        adata: AnnData object to save
        filename: Output filename
        compression: Compression method ('gzip', 'lzf')
        
    Examples:
        >>> import scatviz as pys
        >>> pys.utils.write_h5ad(adata, 'output.h5ad')
    """
    adata.write_h5ad(filename, compression=compression)


def merge_adata(
    adatas: List[AnnData],
    join: str = 'inner',
    batch_key: str = 'batch',
    batch_categories: Optional[List[str]] = None,
    index_unique: str = '-'
) -> AnnData:
    """
    Merge multiple AnnData objects.
    
    Parameters:
        adatas: List of AnnData objects to merge
        join: How to join variables ('inner', 'outer')
        batch_key: Key to add batch information in obs
        batch_categories: Categories for batch labels
        index_unique: Separator for making obs_names unique
        
    Returns:
        Merged AnnData object
        
    Examples:
        >>> import scatviz as pys
        >>> merged = pys.utils.merge_adata([adata1, adata2])
    """
    return sc.concat(
        adatas,
        join=join,
        label=batch_key,
        keys=batch_categories,
        index_unique=index_unique
    )


def subsample_adata(
    adata: AnnData,
    n_obs: Optional[int] = None,
    fraction: Optional[float] = None,
    random_state: int = 0,
    copy: bool = False
) -> Optional[AnnData]:
    """
    Subsample AnnData object.
    
    Parameters:
        adata: AnnData object
        n_obs: Number of observations to keep
        fraction: Fraction of observations to keep (0-1)
        random_state: Random seed
        copy: Whether to return a copy
        
    Returns:
        Subsampled AnnData if copy=True, else None
        
    Examples:
        >>> import scatviz as pys
        >>> # Subsample to 1000 cells
        >>> pys.utils.subsample_adata(adata, n_obs=1000)
    """
    if copy:
        adata = adata.copy()
    
    if n_obs is not None:
        n_obs = min(n_obs, adata.n_obs)
    elif fraction is not None:
        n_obs = int(adata.n_obs * fraction)
    else:
        raise ValueError("Must specify either n_obs or fraction")
    
    np.random.seed(random_state)
    indices = np.random.choice(adata.n_obs, n_obs, replace=False)
    adata._inplace_subset_obs(indices)
    
    if copy:
        return adata
    return None


def get_genes_in_region(
    adata: AnnData,
    chromosome: str,
    start: int,
    end: int,
    gene_id_col: str = 'gene_ids'
) -> List[str]:
    """
    Get genes in a genomic region.
    
    Requires gene annotation in adata.var.
    
    Parameters:
        adata: AnnData object with gene annotation
        chromosome: Chromosome name
        start: Start position
        end: End position
        gene_id_col: Unused; kept for backward compatibility (gene names are
            taken from ``adata.var_names``)

    Raises:
        ValueError: If ``adata.var`` has no chromosome / start / end annotation
            columns (recognized names: chromosome, chr, chr_name, Chromosome,
            start, gene_start, Start, end, gene_stop, gene_end, End)

    Returns:
        List of gene names in the region
    """
    # The annotation columns can be named in several ways; find what is available
    column_candidates = {
        'chromosome': ('chromosome', 'chr', 'chr_name', 'Chromosome'),
        'start': ('start', 'gene_start', 'Start'),
        'end': ('end', 'gene_stop', 'gene_end', 'End'),
    }
    columns = {}
    for key, candidates in column_candidates.items():
        columns[key] = next((c for c in candidates if c in adata.var.columns), None)
    missing = [k for k, v in columns.items() if v is None]
    if missing:
        raise ValueError(
            f"Gene annotation for {missing} not found in adata.var. Expected columns such as "
            f"'chromosome', 'start', 'end'; available columns: {adata.var.columns.tolist()}"
        )

    var = adata.var
    on_chrom = var[columns['chromosome']].astype(str) == str(chromosome)
    overlaps = (var[columns['start']] <= end) & (var[columns['end']] >= start)
    return var.index[on_chrom & overlaps].tolist()


def normalize_counts(
    adata: AnnData,
    target_sum: float = 1e4,
    layer: Optional[str] = None,
    inplace: bool = True
) -> Optional[np.ndarray]:
    """
    Normalize counts per cell.
    
    Parameters:
        adata: AnnData object
        target_sum: Target sum per cell
        layer: Layer to normalize
        inplace: Whether to modify adata inplace
        
    Returns:
        Normalized matrix if inplace=False
        
    Examples:
        >>> import scatviz as pys
        >>> pys.utils.normalize_counts(adata, target_sum=1e4)
    """
    if layer is None:
        X = adata.X
    else:
        X = adata.layers[layer]
    
    if issparse(X):
        counts = np.array(X.sum(axis=1)).flatten()
    else:
        counts = X.sum(axis=1)
    
    # Avoid division by zero
    counts[counts == 0] = 1
    
    # Normalize
    scaling = target_sum / counts
    
    if issparse(X):
        from scipy.sparse import diags
        X_norm = diags(scaling).dot(X)
    else:
        X_norm = X * scaling[:, np.newaxis]
    
    if inplace:
        if layer is None:
            adata.X = X_norm
        else:
            adata.layers[layer] = X_norm
        return None
    else:
        return X_norm


def log_transform(
    adata: AnnData,
    base: Optional[float] = None,
    layer: Optional[str] = None,
    inplace: bool = True
) -> Optional[np.ndarray]:
    """
    Log transform the data.
    
    Parameters:
        adata: AnnData object
        base: Log base (None for natural log)
        layer: Layer to transform
        inplace: Whether to modify adata inplace
        
    Returns:
        Transformed matrix if inplace=False
        
    Examples:
        >>> import scatviz as pys
        >>> pys.utils.log_transform(adata, base=2)
    """
    if layer is None:
        X = adata.X
    else:
        X = adata.layers[layer]
    
    # Log transform
    if base is not None:
        X_log = np.log1p(X) / np.log(base)
    else:
        X_log = np.log1p(X)
    
    if inplace:
        if layer is None:
            adata.X = X_log
        else:
            adata.layers[layer] = X_log
        return None
    else:
        return X_log

"""
Differential gene expression analysis

This module provides a simplified wrapper around scanpy's rank_genes_groups
for identifying differentially expressed genes between groups of cells.
"""

from typing import Iterable, Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from scanpy.get import rank_genes_groups_df
from scanpy.tools import rank_genes_groups


def find_markers(
    adata: AnnData,
    groupby: str,
    mask_var: np.ndarray | str | None = None,
    use_raw: bool | None = None,
    layer: str | None = None,
    groups: Literal['all'] | Iterable[str] = 'all',
    reference: str = 'rest',
    n_genes: int | None = None,
    method: Literal['logreg', 't-test', 'wilcoxon', 't-test_overestim_var'] | None = None,
    corr_method: Literal['benjamini-hochberg', 'bonferroni'] = 'benjamini-hochberg',
    tie_correct: bool = False,
    rankby_abs: bool = False,
    pts: bool = True,
    key_added: str | None = None,
    copy: bool = False,
    pval_cutoff: float | None = None,
    log2fc_min: float | None = None,
    log2fc_max: float | None = None,
    gene_symbols: str | None = None,
    **kwds
) -> pd.DataFrame:
    """
    Find marker genes for groups of cells.
    
    This is a wrapper around scanpy's rank_genes_groups that returns
    the results as a DataFrame via sc.get.rank_genes_groups_df.
    
    Parameters:
        adata: Annotated data matrix.
        groupby: The key of the observations grouping to consider.
        mask_var: Select subset of genes to use in statistical tests.
        use_raw: Use raw attribute of adata if present.
        layer: Key from adata.layers whose value will be used to perform tests on.
        groups: Subset of groups to which comparison shall be restricted,
            or 'all' (default) for all groups.
        reference: If 'rest', compare each group to the union of the rest.
            If a group identifier, compare with respect to this group.
        n_genes: The number of genes that appear in the returned tables.
        method: Statistical test method.
            - 't-test': Student's t-test
            - 't-test_overestim_var': overestimates variance of each group
            - 'wilcoxon': Wilcoxon rank-sum test
            - 'logreg': logistic regression
        corr_method: p-value correction method.
        tie_correct: Use tie correction for 'wilcoxon' scores.
        rankby_abs: Rank genes by the absolute value of the score.
        pts: Compute the fraction of cells expressing the genes.
        key_added: The key in adata.uns information is saved to.
        copy: Whether to copy adata or modify it inplace.
        pval_cutoff: Return only adjusted p-values below the cutoff.
        log2fc_min: Minimum log2 fold change to return.
        log2fc_max: Maximum log2 fold change to return.
        gene_symbols: Column name in .var DataFrame that stores gene symbols.
        **kwds: Are passed to test methods.
        
    Returns:
        DataFrame with marker genes and statistics.
        
    Examples:
        >>> import scatviz as pys
        >>> # Find markers for all clusters
        >>> markers = pys.tl.find_markers(adata, groupby='leiden')
        >>> 
        >>> # Find markers for a specific cluster
        >>> markers = pys.tl.find_markers(adata, groupby='leiden', groups=['Alpha'])
        >>> 
        >>> # Compare two specific clusters
        >>> markers = pys.tl.find_markers(adata, groupby='leiden', groups=['Alpha'], reference='Beta')
        >>> 
        >>> # Filter by p-value and log2fc
        >>> markers = pys.tl.find_markers(adata, groupby='leiden', pval_cutoff=0.05, log2fc_min=0.5)
    """

    _adata = adata.copy() if copy else adata
    # `_adata` was already copied above when copy=True; passing copy again would
    # store the results in a second copy that is thrown away
    rank_genes_groups(
        _adata,
        groupby=groupby,
        mask_var=mask_var,
        use_raw=use_raw,
        layer=layer,
        groups=groups,
        reference=reference,
        n_genes=n_genes,
        method=method,
        corr_method=corr_method,
        tie_correct=tie_correct,
        rankby_abs=rankby_abs,
        pts=pts,
        key_added=key_added,
        **kwds
    )
    res_key = key_added or 'rank_genes_groups'
    result = rank_genes_groups_df(
        _adata,
        group=None,
        key=res_key,
        pval_cutoff=pval_cutoff,
        log2fc_min=log2fc_min,
        log2fc_max=log2fc_max,
        gene_symbols=gene_symbols
    )
    
    return result

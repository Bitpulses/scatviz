"""
Heatmap visualization for gene expression

This module provides functions for creating heatmaps to visualize
gene expression patterns across cell groups.
"""

from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from anndata import AnnData
from matplotlib.colors import Normalize, TwoSlopeNorm

from ._utils import (
    get_group_mean_expression,
    get_obs_values,
    scale_expression,
    save_show_return,
    validate_anndata,
)
from ..config import config


def heatmap(
    adata: AnnData,
    var_names: Union[str, List[str]],
    groupby: Optional[str] = None,
    layer: Optional[str] = None,
    use_raw: bool = False,
    standard_scale: Optional[str] = None,
    swap_axes: bool = False,
    show_gene_labels: bool = True,
    show_group_labels: bool = True,
    cmap: Optional[str] = None,
    dendrogram: bool = False,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    vcenter: Optional[float] = None,
    figsize: Optional[Tuple[float, float]] = None,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create heatmap of gene expression.
    
    This function creates heatmaps showing expression levels of genes
    across cells or cell groups.
    
    Parameters:
        adata: AnnData object
        var_names: Gene name(s) to plot
        groupby: Key in adata.obs to group cells by
        layer: Layer in adata.layers to use
        use_raw: Whether to use adata.raw
        standard_scale: Standardize expression ('var': per gene (column); 'obs' or
            'group': per group (row), the latter only when ``groupby`` is given)
        swap_axes: Whether to swap x and y axes
        show_gene_labels: Whether to show gene names
        show_group_labels: Whether to show group labels
        cmap: Colormap
        dendrogram: Whether to show dendrogram (requires groupby)
        vmin: Minimum value for color scale
        vmax: Maximum value for color scale
        vcenter: Center value for diverging colormap
        figsize: Figure size
        show: Whether to show plot
        save: Filename to save plot
        return_fig: Whether to return figure
        **kwargs: Additional arguments for seaborn.heatmap
        
    Returns:
        Figure if return_fig=True, else None
        
    Examples:
        >>> import scatviz as pys
        >>> 
        >>> # Heatmap of marker genes
        >>> genes = ['CD4', 'CD8A', 'CD19', 'CD14']
        >>> pys.pl.heatmap(adata, genes, groupby='leiden')
    """
    validate_anndata(adata)
    
    # Normalize var_names
    if isinstance(var_names, str):
        var_names = [var_names]
    
    # Check genes exist (against adata.raw when use_raw is set)
    available_genes = adata.raw.var_names if use_raw and adata.raw is not None else adata.var_names
    missing_genes = [g for g in var_names if g not in available_genes]
    if missing_genes:
        raise ValueError(f"Genes not found: {missing_genes}")
    
    # Set default colormap
    if cmap is None:
        cmap = config.color_map
    
    # Get expression data
    if groupby is None:
        # Plot individual cells
        expr_data = get_obs_values(adata, var_names, layer=layer, use_raw=use_raw)
        plot_df = pd.DataFrame(
            expr_data,
            index=adata.obs_names,
            columns=var_names
        )
        
        # Sample cells if too many
        if adata.n_obs > 1000:
            print(f"Too many cells ({adata.n_obs}), sampling to 1000")
            sample_idx = np.random.choice(adata.n_obs, 1000, replace=False)
            plot_df = plot_df.iloc[sample_idx]
    else:
        if groupby not in adata.obs.columns:
            raise ValueError(f"'{groupby}' not found in adata.obs")

        # Calculate mean expression per group
        plot_df = get_group_mean_expression(adata, var_names, groupby, layer=layer, use_raw=use_raw)
    
    # Standardize if requested
    plot_df = scale_expression(plot_df, standard_scale, groupby=groupby)

    # Order the rows by a hierarchical clustering when a dendrogram is requested,
    # so that the dendrogram drawn next to the heatmap matches the row order
    row_linkage = None
    if dendrogram and groupby is not None:
        from scipy.cluster.hierarchy import linkage, leaves_list
        row_linkage = linkage(np.asarray(plot_df, dtype=float), method='average')
        plot_df = plot_df.iloc[leaves_list(row_linkage)]
    
    # Swap axes if requested
    if swap_axes:
        plot_df = plot_df.T
    
    # Handle NaN values
    plot_df = plot_df.fillna(0)
    
    # Set default color scale. With a diverging colormap (vcenter) the limits are
    # left to TwoSlopeNorm, which needs vmin/vmax=None to autoscale them itself
    if vcenter is None:
        if vmin is None:
            vmin = plot_df.values.min()
        if vmax is None:
            vmax = plot_df.values.max()
    
    # Setup figure
    if figsize is None:
        n_rows, n_cols = plot_df.shape
        figsize = (max(n_cols * 0.5, 8), max(n_rows * 0.5, 6))
    
    fig, ax = plt.subplots(figsize=figsize, dpi=config.figure_dpi)
    
    # Handle normalization
    if vcenter is not None:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    
    # Create heatmap
    sns.heatmap(
        plot_df,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        cbar=True,
        xticklabels=show_gene_labels if not swap_axes else show_group_labels,
        yticklabels=show_group_labels if not swap_axes else show_gene_labels,
        ax=ax,
        **kwargs
    )
    
    # Format axes
    ax.set_xlabel('Gene' if not swap_axes else groupby, fontsize=config.fontsize)
    ax.set_ylabel(groupby if not swap_axes else 'Gene', fontsize=config.fontsize)
    ax.tick_params(axis='both', labelsize=config.fontsize - 2)
    
    # Rotate x-axis labels if many genes
    if len(var_names) > 10:
        plt.xticks(rotation=90)
    
    # Add dendrogram if requested (only meaningful when the groups are on the rows)
    if row_linkage is not None and not swap_axes:
        from scipy.cluster.hierarchy import dendrogram as create_dendrogram
        
        # Create dendrogram axes
        dendro_ax = fig.add_axes([0, 0.2, 0.1, 0.6])
        create_dendrogram(
            row_linkage,
            orientation='left',
            ax=dendro_ax,
            color_threshold=0,
            above_threshold_color='black',
            no_labels=True,
        )
        # leaves of a left-oriented dendrogram start at the bottom; the heatmap
        # rows start at the top, so flip the dendrogram to line both up
        dendro_ax.invert_yaxis()
        dendro_ax.set_xticks([])
        dendro_ax.set_yticks([])
        dendro_ax.set_frame_on(False)
    
    return save_show_return(fig, save, show, return_fig)

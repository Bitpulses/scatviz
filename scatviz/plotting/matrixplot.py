"""
Matrix plot for gene expression visualization

This module provides functions for creating matrix plots that show
gene expression as a matrix with color-coded expression levels.
"""

from typing import Optional, Union, List

import matplotlib.pyplot as plt
from anndata import AnnData

from ._utils import (
    get_group_mean_expression,
    scale_expression,
    save_show_return,
    validate_anndata,
)
from ..config import config


def matrixplot(
    adata: AnnData,
    var_names: Union[str, List[str]],
    groupby: str,
    layer: Optional[str] = None,
    use_raw: bool = False,
    standard_scale: Optional[str] = None,
    cmap: Optional[str] = None,
    swap_axes: bool = False,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create matrix plot for gene expression.
    
    Similar to heatmap but with a cleaner, more compact visualization.
    
    Parameters:
        adata: AnnData object
        var_names: Gene name(s) to plot
        groupby: Key in adata.obs to group cells by
        layer: Layer in adata.layers to use
        use_raw: Whether to use adata.raw
        standard_scale: Standardize expression ('var', 'group')
        cmap: Colormap
        swap_axes: Whether to swap axes
        show: Whether to show plot
        save: Filename to save plot
        return_fig: Whether to return figure
        **kwargs: Additional arguments
        
    Returns:
        Figure if return_fig=True, else None
    """
    validate_anndata(adata)
    
    # Normalize var_names
    if isinstance(var_names, str):
        var_names = [var_names]
    
    # Get expression data aggregated by group
    plot_df = get_group_mean_expression(adata, var_names, groupby, layer=layer, use_raw=use_raw)

    # Standardize if requested
    plot_df = scale_expression(plot_df, standard_scale, groupby=groupby)
    
    # Swap axes if requested
    if swap_axes:
        plot_df = plot_df.T
    
    # Set default colormap
    if cmap is None:
        cmap = config.color_map
    
    # Create figure
    n_rows, n_cols = plot_df.shape
    figsize = kwargs.pop('figsize', (max(n_cols * 0.6, 6), max(n_rows * 0.4, 4)))
    
    fig, ax = plt.subplots(figsize=figsize, dpi=config.figure_dpi)
    
    # Plot matrix
    im = ax.imshow(plot_df.values, cmap=cmap, aspect='auto', **kwargs)
    
    # Set ticks (columns hold the genes unless the axes were swapped)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(plot_df.columns, rotation=90)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(plot_df.index)
    ax.set_xlabel(groupby if swap_axes else 'Gene')
    ax.set_ylabel('Gene' if swap_axes else groupby)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label('Expression', fontsize=config.fontsize - 2)
    
    return save_show_return(fig, save, show, return_fig)

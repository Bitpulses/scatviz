"""
Matrix plot for gene expression visualization

This module provides functions for creating matrix plots that show
gene expression as a matrix with color-coded expression levels.
"""

from typing import Optional, Union, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from anndata import AnnData

from ._utils import (
    get_obs_values,
    save_figure,
    validate_anndata,
)
from ..settings import settings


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
    
    # Get expression data
    expr_data = get_obs_values(adata, var_names, layer=layer, use_raw=use_raw)
    expr_df = pd.DataFrame(expr_data, index=adata.obs_names, columns=var_names)
    expr_df[groupby] = adata.obs[groupby].astype(str)
    
    # Aggregate by group
    plot_df = expr_df.groupby(groupby)[var_names].mean()
    
    # Standardize if requested
    if standard_scale == 'var':
        plot_df = (plot_df - plot_df.min()) / (plot_df.max() - plot_df.min())
    elif standard_scale == 'group':
        plot_df = plot_df.sub(plot_df.min(axis=1), axis=0)
        plot_df = plot_df.div(plot_df.max(axis=1) - plot_df.min(axis=1), axis=0)
    
    # Swap axes if requested
    if swap_axes:
        plot_df = plot_df.T
    
    # Set default colormap
    if cmap is None:
        cmap = settings.color_map
    
    # Create figure
    n_rows, n_cols = plot_df.shape
    figsize = kwargs.pop('figsize', (max(n_cols * 0.6, 6), max(n_rows * 0.4, 4)))
    
    fig, ax = plt.subplots(figsize=figsize, dpi=settings.figure_dpi)
    
    # Plot matrix
    im = ax.imshow(plot_df.values, cmap=cmap, aspect='auto', **kwargs)
    
    # Set ticks
    if swap_axes:
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(plot_df.columns, rotation=90)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(plot_df.index)
        ax.set_xlabel(groupby)
        ax.set_ylabel('Gene')
    else:
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(plot_df.columns, rotation=90)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(plot_df.index)
        ax.set_xlabel('Gene')
        ax.set_ylabel(groupby)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label('Expression', fontsize=settings.fontsize - 2)
    
    # Save figure
    if save is not None:
        save_figure(fig, save)
    
    # Show or return
    if return_fig:
        return fig
    elif show:
        plt.tight_layout()
        plt.show()
        return None
    else:
        return fig

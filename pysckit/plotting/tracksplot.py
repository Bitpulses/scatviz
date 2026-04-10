"""
Tracks plot for gene expression visualization

This module provides functions for creating tracks plots that show
gene expression patterns across groups as filled area plots.
"""

from typing import Optional, Union, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData

from ._utils import (
    get_color_palette,
    get_obs_values,
    save_figure,
    set_colors_for_categorical_obs,
    validate_anndata,
)
from ..settings import settings


def tracksplot(
    adata: AnnData,
    var_names: Union[str, List[str]],
    groupby: str,
    layer: Optional[str] = None,
    use_raw: bool = False,
    standard_scale: Optional[str] = None,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create tracks plot for gene expression.
    
    Shows gene expression as filled area plots for each group.
    
    Parameters:
        adata: AnnData object
        var_names: Gene name(s) to plot
        groupby: Key in adata.obs to group cells by
        layer: Layer in adata.layers to use
        use_raw: Whether to use adata.raw
        standard_scale: Standardize expression ('var', 'group')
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
    
    # Set colors
    set_colors_for_categorical_obs(adata, groupby)
    colors = adata.uns[f"{groupby}_colors"]
    
    # Create figure
    n_genes = len(var_names)
    figsize = kwargs.pop('figsize', (8, n_genes * 1.5))
    
    fig, axes = plt.subplots(
        n_genes, 1,
        figsize=figsize,
        dpi=settings.figure_dpi,
        sharex=True
    )
    
    if n_genes == 1:
        axes = [axes]
    
    # Plot each gene
    x = range(len(plot_df))
    
    for idx, gene in enumerate(var_names):
        ax = axes[idx]
        values = plot_df[gene].values
        
        # Fill between
        ax.fill_between(x, 0, values, alpha=0.7, color=colors[idx % len(colors)])
        ax.plot(x, values, color='black', linewidth=0.5)
        
        # Labels
        ax.set_ylabel(gene, fontsize=settings.fontsize - 2)
        ax.set_xlim(-0.5, len(plot_df) - 0.5)
        ax.set_ylim(0, None)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # Set x-axis labels on bottom plot
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(plot_df.index, rotation=90)
    axes[-1].set_xlabel(groupby, fontsize=settings.fontsize)
    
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

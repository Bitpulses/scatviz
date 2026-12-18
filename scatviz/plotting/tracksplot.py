"""
Tracks plot for gene expression visualization

This module provides functions for creating tracks plots that show
gene expression patterns across groups as filled area plots.
"""

from typing import Optional, Union, List

import matplotlib.pyplot as plt
from anndata import AnnData

from ._utils import (
    get_group_mean_expression,
    save_show_return,
    scale_expression,
    set_colors_for_categorical_obs,
    validate_anndata,
)
from ..config import config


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
    
    # Get expression data aggregated by group
    plot_df = get_group_mean_expression(adata, var_names, groupby, layer=layer, use_raw=use_raw)

    # Standardize if requested
    plot_df = scale_expression(plot_df, standard_scale, groupby=groupby)
    
    # Set colors
    set_colors_for_categorical_obs(adata, groupby)
    colors = adata.uns[f"{groupby}_colors"]
    
    # Create figure
    n_genes = len(var_names)
    figsize = kwargs.pop('figsize', (8, n_genes * 1.5))
    
    fig, axes = plt.subplots(
        n_genes, 1,
        figsize=figsize,
        dpi=config.figure_dpi,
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
        ax.set_ylabel(gene, fontsize=config.fontsize - 2)
        ax.set_xlim(-0.5, len(plot_df) - 0.5)
        ax.set_ylim(0, None)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # Set x-axis labels on bottom plot
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(plot_df.index, rotation=90)
    axes[-1].set_xlabel(groupby, fontsize=config.fontsize)
    
    return save_show_return(fig, save, show, return_fig)

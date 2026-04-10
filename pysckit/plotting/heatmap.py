"""
Heatmap visualization for gene expression

This module provides functions for creating heatmaps to visualize
gene expression patterns across cell groups.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from anndata import AnnData
from matplotlib.axes import Axes
from matplotlib.colors import Normalize

from ._utils import (
    format_axes,
    get_color_palette,
    get_obs_values,
    save_figure,
    set_colors_for_categorical_obs,
    setup_axes,
    validate_anndata,
)
from ..settings import settings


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
        standard_scale: Standardize expression ('var', 'obs', 'group')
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
        >>> import pysckit as pys
        >>> 
        >>> # Heatmap of marker genes
        >>> genes = ['CD4', 'CD8A', 'CD19', 'CD14']
        >>> pys.pl.heatmap(adata, genes, groupby='leiden')
    """
    validate_anndata(adata)
    
    # Normalize var_names
    if isinstance(var_names, str):
        var_names = [var_names]
    
    # Check genes exist
    missing_genes = [g for g in var_names if g not in adata.var_names]
    if missing_genes:
        raise ValueError(f"Genes not found: {missing_genes}")
    
    # Set default colormap
    if cmap is None:
        cmap = settings.color_map
    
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
        
        group_labels = None
    else:
        # Aggregate by group
        if groupby not in adata.obs.columns:
            raise ValueError(f"'{groupby}' not found in adata.obs")
        
        expr_data = get_obs_values(adata, var_names, layer=layer, use_raw=use_raw)
        expr_df = pd.DataFrame(
            expr_data,
            index=adata.obs_names,
            columns=var_names
        )
        expr_df[groupby] = adata.obs[groupby].astype(str)
        
        # Calculate mean expression per group
        plot_df = expr_df.groupby(groupby).mean()
        
        group_labels = plot_df.index.tolist()
    
    # Standardize if requested
    if standard_scale == 'var':
        # Standardize per gene (column)
        plot_df = (plot_df - plot_df.min()) / (plot_df.max() - plot_df.min())
    elif standard_scale == 'obs':
        # Standardize per cell (row)
        plot_df = plot_df.sub(plot_df.min(axis=1), axis=0)
        plot_df = plot_df.div(plot_df.max(axis=1) - plot_df.min(axis=1), axis=0)
    elif standard_scale == 'group':
        # Standardize per group
        if groupby is not None:
            plot_df = plot_df.sub(plot_df.min(axis=0), axis=1)
            plot_df = plot_df.div(plot_df.max(axis=0) - plot_df.min(axis=0), axis=1)
    
    # Swap axes if requested
    if swap_axes:
        plot_df = plot_df.T
    
    # Handle NaN values
    plot_df = plot_df.fillna(0)
    
    # Set default color scale
    if vmin is None:
        vmin = plot_df.values.min()
    if vmax is None:
        vmax = plot_df.values.max()
    
    # Setup figure
    if figsize is None:
        n_rows, n_cols = plot_df.shape
        figsize = (max(n_cols * 0.5, 8), max(n_rows * 0.5, 6))
    
    fig, ax = plt.subplots(figsize=figsize, dpi=settings.figure_dpi)
    
    # Handle normalization
    from matplotlib.colors import TwoSlopeNorm
    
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
    ax.set_xlabel('Gene' if not swap_axes else groupby, fontsize=settings.fontsize)
    ax.set_ylabel(groupby if not swap_axes else 'Gene', fontsize=settings.fontsize)
    ax.tick_params(axis='both', labelsize=settings.fontsize - 2)
    
    # Rotate x-axis labels if many genes
    if len(var_names) > 10:
        plt.xticks(rotation=90)
    
    # Add dendrogram if requested
    if dendrogram and groupby is not None:
        # Add dendrogram on the side
        from scipy.cluster.hierarchy import linkage, dendrogram as create_dendrogram
        
        # Calculate linkage
        Z = linkage(plot_df, method='average')
        
        # Create dendrogram axes
        dendro_ax = fig.add_axes([0, 0.2, 0.1, 0.6])
        create_dendrogram(
            plot_df,
            orientation='left',
            ax=dendro_ax,
            color_threshold=0,
            above_threshold_color='black'
        )
        dendro_ax.set_xticks([])
        dendro_ax.set_yticks([])
        dendro_ax.set_frame_on(False)
    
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

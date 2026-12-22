"""
Violin plots for gene expression visualization

This module provides functions for creating violin plots to visualize
gene expression distributions across different cell groups.
"""

from typing import List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PolyCollection
from scipy.sparse import issparse

from ._utils import save_show_return, set_colors_for_categorical_obs


def violin(
    adata: AnnData,
    var_names: Union[str, List[str]],
    groupby: str = "clusters",
    layer: Optional[str] = None,
    use_raw: bool = False,
    ncols: int = 3,
    figsize: Optional[tuple] = None,
    stripplot: bool = False,
    jitter: Union[float, bool] = 0.25,
    add_boxplot: bool = True,
    box_width: float = 0.1,
    box_color: str = "black",
    median_color: str = "white",
    add_bgfill: bool = True,
    bg_alpha: float = 0.15,
    spine_color: str = "black",
    spine_linewidth: float = 1.2,
    rotation: float = 45,
    ylabel: str = "Expression Levels",
    xlabel: str = "",
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    # Normalize var_names
    if isinstance(var_names, str):
        var_names = [var_names]
    
    n_genes = len(var_names)
    
    # Adjust ncols to not exceed n_genes
    ncols = min(ncols, n_genes)
    
    # Check genes exist
    missing_genes = [g for g in var_names if g not in adata.var_names]
    if missing_genes:
        raise ValueError(f"Genes not found in adata.var_names: {missing_genes}")
    
    # Check groupby exists
    if groupby not in adata.obs.columns:
        raise ValueError(f"'{groupby}' not found in adata.obs")
    
    # Check layer and use_raw are mutually exclusive
    if layer is not None and use_raw:
        raise ValueError("Cannot specify both 'layer' and 'use_raw'. Please use only one.")
    
    # Check layer exists
    if layer is not None and layer not in adata.layers:
        raise ValueError(f"Layer '{layer}' not found in adata.layers")
    
    # Check raw exists when use_raw=True
    if use_raw and adata.raw is None:
        raise ValueError("adata.raw is None. Cannot use use_raw=True")
    
    # Calculate grid dimensions
    nrows = (n_genes + ncols - 1) // ncols
    
    # Calculate figure size
    if figsize is None:
        figsize = (4 * ncols, 3 * nrows)
    
    # Create figure
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, layout='constrained')
    if nrows == 1 and ncols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # Generate color palette if not exists (same colors scanpy's own plots would use)
    color_key = f"{groupby}_colors"
    if color_key not in adata.uns:
        try:
            from scanpy.plotting._tools.scatterplots import _set_colors_for_categorical_obs
            _set_colors_for_categorical_obs(adata, groupby)
        except ImportError:  # private scanpy helper was renamed/moved
            set_colors_for_categorical_obs(adata, groupby)
    group_colors = adata.uns[color_key]

    # Get categories
    categories = pd.Categorical(adata.obs[groupby]).categories
    n_categories = len(categories)
    
    # Plot each gene
    for g, ax in zip(var_names, axes):
        # Get expression data grouped by category
        grouped_data = []
        for cat in categories:
            # Select data source based on layer and use_raw
            if layer is not None:
                cat_data = adata[adata.obs[groupby] == cat, g].layers[layer]
            elif use_raw and adata.raw is not None:
                cat_data = adata[adata.obs[groupby] == cat, g].raw.X
            else:
                cat_data = adata[adata.obs[groupby] == cat, g].X
            
            if issparse(cat_data):
                cat_data = cat_data.toarray()
            grouped_data.append(cat_data.flatten())
        
        # 1. Draw violin plot using scanpy
        sc.pl.violin(
            adata, 
            keys=g, 
            stripplot=stripplot, 
            jitter=jitter, 
            groupby=groupby, 
            layer=layer,
            use_raw=use_raw,
            ax=ax, 
            show=False,
            **kwargs
        )
        ax.set_title(g)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_xlabel(xlabel)
        ax.grid(False)
        ax.tick_params(bottom=True, left=True)
        
        # 2. Save original x-axis labels and ticks before adding other elements
        original_xtick_labels = [label.get_text() for label in ax.get_xticklabels()]
        original_xtick_locs = ax.get_xticks()
        
        # 3. Add boxplot
        if add_boxplot:
            positions = list(range(n_categories))
            
            box_plot_parts = ax.boxplot(
                grouped_data,
                positions=positions,
                widths=box_width,
                patch_artist=True,
                boxprops=dict(edgecolor='black'),
                whiskerprops=dict(color='black'),
                capprops=dict(color='black'),
                flierprops=dict(color='black', markersize=1),
                medianprops=dict(color=median_color, linewidth=2)
            )
            
            # Color the boxes
            for patch in box_plot_parts['boxes']:
                patch.set_facecolor(box_color)
                patch.set_alpha(0.7)
        
        # 4. Add gradient background fill
        if add_bgfill:
            pos = np.arange(n_categories)
            x_centers = pos
            
            # Create colormap from group colors
            if n_categories > 1:
                cmap_data = [(i / (n_categories - 1), group_colors[i]) for i in range(n_categories)]
            else:
                cmap_data = [(0.0, group_colors[0]), (1.0, group_colors[0])]
            cmap = LinearSegmentedColormap.from_list('group_cmap', cmap_data, N=256)
            
            y_min, y_max = ax.get_ylim()
            rects = [[[x - 0.5, y_min], [x + 0.5, y_min],
                      [x + 0.5, y_max], [x - 0.5, y_max]] for x in x_centers]
            grad = PolyCollection(rects, cmap=cmap, alpha=bg_alpha, linewidth=0, zorder=0)
            grad.set_array(x_centers)
            ax.add_collection(grad)
        
        # 5. Restore original x-axis ticks and labels
        ax.set_xticks(original_xtick_locs)
        ax.set_xticklabels(
            original_xtick_labels, 
            rotation=rotation, 
            ha='right', 
            va='top', 
            rotation_mode='anchor'
        )
        
        # 6. Set spine colors
        for spine in ax.spines.values():
            spine.set_edgecolor(spine_color)
            spine.set_linewidth(spine_linewidth)
    
    # Remove extra subplots
    for j in range(n_genes, len(axes)):
        fig.delaxes(axes[j])

    return save_show_return(fig, save, show, return_fig, tight_layout=False, tight_bbox=True)


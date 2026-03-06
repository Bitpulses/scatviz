"""
Dimensionality reduction plots (UMAP, t-SNE, PCA)

This module wraps scanpy's plotting functions with enhanced axis styling.
"""

import math
from typing import List, Optional, Tuple, Union
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib.axes import Axes

import scanpy as sc

from ..settings import settings


def _apply_mini_axis_style(
    ax: Axes,
    embedding: np.ndarray,
    basis: str,
    axis_label_fontsize: int = 12,
    spines_line_width: float = 1.2
):
    """
    Apply minimal axis style (only left/bottom spines with custom labels).
    
    This creates a publication-quality axis style where only the left and bottom
    spines are shown, with short axis bars and positioned labels.
    
    Parameters:
        ax: Matplotlib axes
        embedding: 2D array of coordinates (n_cells, 2)
        basis: Basis name (umap, pca, tsne)
        axis_label_fontsize: Font size for axis labels
        spines_line_width: Line width for spines
    """
    
    x_min, x_max = embedding[:, 0].min(), embedding[:, 0].max()
    y_min, y_max = embedding[:, 1].min(), embedding[:, 1].max()
    
    x_spines_length = x_max - x_min
    y_spines_length = y_max - y_min
    
    # Get figure aspect ratio for single subplot
    fig = ax.figure
    # Calculate the actual subplot size
    width, height = fig.get_size_inches()
    
    # Use the subplot's relative position to estimate its actual size
    bbox = ax.get_position()
    subplot_width = width * bbox.width
    subplot_height = height * bbox.height
    fig_size_ratio = subplot_height / subplot_width if subplot_width > subplot_height else subplot_width / subplot_height
    
    # Configure spines
    ax.axis('on')
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Show only left and bottom spines
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Set spine bounds (short axis bars)
    if x_spines_length > y_spines_length:
        ax.spines['bottom'].set_bounds(
            x_min - 0.1 * x_spines_length, 
            x_min + 0.2 * x_spines_length
        )
        ax.spines['left'].set_bounds(
            y_min - 0.1 * (1/fig_size_ratio) * y_spines_length, 
            y_min + 0.2 * (1/fig_size_ratio) * y_spines_length
        )
    else:
        ax.spines['bottom'].set_bounds(
            x_min - 0.1 * (1/fig_size_ratio) * x_spines_length, 
            x_min + 0.2 * (1/fig_size_ratio) * x_spines_length
        )
        ax.spines['left'].set_bounds(
            y_min - 0.1 * y_spines_length, 
            y_min + 0.2 * y_spines_length
        )
    
    # Set spine line width
    ax.spines['left'].set_linewidth(spines_line_width)
    ax.spines['bottom'].set_linewidth(spines_line_width)
    
    # Set axis labels
    basis_name = basis.upper()
    ax.set_xlabel(f'{basis_name}1', loc='left', fontsize=axis_label_fontsize, labelpad=10)
    ax.set_ylabel(f'{basis_name}2', loc='bottom', fontsize=axis_label_fontsize, labelpad=10)
    
    # Set label positions
    ax.xaxis.set_label_coords(0.01, -0.04)
    ax.yaxis.set_label_coords(-0.04, 0.01)
    
    # Set aspect ratio
    ax.set_box_aspect(fig_size_ratio)


def _enhance_legend(
    adata: AnnData,
    ax: Axes,
    color: str,
    legend_fontsize: int = 8,
    legend_markerscale: float = 1.5,
    legend_labelspacing: float = 0.5,
    handletextpad: float = 1.2
):
    """
    Enhance legend to show cell counts for each category.
    """
    # Get cell counts
    counts = adata.obs[color].value_counts(sort=False)
    
    # Get existing legend handles and labels
    handles, labels = ax.get_legend_handles_labels()
    
    if not handles:
        return
    
    # Create new labels with cell counts
    new_labels = []
    for lab in labels:
        if lab in counts:
            new_labels.append(f'{lab} (N={counts[lab]})')
        else:
            new_labels.append(lab)
    
    # Update legend
    ax.legend(
        handles, new_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        markerscale=legend_markerscale,
        fontsize=legend_fontsize,
        handletextpad=handletextpad,
        frameon=False,
        labelspacing=legend_labelspacing
    )


def dimplot(
    adata: AnnData,
    color: Optional[Union[str, List[str]]] = None,
    basis: str = "umap",
    splitby: Optional[str] = None,
    ncol: int = 3,
    figsize: Tuple[float, float] = (5, 4),
    mini_axis: bool = True,
    axis_label_fontsize: int = 12,
    spines_line_width: float = 1.2,
    show_cell_count: bool = True,
    legend_fontsize: int = 8,
    legend_markerscale: float = 1.5,
    legend_labelspacing: float = 0.5,
    handletextpad: float = 1.2,
    save: Optional[str] = None,
    show: bool = True,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Scatter plot in reduced dimensions with minimal axis style.
    
    This function wraps scanpy's plotting functions with an optional 
    publication-quality minimal axis style (only left and bottom spines, custom labels).
    
    Parameters:
        adata: AnnData object
        color: Keys for annotations/genes to color by
        basis: Embedding to plot ('umap', 'pca', 'tsne', or 'X_umap', 'X_pca', etc.)
        splitby: Column name in adata.obs to split plots by (creates multiple subplots)
        ncol: Number of columns when splitby is used (default: 3)
        figsize: Figure size (width, height) for single subplot
        mini_axis: Use minimal axis style (only left/bottom spines)
        axis_label_fontsize: Font size for axis labels (UMAP1, UMAP2)
        spines_line_width: Line width for axis spines
        show_cell_count: Show cell count in legend labels
        legend_fontsize: Font size for legend
        legend_markerscale: Marker scale in legend
        legend_labelspacing: Spacing between legend items
        handletextpad: Padding between legend handle and text
        save: Filename to save plot
        show: Whether to show plot
        return_fig: Whether to return figure object
        ax: Existing axes to plot on (ignored if splitby is specified)
        **kwargs: Additional arguments passed to scanpy plotting functions
        
    Returns:
        Figure object if return_fig=True, else None
        
    Examples:
        >>> import pysckit as pys
        >>> 
        >>> # Plot UMAP with minimal axis style
        >>> pys.pl.dimplot(adata, color='clusters', basis='umap')
        >>> 
        >>> # Plot split by group
        >>> pys.pl.dimplot(adata, color='celltype', basis='umap', splitby='sample')
        >>> 
        >>> # Plot without minimal axis style
        >>> pys.pl.dimplot(adata, color='clusters', basis='umap', mini_axis=False)
    """
    # Normalize basis name
    basis_key = basis.replace('X_', '').lower()
    obsm_key = f'X_{basis_key}' if not basis.startswith('X_') else basis
    
    # Check if embedding exists
    if obsm_key not in adata.obsm:
        raise ValueError(
            f"Embedding '{obsm_key}' not found in adata.obsm. "
            f"Available: {list(adata.obsm.keys())}"
        )
    
    # Get scanpy plotting function
    plot_func = getattr(sc.pl, basis_key, None)
    if plot_func is None:
        raise ValueError(
            f"Unknown basis '{basis_key}'. Must be 'umap', 'pca', 'tsne', or other "
            f"scanpy-supported embedding."
        )
    
    # Check if splitby mode
    if splitby is not None:
        return _dimplot_splitby(
            adata=adata,
            color=color,
            basis=basis_key,
            obsm_key=obsm_key,
            splitby=splitby,
            ncol=ncol,
            figsize=figsize,
            plot_func=plot_func,
            mini_axis=mini_axis,
            axis_label_fontsize=axis_label_fontsize,
            spines_line_width=spines_line_width,
            show_cell_count=show_cell_count,
            legend_fontsize=legend_fontsize,
            legend_markerscale=legend_markerscale,
            legend_labelspacing=legend_labelspacing,
            handletextpad=handletextpad,
            save=save,
            show=show,
            return_fig=return_fig,
            **kwargs
        )
    
    # Single plot mode
    # Create figure or use existing ax
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Call scanpy plotting function
    plot_func(adata, color=color, frameon=True, show=False, ax=ax, **kwargs)
    
    # Apply minimal axis style if requested
    if mini_axis:
        embedding = adata.obsm[obsm_key]
        _apply_mini_axis_style(
            ax, embedding, basis_key,
            axis_label_fontsize=axis_label_fontsize,
            spines_line_width=spines_line_width
        )
    
    # Enhance legend with cell count
    if show_cell_count and color and color in adata.obs.columns:
        _enhance_legend(
            adata, ax, color,
            legend_fontsize=legend_fontsize,
            legend_markerscale=legend_markerscale,
            legend_labelspacing=legend_labelspacing,
            handletextpad=handletextpad
        )
    
    # Save figure
    if save is not None:
        fig.savefig(save, dpi=settings.figure_dpi, bbox_inches='tight')
    
    # Show or return
    if return_fig:
        return fig
    elif show:
        plt.tight_layout()
        plt.show()
        return None
    else:
        return fig


def _dimplot_splitby(
    adata: AnnData,
    color: Optional[str],
    basis: str,
    obsm_key: str,
    splitby: str,
    ncol: int,
    figsize: Tuple[float, float],
    plot_func,
    mini_axis: bool,
    axis_label_fontsize: int,
    spines_line_width: float,
    show_cell_count: bool,
    legend_fontsize: int,
    legend_markerscale: float,
    legend_labelspacing: float,
    handletextpad: float,
    save: Optional[str],
    show: bool,
    return_fig: bool,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Internal function for splitby mode.
    """
    # Check if splitby column exists
    if splitby not in adata.obs.columns:
        raise ValueError(
            f"Column '{splitby}' not found in adata.obs. "
            f"Available: {list(adata.obs.columns)}"
        )
    
    # Get unique groups
    groups = adata.obs[splitby].unique()
    n_sub = len(groups)
    n_cols = min(ncol, n_sub)
    n_rows = math.ceil(n_sub / n_cols)
    
    # Calculate figure size
    width, height = figsize
    fig_width = width * n_cols
    fig_height = height * n_rows
    
    # Create figure
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(fig_width, fig_height),
        constrained_layout=True
    )
    
    # Ensure axes is 1D array
    if n_rows * n_cols > 1:
        axes = axes.flatten()
    else:
        axes = [axes]
    
    # Get global embedding for consistent axis bounds
    global_embedding = adata.obsm[obsm_key]
    
    # Plot each group
    for ax, g in zip(axes, groups):
        # Subset data for this group
        sub_adata = adata[adata.obs[splitby] == g].copy()
        
        # Plot using scanpy
        plot_func(
            sub_adata, color=color,
            frameon=True, show=False, ax=ax,
            **kwargs
        )
        
        # Apply minimal axis style if requested
        if mini_axis:
            _apply_mini_axis_style(
                ax, global_embedding, basis,
                axis_label_fontsize=axis_label_fontsize,
                spines_line_width=spines_line_width
            )
        
        # Enhance legend with cell count for this group
        if show_cell_count and color and color in sub_adata.obs.columns:
            counts = sub_adata.obs[color].value_counts(sort=False)
            handles, labels = ax.get_legend_handles_labels()
            
            if handles:
                new_labels = [f'{lab} (N={counts[lab]})' for lab in labels if lab in counts]
                handles = [h for h, lab in zip(handles, labels) if lab in counts]
                
                ax.legend(
                    handles, new_labels,
                    loc='center left',
                    bbox_to_anchor=(1.02, 0.5),
                    markerscale=legend_markerscale,
                    fontsize=legend_fontsize,
                    handletextpad=handletextpad,
                    frameon=False,
                    labelspacing=legend_labelspacing
                )
        
        # Set subplot title
        ax.set_title(f'{splitby} = {g}')
    
    # Hide extra axes
    for ax in axes[n_sub:]:
        ax.set_visible(False)
    
    # Save figure
    if save is not None:
        fig.savefig(save, dpi=settings.figure_dpi, bbox_inches='tight')
    
    # Show or return
    if return_fig:
        return fig
    elif show:
        plt.show()
        return None
    else:
        return fig

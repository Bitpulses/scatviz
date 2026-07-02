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
    basis: str,
    axis_label_fontsize: int = 12,
    spines_line_width: float = 1.5,
    spine_total_pt: float = 60,
    cross_ratio: float = 0.15,
    show_arrow: bool = True
):
    """
    Apply minimal axis style using physical units (Points, 1/72 inch).
    
    This creates a publication-quality axis style with arrows and labels
    positioned using absolute physical units, unaffected by figure size.
    
    Parameters:
        ax: Matplotlib axes
        embedding: 2D array of coordinates (n_cells, 2) - not used in this implementation
        basis: Basis name (umap, pca, tsne)
        axis_label_fontsize: Font size for axis labels
        spines_line_width: Line width for axis lines
        spine_total_pt: Total axis length in points (default: 60)
        cross_ratio: Position of cross point as fraction of total length (default: 0.2)
    """
    # Hide default spines and ticks
    ax.axis('off')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    
    # Calculate cross point position
    cross_pt = spine_total_pt * cross_ratio
    
    # Origin position in axes fraction
    origin_axes = (-0.01, -0.01)
    if show_arrow:
        arrowstyle = "<-"
    else:
        arrowstyle = '-'
    
    # Draw axes: direction vector, length, is_arrow
    axes_config = [
        ((-1, 0), cross_pt, False),                      # Horizontal left
        ((1, 0), spine_total_pt - cross_pt, True),       # Horizontal right
        ((0, -1), cross_pt, False),                      # Vertical down
        ((0, 1), spine_total_pt - cross_pt, True),       # Vertical up
    ]
    
    for (dx, dy), length, is_arrow in axes_config:
        ax.annotate(
            '', 
            xy=origin_axes, 
            xycoords='axes fraction',
            xytext=(dx * length, dy * length), 
            textcoords='offset points',
            arrowprops=dict(
                arrowstyle=arrowstyle if is_arrow else '-',
                capstyle='projecting',
                color='black',
                lw=spines_line_width,
                shrinkA=0,
                shrinkB=0,
                joinstyle='miter'
            )
        )
    
    # Place labels
    label_offset = cross_pt * 0.05
    for i, (x, y, rot) in enumerate([
        (spine_total_pt + label_offset, -10, 0),
        (-10, spine_total_pt + label_offset, 90)
    ], 1):
        ax.annotate(
            f'X_{basis}{i}', 
            xy=origin_axes, 
            xycoords='axes fraction',
            xytext=(x, y), 
            textcoords='offset points',
            ha='right', 
            va='top', 
            rotation=rot, 
            fontsize=axis_label_fontsize
        )


def _compute_legend_ncol(n_categories: int, legend_ncol: Optional[int] = None) -> int:
    """
    Compute number of columns for legend.

    If ``legend_ncol`` is explicitly specified by the user, that value is used.
    Otherwise, the auto-arrangement logic from ``scanpy.pl.umap()`` is borrowed:
        - n_categories <= 14  -> 1 column
        - n_categories <= 30  -> 2 columns
        - n_categories  > 30  -> 3 columns

    Parameters:
        n_categories: Number of legend entries (categories).
        legend_ncol: User-specified number of columns. If None, auto-compute.

    Returns:
        Number of columns for the legend.
    """
    if legend_ncol is not None:
        return legend_ncol
    if n_categories <= 14:
        return 1
    elif n_categories <= 30:
        return 2
    else:
        return 3


def _enhance_legend(
    adata: AnnData,
    ax: Axes,
    color: str,
    legend_fontsize: int = 8,
    legend_markerscale: float = 1.5,
    legend_labelspacing: float = 0.5,
    handletextpad: float = 1.2,
    legend_ncol: Optional[int] = None
):
    """
    Enhance legend to show cell counts for each category.

    Parameters:
        legend_ncol: Number of columns for the legend. If None, the number of
            columns is auto-computed using scanpy.pl.umap() logic.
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
    
    # Compute number of legend columns (borrow scanpy.pl.umap() logic)
    ncol = _compute_legend_ncol(len(new_labels), legend_ncol)
    
    # Update legend
    ax.legend(
        handles, new_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        markerscale=legend_markerscale,
        fontsize=legend_fontsize,
        handletextpad=handletextpad,
        frameon=False,
        labelspacing=legend_labelspacing,
        ncol=ncol
    )


def dimplot(
    adata: AnnData,
    color: Optional[Union[str, List[str]]] = None,
    basis: str = "umap",
    splitby: Optional[str] = None,
    ncol: int = 3,
    figsize: Tuple[float, float] = (5, 4),
    mini_axis: bool = True,
    show_arrow: bool = True,
    axis_label_fontsize: int = 12,
    spines_line_width: float = 1.5,
    spine_total_pt: float = 60,
    cross_ratio: float = 0.2,
    show_cell_count: bool = True,
    legend_fontsize: int = 8,
    legend_markerscale: float = 1.5,
    legend_labelspacing: float = 0.5,
    handletextpad: float = 1.2,
    legend_ncol: Optional[int] = None,
    frameon: bool = True,
    save: Optional[str] = None,
    show: bool = True,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    cmap: Optional[str] = None,
    palette: Optional[Union[str, List[str], dict]] = None,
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
        spines_line_width: Line width for axis lines
        spine_total_pt: Total axis length in points (default: 60)
        cross_ratio: Position of cross point as fraction of total length (default: 0.2)
        show_cell_count: Show cell count in legend labels
        legend_fontsize: Font size for legend
        legend_markerscale: Marker scale in legend
        legend_labelspacing: Spacing between legend items
        handletextpad: Padding between legend handle and text
        legend_ncol: Number of columns for the legend. If None (default), the
            number of columns is auto-computed using scanpy.pl.umap() logic:
            1 column when n_categories <= 14, 2 columns when n_categories <= 30,
            and 3 columns when n_categories > 30. If a value is specified, it
            takes priority over the auto-computation.
        frameon: Whether to show frame around the plot (passed to scanpy). 
            When False, removes the axis frame/border. Default is True.
        save: Filename to save plot
        show: Whether to show plot
        return_fig: Whether to return figure object
        ax: Existing axes to plot on (ignored if splitby is specified)
        cmap: Colormap for continuous gene expression values (passed to scanpy)
        palette: Color palette for categorical cell type annotations (passed to scanpy)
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
        >>>
        >>> # Plot with custom colormap and palette
        >>> pys.pl.dimplot(adata, color='gene1', basis='umap', cmap='viridis')
        >>> pys.pl.dimplot(adata, color='clusters', basis='umap', palette='Set1')
        >>>
        >>> # Plot without frame border
        >>> pys.pl.dimplot(adata, color='clusters', basis='umap', frameon=False)
    """
    # Extract frameon from kwargs to avoid conflict with explicit parameter
    frameon_value = kwargs.pop('frameon', frameon)
    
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
            splitby=splitby,
            ncol=ncol,
            figsize=figsize,
            plot_func=plot_func,
            mini_axis=mini_axis,
            show_arrow=show_arrow,
            axis_label_fontsize=axis_label_fontsize,
            spines_line_width=spines_line_width,
            spine_total_pt=spine_total_pt,
            cross_ratio=cross_ratio,
            show_cell_count=show_cell_count,
            legend_fontsize=legend_fontsize,
            legend_markerscale=legend_markerscale,
            legend_labelspacing=legend_labelspacing,
            handletextpad=handletextpad,
            legend_ncol=legend_ncol,
            frameon=frameon_value,
            save=save,
            show=show,
            return_fig=return_fig,
            cmap=cmap,
            palette=palette,
            **kwargs
        )
    
    # Check if multi-color mode - use loop to plot each gene separately
    is_multi_color = isinstance(color, list) and len(color) > 1
    
    if is_multi_color:
        # Use loop mode to plot each gene - this gives full control over figsize
        return _dimplot_multi_color(
            adata=adata,
            color=color,
            basis=basis_key,
            ncol=ncol,
            figsize=figsize,
            plot_func=plot_func,
            mini_axis=mini_axis,
            show_arrow=show_arrow,
            axis_label_fontsize=axis_label_fontsize,
            spines_line_width=spines_line_width,
            spine_total_pt=spine_total_pt,
            cross_ratio=cross_ratio,
            show_cell_count=show_cell_count,
            legend_fontsize=legend_fontsize,
            legend_markerscale=legend_markerscale,
            legend_labelspacing=legend_labelspacing,
            handletextpad=handletextpad,
            legend_ncol=legend_ncol,
            frameon=frameon_value,
            save=save,
            show=show,
            return_fig=return_fig,
            cmap=cmap,
            palette=palette,
            **kwargs
        )
    else:
        # Single color mode
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        # Call scanpy plotting function with cmap and palette
        plot_kwargs = {**kwargs}
        if cmap is not None:
            plot_kwargs['cmap'] = cmap
        if palette is not None:
            plot_kwargs['palette'] = palette
        
        plot_func(adata, color=color, frameon=frameon_value, show=False, ax=ax, **plot_kwargs)
        
        # Apply minimal axis style if requested
        if mini_axis:
            _apply_mini_axis_style(
                ax, basis_key,
                axis_label_fontsize=axis_label_fontsize,
                spines_line_width=spines_line_width,
                spine_total_pt=spine_total_pt,
                cross_ratio=cross_ratio,
                show_arrow=show_arrow
            )

        # Enhance legend with cell count (single color only)
        color_str = color if isinstance(color, str) else (color[0] if isinstance(color, list) else None)
        if show_cell_count and color_str and color_str in adata.obs.columns:
            _enhance_legend(
                adata, ax, color,
                legend_fontsize=legend_fontsize,
                legend_markerscale=legend_markerscale,
                legend_labelspacing=legend_labelspacing,
                handletextpad=handletextpad,
                legend_ncol=legend_ncol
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


def _dimplot_multi_color(
    adata: AnnData,
    color: List[str],
    basis: str,
    ncol: int,
    figsize: Tuple[float, float],
    plot_func,
    mini_axis: bool,
    show_arrow: bool,
    axis_label_fontsize: int,
    spines_line_width: float,
    spine_total_pt: float,
    cross_ratio: float,
    show_cell_count: bool,
    legend_fontsize: int,
    legend_markerscale: float,
    legend_labelspacing: float,
    handletextpad: float,
    legend_ncol: Optional[int],
    frameon: bool,
    save: Optional[str],
    show: bool,
    return_fig: bool,
    cmap: Optional[str] = None,
    palette: Optional[Union[str, List[str], dict]] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Internal function for multi-color mode - loops through each color and plots separately.
    This gives full control over figsize for each subplot.
    """
    # Extract frameon from kwargs to avoid conflict with explicit parameter
    frameon_value = kwargs.pop('frameon', frameon)
    
    n_colors = len(color)
    n_cols = min(ncol, n_colors)
    n_rows = math.ceil(n_colors / n_cols)

    # Create figure with specified figsize
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=figsize,
        constrained_layout=True
    )

    # Ensure axes is 1D array
    if n_rows * n_cols > 1:
        axes = axes.flatten()
    else:
        axes = [axes]

    # Plot each color
    for ax, gene in zip(axes, color):
        # Plot using scanpy with cmap and palette
        plot_kwargs = {**kwargs}
        if cmap is not None:
            plot_kwargs['cmap'] = cmap
        if palette is not None:
            plot_kwargs['palette'] = palette
        
        plot_func(
            adata, color=gene,
            frameon=frameon_value, show=False, ax=ax,
            **plot_kwargs
        )

        # Apply minimal axis style if requested
        if mini_axis:
            _apply_mini_axis_style(
                ax, basis,
                axis_label_fontsize=axis_label_fontsize,
                spines_line_width=spines_line_width,
                spine_total_pt=spine_total_pt,
                cross_ratio=cross_ratio,
                show_arrow=show_arrow
            )

        # Enhance legend with cell count
        if show_cell_count and gene in adata.obs.columns:
            counts = adata.obs[gene].value_counts(sort=False)
            handles, labels = ax.get_legend_handles_labels()

            if handles:
                new_labels = [f'{lab} (N={counts[lab]})' for lab in labels if lab in counts]
                handles = [h for h, lab in zip(handles, labels) if lab in counts]

                # Compute number of legend columns (borrow scanpy.pl.umap() logic)
                legend_ncol_computed = _compute_legend_ncol(len(new_labels), legend_ncol)

                ax.legend(
                    handles, new_labels,
                    loc='center left',
                    bbox_to_anchor=(1.02, 0.5),
                    markerscale=legend_markerscale,
                    fontsize=legend_fontsize,
                    handletextpad=handletextpad,
                    frameon=False,
                    labelspacing=legend_labelspacing,
                    ncol=legend_ncol_computed
                )

    # Hide extra axes
    for ax in axes[n_colors:]:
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


def _dimplot_splitby(
    adata: AnnData,
    color: Optional[Union[str, List[str]]],
    basis: str,
    splitby: str,
    ncol: int,
    figsize: Tuple[float, float],
    plot_func,
    mini_axis: bool,
    show_arrow: bool,
    axis_label_fontsize: int,
    spines_line_width: float,
    spine_total_pt: float,
    cross_ratio: float,
    show_cell_count: bool,
    legend_fontsize: int,
    legend_markerscale: float,
    legend_labelspacing: float,
    handletextpad: float,
    legend_ncol: Optional[int],
    frameon: bool,
    save: Optional[str],
    show: bool,
    return_fig: bool,
    cmap: Optional[str] = None,
    palette: Optional[Union[str, List[str], dict]] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Internal function for splitby mode.
    """
    # Extract frameon from kwargs to avoid conflict with explicit parameter
    frameon_value = kwargs.pop('frameon', frameon)
    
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
    
    # Plot each group
    for ax, g in zip(axes, groups):
        # Subset data for this group
        sub_adata = adata[adata.obs[splitby] == g].copy()

        # Plot using scanpy with cmap and palette
        plot_kwargs = {**kwargs}
        if cmap is not None:
            plot_kwargs['cmap'] = cmap
        if palette is not None:
            plot_kwargs['palette'] = palette
        
        plot_func(
            sub_adata, color=color,
            frameon=frameon_value, show=False, ax=ax,
            **plot_kwargs
        )
        
        # Apply minimal axis style if requested
        if mini_axis:
            _apply_mini_axis_style(
                ax, basis,
                axis_label_fontsize=axis_label_fontsize,
                spines_line_width=spines_line_width,
                spine_total_pt=spine_total_pt,
                cross_ratio=cross_ratio,
                show_arrow=show_arrow
            )
        
        # Enhance legend with cell count for this group
        if show_cell_count and color and color in sub_adata.obs.columns:
            counts = sub_adata.obs[color].value_counts(sort=False)
            handles, labels = ax.get_legend_handles_labels()
            
            if handles:
                new_labels = [f'{lab} (N={counts[lab]})' for lab in labels if lab in counts]
                handles = [h for h, lab in zip(handles, labels) if lab in counts]
                
                # Compute number of legend columns (borrow scanpy.pl.umap() logic)
                legend_ncol_computed = _compute_legend_ncol(len(new_labels), legend_ncol)
                
                ax.legend(
                    handles, new_labels,
                    loc='center left',
                    bbox_to_anchor=(1.02, 0.5),
                    markerscale=legend_markerscale,
                    fontsize=legend_fontsize,
                    handletextpad=handletextpad,
                    frameon=False,
                    labelspacing=legend_labelspacing,
                    ncol=legend_ncol_computed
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
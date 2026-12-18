"""
Dimensionality reduction plots (UMAP, t-SNE, PCA)

This module wraps scanpy's plotting functions with enhanced axis styling.
"""

import math
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
from anndata import AnnData
from matplotlib.axes import Axes

import scanpy as sc

from ._utils import save_show_return


def _apply_mini_axis_style(
    ax: Axes,
    basis: str,
    axis_label_fontsize: int = 12,
    spines_line_width: float = 1.5,
    spine_total_pt: float = 60,
    cross_ratio: float = 0.2,
    show_arrow: bool = True
):
    """
    Apply minimal axis style using physical units (Points, 1/72 inch).

    This creates a publication-quality axis style with arrows and labels
    positioned using absolute physical units, unaffected by figure size.

    Parameters:
        ax: Matplotlib axes
        basis: Basis name (umap, pca, tsne)
        axis_label_fontsize: Font size for axis labels
        spines_line_width: Line width for axis lines
        spine_total_pt: Total axis length in points (default: 60)
        cross_ratio: Position of cross point as fraction of total length (default: 0.2)
        show_arrow: Whether to draw arrow heads on the axes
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
    arrowstyle = "<-" if show_arrow else '-'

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


def _set_legend_with_counts(
    ax: Axes,
    counts,
    legend_fontsize: int,
    legend_markerscale: float,
    legend_labelspacing: float,
    handletextpad: float,
    legend_ncol: Optional[int],
    keep_unmatched: bool = False,
):
    """
    Replace the legend labels on ``ax`` by ``label (N=count)``.

    Parameters:
        ax: Axes holding the legend produced by scanpy
        counts: Series mapping category label -> number of cells
        legend_ncol: Number of legend columns. If None, auto-compute
            using scanpy.pl.umap() logic.
        keep_unmatched: Whether to keep legend entries that have no entry in
            ``counts`` (used by the single-color mode)
    """
    handles, labels = ax.get_legend_handles_labels()

    if not handles:
        return

    new_handles, new_labels = [], []
    for handle, lab in zip(handles, labels):
        if lab in counts:
            new_handles.append(handle)
            new_labels.append(f'{lab} (N={counts[lab]})')
        elif keep_unmatched:
            new_handles.append(handle)
            new_labels.append(lab)

    # Compute number of legend columns (borrow scanpy.pl.umap() logic)
    ncol = _compute_legend_ncol(len(new_labels), legend_ncol)

    ax.legend(
        new_handles, new_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        markerscale=legend_markerscale,
        fontsize=legend_fontsize,
        handletextpad=handletextpad,
        frameon=False,
        labelspacing=legend_labelspacing,
        ncol=ncol
    )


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
        adata: AnnData object holding the category counts
        ax: Axes holding the legend produced by scanpy
        color: Key in ``adata.obs`` the legend entries correspond to
        legend_fontsize: Font size for legend
        legend_markerscale: Marker scale in legend
        legend_labelspacing: Spacing between legend items
        handletextpad: Padding between legend handle and text
        legend_ncol: Number of columns for the legend. If None, the number of
            columns is auto-computed using scanpy.pl.umap() logic.
    """
    counts = adata.obs[color].value_counts(sort=False)
    _set_legend_with_counts(
        ax, counts,
        legend_fontsize=legend_fontsize,
        legend_markerscale=legend_markerscale,
        legend_labelspacing=legend_labelspacing,
        handletextpad=handletextpad,
        legend_ncol=legend_ncol,
        keep_unmatched=True,
    )


def _resolve_basis(adata: AnnData, basis: str):
    """
    Normalize the basis name and return ``(basis_key, obsm_key, plot_func)``.

    Raises:
        ValueError: If the embedding is missing from ``adata.obsm`` or scanpy
            has no plotting function for the basis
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
    return basis_key, obsm_key, plot_func


def _plot_kwargs(
    cmap: Optional[str],
    palette,
    kwargs: dict,
) -> dict:
    """Build the keyword arguments forwarded to the scanpy plotting function."""
    plot_kwargs = {**kwargs}
    if cmap is not None:
        plot_kwargs['cmap'] = cmap
    if palette is not None:
        plot_kwargs['palette'] = palette
    return plot_kwargs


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
        ncol: Number of columns when splitby is used or several colors are given (default: 3)
        figsize: Figure size (width, height). Per panel when ``splitby`` is used,
            otherwise the size of the whole figure.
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

    Raises:
        ValueError: If ``splitby`` is combined with several ``color`` keys

    Examples:
        >>> import scatviz as pys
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

    # Normalize basis name and get the matching scanpy plotting function
    basis_key, _, plot_func = _resolve_basis(adata, basis)

    if splitby is not None and isinstance(color, list) and len(color) > 1:
        raise ValueError(
            "splitby only supports a single `color` key; got a list of "
            f"{len(color)} keys. Pass one key instead."
        )

    # Check if splitby mode or multi-color mode (one panel per key)
    if splitby is not None or (isinstance(color, list) and len(color) > 1):
        return _dimplot_grid(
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

    # Single color mode
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    plot_func(
        adata, color=color, frameon=frameon_value, show=False, ax=ax,
        **_plot_kwargs(cmap, palette, kwargs),
    )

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
    color_str = color[0] if isinstance(color, list) else color
    if show_cell_count and isinstance(color_str, str) and color_str in adata.obs.columns:
        _enhance_legend(
            adata, ax, color_str,
            legend_fontsize=legend_fontsize,
            legend_markerscale=legend_markerscale,
            legend_labelspacing=legend_labelspacing,
            handletextpad=handletextpad,
            legend_ncol=legend_ncol
        )

    return save_show_return(fig, save, show, return_fig, tight_layout=True, tight_bbox=True)


def _dimplot_grid(
    adata: AnnData,
    color: Union[str, List[str]],
    basis: str,
    splitby: Optional[str],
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
    Internal function laying out one panel per item in a regular grid.

    Without ``splitby`` every ``color`` key gets its own panel (multi-color
    mode). With ``splitby`` the same ``color`` key is drawn once per group of
    ``adata.obs[splitby]``, each panel on its own subset of the data.
    """
    # Extract frameon from kwargs to avoid conflict with explicit parameter
    frameon_value = kwargs.pop('frameon', frameon)

    if splitby is not None:
        if splitby not in adata.obs.columns:
            raise ValueError(
                f"Column '{splitby}' not found in adata.obs. "
                f"Available: {list(adata.obs.columns)}"
            )
        items = adata.obs[splitby].unique()
    else:
        items = color

    n_items = len(items)
    n_cols = min(ncol, n_items)
    n_rows = math.ceil(n_items / n_cols)

    if splitby is not None:
        # figsize is per panel
        figsize = (figsize[0] * n_cols, figsize[1] * n_rows)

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

    plot_kwargs = _plot_kwargs(cmap, palette, kwargs)

    # Plot each item (a color key, or a splitby group)
    for ax, item in zip(axes, items):
        if splitby is None:
            data, col = adata, item
        else:
            # Subset data for this group
            data = adata[adata.obs[splitby] == item].copy()
            col = color

        plot_func(
            data, color=col,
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

        # Enhance legend with cell count for this panel
        if show_cell_count and isinstance(col, str) and col in data.obs.columns:
            counts = data.obs[col].value_counts(sort=False)
            _set_legend_with_counts(
                ax, counts,
                legend_fontsize=legend_fontsize,
                legend_markerscale=legend_markerscale,
                legend_labelspacing=legend_labelspacing,
                handletextpad=handletextpad,
                legend_ncol=legend_ncol,
            )

        if splitby is not None:
            # Set subplot title
            ax.set_title(f'{splitby} = {item}')

    # Hide extra axes
    for ax in axes[n_items:]:
        ax.set_visible(False)

    return save_show_return(fig, save, show, return_fig, tight_layout=False, tight_bbox=True)

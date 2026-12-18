"""
Cell composition plot for visualization

This module provides functions for creating bar plots to visualize
cell counts or proportions across groups, including flow-stacked bar plots.
"""

from typing import Optional, Union, List

from matplotlib.axes import Axes

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from anndata import AnnData

from ._utils import (
    get_color_palette,
    save_figure,
    set_colors_for_categorical_obs,
    validate_anndata,
)
from ..config import config


# ---------------------------------------------------------------------------
#  Shared helpers
# ---------------------------------------------------------------------------

def _get_text_color(bg_color):
    """Return 'white' or 'black' depending on background luminance."""
    r, g, b, _ = mcolors.to_rgba(bg_color)
    return 'white' if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else 'black'


def _setup_ax(ax: Optional[Axes], figsize, own_fig: bool):
    """Return (fig, ax) pair, creating a new figure only when *ax* is None."""
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize, dpi=config.figure_dpi)
    else:
        fig = ax.figure
    return fig, ax


def _pop_figsize(kwargs: dict, default):
    """Take ``figsize`` out of ``kwargs``; anything left is an unsupported argument."""
    figsize = kwargs.pop('figsize', default)
    if kwargs:
        raise TypeError(
            f"Unsupported keyword argument(s): {sorted(kwargs)}. "
            "Only 'figsize' is accepted as an extra argument."
        )
    return figsize


def _validate_groupby(adata: AnnData, groupby, kind: str) -> tuple:
    """Check that *groupby* is a pair of existing obs columns and return it."""
    if not isinstance(groupby, list) or len(groupby) != 2:
        raise ValueError(f"groupby must be a list of two keys for {kind} plot")
    outer_group, inner_group = groupby
    for key in groupby:
        if key not in adata.obs.columns:
            raise ValueError(f"'{key}' not found in adata.obs")
    return outer_group, inner_group


def _style_ax(ax: Axes, spines_linewidth: float, tick_width: float,
              tick_labelsize: int):
    """Apply common axis styling (spines, ticks, grid)."""
    for spine in ax.spines.values():
        spine.set_linewidth(spines_linewidth)
    ax.tick_params(
        axis='both', which='major',
        width=tick_width, labelsize=tick_labelsize, labelcolor='black',
    )
    ax.grid(False)


def _finish_fig(fig, own_fig: bool, show: bool, save: Optional[str],
                return_fig: bool):
    """Handle save / show / close logic.  Returns Figure or None."""
    if not own_fig:
        return None
    if save is not None:
        save_figure(fig, save)
    if return_fig:
        return fig
    if show:
        plt.tight_layout()
        plt.show()
        return None
    plt.close(fig)
    return None


def _get_categories(adata: AnnData, key: str):
    """Return category list for *key* in adata.obs (categorical or sorted unique)."""
    if hasattr(adata.obs[key], 'cat'):
        return list(adata.obs[key].cat.categories)
    return sorted(adata.obs[key].unique())


def _align_colors(
    adata: AnnData,
    key: str,
    data_columns,
    palette: Optional[Union[str, List[str]]] = None,
) -> List[str]:
    """Return a color list aligned with *data_columns* order.

    Parameters:
        palette: If None, use ``set_colors_for_categorical_obs`` to get colors
            from ``adata.uns``.  If a string (e.g. ``"Set2"``), generate colors
            via ``get_color_palette``.  If a list of color strings, use them
            directly (cycled if fewer than needed).
    """
    n = len(data_columns)

    if palette is not None:
        if isinstance(palette, list):
            return [palette[i % len(palette)] for i in range(n)]
        return get_color_palette(n, palette)

    # --- default: align adata.uns colors ---
    set_colors_for_categorical_obs(adata, key)
    all_colors = list(adata.uns[f"{key}_colors"])
    cat_list = _get_categories(adata, key)

    if len(all_colors) < len(cat_list):
        all_colors = get_color_palette(len(cat_list))

    color_map = dict(zip(cat_list, all_colors))
    return [
        color_map.get(col, all_colors[i % len(all_colors)])
        for i, col in enumerate(data_columns)
    ]


def _prepare_pivot(adata: AnnData, groupby: List[str]):
    """Build pivot table from two groupby keys.  Returns (pivot_df, group_names, categories, data_array)."""
    outer_group, inner_group = groupby
    df = adata.obs.value_counts(groupby).reset_index(name='count')
    pivot_df = df.pivot(
        index=outer_group, columns=inner_group, values='count'
    ).fillna(0)
    return (
        pivot_df,
        pivot_df.index.tolist(),
        pivot_df.columns.tolist(),
        pivot_df.to_numpy().T,
    )


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def cell_composition_plot(
    adata: AnnData,
    groupby: Union[str, List[str]],
    plot_type: str = 'count',
    palette: Optional[Union[str, List[str]]] = None,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    value_labelsize: int = 10,
    smooth: bool = True,
    flow_alpha: float = 0.3,
    spacing: float = 1.2,
    curvature: float = 3.0,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create cell composition plots for cell counts or proportions.
    
    Parameters:
        adata: AnnData object
        groupby: Key(s) in adata.obs to group cells by
            - For 'count' plot: single key or list of two keys
              [outer_group, inner_group] for stacked bars
            - For 'stacked' plot: list of two keys [outer_group, inner_group]
            - For 'flow' plot: list of two keys [outer_group, inner_group]
        plot_type: Type of plot to create
            - 'count': Bar plot of cell counts per group
            - 'stacked': Stacked bar plot showing proportions (no flow lines)
            - 'flow': Flow-stacked bar plot showing proportions with flow lines
        palette: Color palette. If None, use colors from adata.uns; if a string
            (e.g. ``"Set2"``, ``"tab10"``), generate colors from that colormap;
            if a list, use those colors directly (cycled if needed).
        swap_axes: Whether to swap X and Y axes (horizontal bar plot, default: False)
        percentage: Whether to show percentage instead of counts (only for 'count')
        spines_linewidth: Line width for spines (default: 1.5)
        tick_width: Width of tick marks (default: 1.5)
        tick_labelsize: Font size for tick labels (default: 14)
        value_labelsize: Font size for value labels on bars (default: 10)
        smooth: Whether to use smooth flow lines (default: True, only for 'flow')
        flow_alpha: Alpha transparency for flow lines (default: 0.3, only for 'flow')
        spacing: Spacing between bars (default: 1.2, only for 'flow')
        curvature: Curvature of flow lines (default: 3.0, only for 'flow')
        show: Whether to show plot
        save: Filename to save plot
        return_fig: Whether to return figure
        ax: Pre-existing axes for plotting. If provided, the plot will be drawn on
            this axes and `show`, `save`, `return_fig` will be ignored.
        **kwargs: Additional arguments (figsize, etc.)
        
    Returns:
        Figure if return_fig=True, else None
        
    Examples:
        >>> import scatviz as pys
        >>> 
        >>> # Cell count bar plot
        >>> pys.pl.cell_composition_plot(adata, groupby='clusters', plot_type='count')
        >>> 
        >>> # Stacked count bar plot
        >>> pys.pl.cell_composition_plot(adata, groupby=['group', 'clusters'], plot_type='count')
        >>> 
        >>> # With custom palette
        >>> pys.pl.cell_composition_plot(adata, groupby='clusters', plot_type='count', palette='Set2')
        >>> 
        >>> # Stacked proportion plot
        >>> pys.pl.cell_composition_plot(adata, groupby=['group', 'clusters'], plot_type='stacked')
        >>> 
        >>> # Flow-stacked bar plot
        >>> pys.pl.cell_composition_plot(adata, groupby=['group', 'clusters'], plot_type='flow')
    """
    validate_anndata(adata)
    
    if plot_type == 'count':
        if isinstance(groupby, list):
            if len(groupby) != 2:
                raise ValueError(
                    "groupby must be a list of two keys [outer, inner] "
                    "for stacked count plot"
                )
            return _stacked_barplot(
                adata=adata, groupby=groupby, palette=palette,
                percentage=percentage,
                spines_linewidth=spines_linewidth, tick_width=tick_width,
                tick_labelsize=tick_labelsize,
                show=show, save=save, return_fig=return_fig, ax=ax, **kwargs,
            )
        return _cell_count_barplot(
            adata=adata, groupby=groupby, palette=palette,
            swap_axes=swap_axes, percentage=percentage,
            spines_linewidth=spines_linewidth, tick_width=tick_width,
            tick_labelsize=tick_labelsize, value_labelsize=value_labelsize,
            show=show, save=save, return_fig=return_fig, ax=ax, **kwargs,
        )
    elif plot_type == 'stacked':
        return _stacked_proportion_barplot(
            adata=adata, groupby=groupby, palette=palette,
            spines_linewidth=spines_linewidth, tick_width=tick_width,
            tick_labelsize=tick_labelsize,
            show=show, save=save, return_fig=return_fig, ax=ax, **kwargs,
        )
    elif plot_type == 'flow':
        return _flow_stacked_barplot(
            adata=adata, groupby=groupby, palette=palette,
            smooth=smooth, flow_alpha=flow_alpha, spacing=spacing,
            curvature=curvature,
            spines_linewidth=spines_linewidth, tick_width=tick_width,
            tick_labelsize=tick_labelsize,
            show=show, save=save, return_fig=return_fig, ax=ax, **kwargs,
        )
    else:
        raise ValueError(
            f"Unknown plot_type: {plot_type}. Must be 'count', 'stacked', or 'flow'."
        )


# ---------------------------------------------------------------------------
#  Internal plot implementations
# ---------------------------------------------------------------------------

def _cell_count_barplot(
    adata: AnnData,
    groupby: str,
    palette: Optional[Union[str, List[str]]] = None,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    value_labelsize: int = 10,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """Create bar plot for cell counts."""
    if groupby not in adata.obs.columns:
        raise ValueError(f"'{groupby}' not found in adata.obs")
    
    own_fig = ax is None

    cat_order = _get_categories(adata, groupby)
    colors = _align_colors(adata, groupby, cat_order, palette=palette)
    counts = adata.obs[groupby].value_counts().reindex(cat_order).fillna(0)

    total_cells = int(counts.sum())

    if percentage:
        counts = counts / counts.sum() * 100

    if swap_axes:
        figsize = _pop_figsize(kwargs, (7, 6))
        fig, ax = _setup_ax(ax, figsize, own_fig)
        
        y_pos = np.arange(len(counts))
        bars = ax.barh(
            y=counts.index.astype(str), width=counts.values,
            color=colors, edgecolor='black', linewidth=0.5,
        )
        ax.set_ylabel('Sample Names', fontsize=tick_labelsize)
        ax.set_xlabel('Cell Numbers', fontsize=tick_labelsize)
        ax.set_xlim(0, max(counts) * 1.1)
        ax.set_title(f'Cell Count\n(Total N = {total_cells})', fontsize=tick_labelsize)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(counts.index.astype(str))
        
        for bar, clr in zip(bars, colors):
            width = bar.get_width()
            ax.text(
                width - width / 1.5,
                bar.get_y() + bar.get_height() / 2,
                str(int(width)) if not percentage else f'{width:.1f}',
                color=_get_text_color(clr), ha='left', va='center',
                fontsize=value_labelsize,
            )
    else:
        figsize = _pop_figsize(kwargs, (4, 4))
        fig, ax = _setup_ax(ax, figsize, own_fig)
        
        bars = ax.bar(
            x=counts.index.astype(str), height=counts.values,
            color=colors, edgecolor='black', linewidth=0.5,
        )
        ax.set_xlabel('Cell Type', fontsize=tick_labelsize)
        ax.set_ylabel(
            'Percentage (%)' if percentage else 'Cell Count',
            fontsize=tick_labelsize,
        )
        max_count = max(counts)
        ax.set_ylim(0, round(max_count + 0.1 * max_count))
        ax.set_title(
            f"Total Cell Number (N = {total_cells})",
            fontsize=tick_labelsize,
        )
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(
            counts.index.astype(str), rotation=45,
            ha='right', rotation_mode='anchor',
        )
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, height,
                f'{height:.1f}' if percentage else int(height),
                fontsize=value_labelsize, ha='center', va='bottom',
            )
    
    _style_ax(ax, spines_linewidth, tick_width, tick_labelsize)
    return _finish_fig(fig, own_fig, show, save, return_fig)


def _stacked_barplot(
    adata: AnnData,
    groupby: List[str],
    palette: Optional[Union[str, List[str]]] = None,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """Create stacked bar plot for cell counts."""
    outer_group, inner_group = _validate_groupby(adata, groupby, 'stacked count')

    own_fig = ax is None

    crosstab = pd.crosstab(adata.obs[outer_group], adata.obs[inner_group])
    total_cells = int(crosstab.to_numpy().sum())
    if percentage:
        crosstab = crosstab.div(crosstab.sum(axis=1), axis=0) * 100
    
    colors = _align_colors(adata, inner_group, crosstab.columns, palette=palette)
    
    figsize = _pop_figsize(kwargs, (6, 4))
    fig, ax = _setup_ax(ax, figsize, own_fig)
    
    x = range(len(crosstab))
    bottom = np.zeros(len(crosstab))
    
    for i, col in enumerate(crosstab.columns):
        ax.bar(
            x, crosstab[col], bottom=bottom,
            label=str(col), color=colors[i % len(colors)],
            edgecolor='black', linewidth=0.5,
        )
        bottom += crosstab[col].values
    
    ax.set_xlabel(outer_group, fontsize=tick_labelsize)
    ax.set_ylabel(
        'Percentage (%)' if percentage else 'Cell Count',
        fontsize=tick_labelsize,
    )
    ax.set_title(
        f"Total Cell Number (N = {total_cells})",
        fontsize=tick_labelsize,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        crosstab.index.astype(str), rotation=45,
        ha='right', rotation_mode='anchor',
    )
    ax.legend(title=inner_group, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    _style_ax(ax, spines_linewidth, tick_width, tick_labelsize)
    return _finish_fig(fig, own_fig, show, save, return_fig)


def _style_fraction_bars(ax: Axes, spines_linewidth: float, tick_width: float, tick_labelsize: int) -> None:
    """Shared legend / tick styling of the fraction ('stacked' and 'flow') bar plots."""
    ax.legend(
        title='', frameon=False,
        bbox_to_anchor=(1.05, 0.5), loc='center left',
        fontsize=12, handlelength=0.7, handleheight=0.7,
    )
    _style_ax(ax, spines_linewidth, tick_width, tick_labelsize)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')


def _stacked_proportion_barplot(
    adata: AnnData,
    groupby: List[str],
    palette: Optional[Union[str, List[str]]] = None,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """Create stacked bar plot showing proportions across groups (no flow lines)."""
    if not isinstance(groupby, list) or len(groupby) != 2:
        raise ValueError("groupby must be a list of two keys for stacked plot")
    
    own_fig = ax is None
    outer_group, inner_group = _validate_groupby(adata, groupby, 'stacked')

    _, group_names, categories, data_array = _prepare_pivot(adata, groupby)
    colors = _align_colors(adata, inner_group, categories, palette=palette)

    data_perc = data_array / data_array.sum(axis=0) * 100
    n_groups = data_perc.shape[1]
    x = np.arange(n_groups)
    bar_width = 0.6
    bottoms = np.zeros(n_groups)
    
    figsize = _pop_figsize(kwargs, (8, 6))
    fig, ax = _setup_ax(ax, figsize, own_fig)
    
    for i in range(len(categories)):
        ax.bar(
            x, data_perc[i], bar_width, bottom=bottoms,
            color=colors[i], label=categories[i],
            edgecolor='black', linewidth=1.5,
        )
        bottoms += data_perc[i]
    
    ax.set_xticks(x)
    ax.set_xticklabels(group_names)
    ax.set_ylabel('Fractions (%)', fontsize=tick_labelsize)
    ax.set_ylim(0, 105)
    _style_fraction_bars(ax, spines_linewidth, tick_width, tick_labelsize)

    return _finish_fig(fig, own_fig, show, save, return_fig)


def _flow_stacked_barplot(
    adata: AnnData,
    groupby: List[str],
    palette: Optional[Union[str, List[str]]] = None,
    smooth: bool = True,
    flow_alpha: float = 0.3,
    spacing: float = 1.2,
    curvature: float = 6.0,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """Create flow-stacked bar plot showing proportions across groups."""
    if not isinstance(groupby, list) or len(groupby) != 2:
        raise ValueError("groupby must be a list of two keys for flow plot")
    
    own_fig = ax is None
    outer_group, inner_group = _validate_groupby(adata, groupby, 'flow')

    _, group_names, categories, data_array = _prepare_pivot(adata, groupby)
    colors = _align_colors(adata, inner_group, categories, palette=palette)
    
    data_perc = data_array / data_array.sum(axis=0) * 100
    n_cats, n_groups = data_perc.shape
    x = np.arange(n_groups) * spacing
    bar_width = 0.5
    bottoms = np.zeros(n_groups)
    
    figsize = _pop_figsize(kwargs, (10, 6))
    fig, ax = _setup_ax(ax, figsize, own_fig)
    
    for i in range(n_cats):
        y_vals = data_perc[i]
        
        ax.bar(
            x, y_vals, bar_width, bottom=bottoms,
            color=colors[i], label=categories[i],
            edgecolor='black', linewidth=1.5, zorder=3,
        )
        
        for j in range(n_groups - 1):
            x_range = np.linspace(
                x[j] + bar_width / 2, x[j + 1] - bar_width / 2,
                50 if smooth else 2,
            )
            if smooth:
                s = 1 / (1 + np.exp(-curvature * (np.linspace(0, 1, 50) - 0.5)))
                weight = (s - s[0]) / (s[-1] - s[0])
            else:
                weight = np.array([0, 1])
            
            y_bot = bottoms[j] + (bottoms[j + 1] - bottoms[j]) * weight
            y_top = y_bot + y_vals[j] + (y_vals[j + 1] - y_vals[j]) * weight
            
            ax.fill_between(
                x_range, y_bot, y_top,
                color=colors[i], alpha=flow_alpha,
                edgecolor=colors[i], linewidth=1.5, zorder=2,
            )
        
        bottoms += y_vals
    
    ax.set_xticks(x)
    ax.set_xticklabels(group_names)
    ax.set_ylabel('Fractions (%)', fontsize=tick_labelsize)
    ax.set_ylim(-2, 102)
    _style_fraction_bars(ax, spines_linewidth, tick_width, tick_labelsize)

    return _finish_fig(fig, own_fig, show, save, return_fig)


# ---------------------------------------------------------------------------
#  Convenience wrappers
# ---------------------------------------------------------------------------

def barplot(
    adata: AnnData,
    groupby: str,
    palette: Optional[Union[str, List[str]]] = None,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    value_labelsize: int = 10,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """Create bar plot for cell counts (wrapper for cell_composition_plot)."""
    return cell_composition_plot(
        adata=adata, groupby=groupby, plot_type='count',
        palette=palette, swap_axes=swap_axes, percentage=percentage,
        spines_linewidth=spines_linewidth, tick_width=tick_width,
        tick_labelsize=tick_labelsize, value_labelsize=value_labelsize,
        show=show, save=save, return_fig=return_fig, ax=ax, **kwargs,
    )


def stacked_barplot(
    adata: AnnData,
    groupby: List[str],
    palette: Optional[Union[str, List[str]]] = None,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    value_labelsize: int = 10,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """Create stacked bar plot for cell counts (wrapper for cell_composition_plot)."""
    return cell_composition_plot(
        adata=adata, groupby=groupby, plot_type='count',
        palette=palette, swap_axes=swap_axes, percentage=percentage,
        spines_linewidth=spines_linewidth, tick_width=tick_width,
        tick_labelsize=tick_labelsize, value_labelsize=value_labelsize,
        show=show, save=save, return_fig=return_fig, ax=ax, **kwargs,
    )

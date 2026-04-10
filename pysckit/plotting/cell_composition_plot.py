"""
Cell composition plot for visualization

This module provides functions for creating bar plots to visualize
cell counts or proportions across groups, including flow-stacked bar plots.
"""

from typing import Optional, Union, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib.colors import ListedColormap

from ._utils import (
    format_axes,
    get_color_palette,
    save_figure,
    set_colors_for_categorical_obs,
    validate_anndata,
)
from ..settings import settings


def cell_composition_plot(
    adata: AnnData,
    groupby: Union[str, List[str]],
    plot_type: str = 'count',
    color: Optional[str] = None,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    value_labelsize: int = 10,
    smooth: bool = True,
    flow_alpha: float = 0.3,
    spacing: float = 1.2,
    curvature: float = 6.0,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create cell composition plots for cell counts or proportions.
    
    Parameters:
        adata: AnnData object
        groupby: Key(s) in adata.obs to group cells by
            - For 'count' plot: single groupby key
            - For 'stacked' plot: list of two keys [outer_group, inner_group]
            - For 'flow' plot: list of two keys [outer_group, inner_group]
        plot_type: Type of plot to create
            - 'count': Bar plot of cell counts per group
            - 'stacked': Stacked bar plot showing proportions (no flow lines)
            - 'flow': Flow-stacked bar plot showing proportions with flow lines
        color: Optional second grouping variable for stacked bars (only for 'count')
        swap_axes: Whether to swap X and Y axes (horizontal bar plot, default: False)
        percentage: Whether to show percentage instead of counts (only for 'count' with color)
        spines_linewidth: Line width for spines (default: 1.5)
        tick_width: Width of tick marks (default: 1.5)
        tick_labelsize: Font size for tick labels (default: 14)
        value_labelsize: Font size for value labels on bars (default: 10)
        smooth: Whether to use smooth flow lines (default: True, only for 'flow')
        flow_alpha: Alpha transparency for flow lines (default: 0.3, only for 'flow')
        spacing: Spacing between bars (default: 1.2, only for 'flow')
        curvature: Curvature of flow lines (default: 6.0, only for 'flow')
        show: Whether to show plot
        save: Filename to save plot
        return_fig: Whether to return figure
        **kwargs: Additional arguments (figsize, colors, etc.)
        
    Returns:
        Figure if return_fig=True, else None
        
    Examples:
        >>> import pysckit as pys
        >>> 
        >>> # Cell count bar plot
        >>> pys.pl.cell_composition_plot(adata, groupby='clusters', plot_type='count')
        >>> 
        >>> # Horizontal bar plot
        >>> pys.pl.cell_composition_plot(adata, groupby='clusters', plot_type='count', swap_axes=True)
        >>> 
        >>> # Stacked bar plot (no flow lines)
        >>> pys.pl.cell_composition_plot(adata, groupby=['groups', 'clusters'], plot_type='stacked')
        >>> 
        >>> # Flow-stacked bar plot
        >>> pys.pl.cell_composition_plot(adata, groupby=['groups', 'clusters'], plot_type='flow')
    """
    validate_anndata(adata)
    
    if plot_type == 'count':
        if isinstance(groupby, list):
            groupby = groupby[0]
        return _cell_count_barplot(
            adata=adata,
            groupby=groupby,
            color=color,
            swap_axes=swap_axes,
            percentage=percentage,
            spines_linewidth=spines_linewidth,
            tick_width=tick_width,
            tick_labelsize=tick_labelsize,
            value_labelsize=value_labelsize,
            show=show,
            save=save,
            return_fig=return_fig,
            **kwargs
        )
    elif plot_type == 'stacked':
        return _stacked_proportion_barplot(
            adata=adata,
            groupby=groupby,
            spines_linewidth=spines_linewidth,
            tick_width=tick_width,
            tick_labelsize=tick_labelsize,
            show=show,
            save=save,
            return_fig=return_fig,
            **kwargs
        )
    elif plot_type == 'flow':
        return _flow_stacked_barplot(
            adata=adata,
            groupby=groupby,
            smooth=smooth,
            flow_alpha=flow_alpha,
            spacing=spacing,
            curvature=curvature,
            spines_linewidth=spines_linewidth,
            tick_width=tick_width,
            tick_labelsize=tick_labelsize,
            show=show,
            save=save,
            return_fig=return_fig,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}. Must be 'count', 'stacked', or 'flow'.")


def _get_text_color(bg_color):
    """
    Calculate text color based on background luminance.
    
    Parameters:
        bg_color: RGB color tuple (r, g, b) with values 0-1
    
    Returns:
        'white' if background is dark, 'black' if background is light
    """
    luminance = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
    return 'white' if luminance < 0.5 else 'black'


def _cell_count_barplot(
    adata: AnnData,
    groupby: str,
    color: Optional[str] = None,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    value_labelsize: int = 10,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create bar plot for cell counts.
    """
    if groupby not in adata.obs.columns:
        raise ValueError(f"'{groupby}' not found in adata.obs")
    
    if color is None:
        counts = adata.obs[groupby].value_counts().sort_index()
        
        if percentage:
            counts = counts / counts.sum() * 100
        
        set_colors_for_categorical_obs(adata, groupby)
        colors = adata.uns[f"{groupby}_colors"]
        
        if swap_axes:
            figsize = kwargs.pop('figsize', (7, 6))
            fig, ax = plt.subplots(figsize=figsize, dpi=settings.figure_dpi)
            
            y_pos = np.arange(len(counts))
            bars = ax.barh(
                y=counts.index.astype(str),
                width=counts.values,
                color=colors,
                edgecolor='black',
                linewidth=0.5
            )
            
            ax.set_ylabel('Sample Names', fontsize=tick_labelsize)
            ax.set_xlabel('Cell Numbers', fontsize=tick_labelsize)
            
            max_count = max(counts)
            ax.set_xlim(0, max_count * 1.1)
            
            total_cells = sum(adata.obs[groupby].value_counts())
            ax.set_title(f'Cell Count\n(Total N = {int(total_cells)})', fontsize=tick_labelsize)
            
            ax.set_yticks(y_pos)
            ax.set_yticklabels(counts.index.astype(str))
            
            for i, (bar, color) in enumerate(zip(bars, colors)):
                width = bar.get_width()
                if isinstance(color, (list, tuple, np.ndarray)):
                    text_color = _get_text_color(color[:3])
                else:
                    text_color = 'white'
                
                ax.text(
                    width - width / 1.5,
                    bar.get_y() + bar.get_height() / 2,
                    str(int(width)) if not percentage else f'{width:.1f}',
                    color=text_color,
                    ha='left',
                    va='center',
                    fontsize=value_labelsize
                )
            
            for spine in ax.spines.values():
                spine.set_linewidth(spines_linewidth)
            
            ax.tick_params(
                axis='both',
                which='major',
                width=tick_width,
                labelsize=tick_labelsize,
                labelcolor='black'
            )
            
            ax.grid(False)
            
        else:
            figsize = kwargs.pop('figsize', (4, 4))
            fig, ax = plt.subplots(figsize=figsize, dpi=settings.figure_dpi)
            
            bars = ax.bar(
                x=counts.index.astype(str),
                height=counts.values,
                color=colors,
                edgecolor='black',
                linewidth=0.5
            )
            
            ax.set_xlabel('Cell Type', fontsize=tick_labelsize)
            ax.set_ylabel('Percentage (%)' if percentage else 'Cell Count', fontsize=tick_labelsize)
            
            max_count = max(counts)
            ax.set_ylim(0, round(max_count + 0.1 * max_count))
            
            total_cells = sum(adata.obs[groupby].value_counts())
            ax.set_title(f"Total Cell Number (N = {int(total_cells)})", fontsize=tick_labelsize)
            
            ax.set_xticks(range(len(counts)))
            ax.set_xticklabels(
                counts.index.astype(str),
                rotation=45,
                ha='right',
                rotation_mode='anchor'
            )
            
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height,
                    f'{height:.1f}' if percentage else int(height),
                    fontsize=value_labelsize,
                    ha='center',
                    va='bottom'
                )
            
            for spine in ax.spines.values():
                spine.set_linewidth(spines_linewidth)
            
            ax.tick_params(
                axis='both',
                which='major',
                width=tick_width,
                labelsize=tick_labelsize,
                labelcolor='black'
            )
            
            ax.grid(False)
        
    else:
        return _stacked_barplot(
            adata=adata,
            groupby=groupby,
            color=color,
            swap_axes=swap_axes,
            percentage=percentage,
            spines_linewidth=spines_linewidth,
            tick_width=tick_width,
            tick_labelsize=tick_labelsize,
            value_labelsize=value_labelsize,
            show=show,
            save=save,
            return_fig=return_fig,
            **kwargs
        )
    
    if save is not None:
        save_figure(fig, save)
    
    if return_fig:
        return fig
    elif show:
        plt.tight_layout()
        plt.show()
        return None
    else:
        return fig


def _stacked_barplot(
    adata: AnnData,
    groupby: str,
    color: str,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    value_labelsize: int = 10,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create stacked bar plot for cell counts.
    """
    if groupby not in adata.obs.columns:
        raise ValueError(f"'{groupby}' not found in adata.obs")
    if color not in adata.obs.columns:
        raise ValueError(f"'{color}' not found in adata.obs")
    
    crosstab = pd.crosstab(adata.obs[groupby], adata.obs[color])
    
    if percentage:
        crosstab = crosstab.div(crosstab.sum(axis=1), axis=0) * 100
    
    set_colors_for_categorical_obs(adata, color)
    colors = adata.uns[f"{color}_colors"]
    
    figsize = kwargs.pop('figsize', (6, 4))
    fig, ax = plt.subplots(figsize=figsize, dpi=settings.figure_dpi)
    
    x = range(len(crosstab))
    bottom = np.zeros(len(crosstab))
    
    for i, col in enumerate(crosstab.columns):
        ax.bar(
            x,
            crosstab[col],
            bottom=bottom,
            label=str(col),
            color=colors[i % len(colors)],
            edgecolor='black',
            linewidth=0.5
        )
        bottom += crosstab[col].values
    
    ax.set_xlabel(groupby, fontsize=tick_labelsize)
    ax.set_ylabel('Percentage (%)' if percentage else 'Cell Count', fontsize=tick_labelsize)
    
    total_cells = crosstab.sum().sum()
    ax.set_title(f"Total Cell Number (N = {int(total_cells)})", fontsize=tick_labelsize)
    
    ax.set_xticks(x)
    ax.set_xticklabels(
        crosstab.index.astype(str),
        rotation=45,
        ha='right',
        rotation_mode='anchor'
    )
    
    ax.legend(title=color, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    for spine in ax.spines.values():
        spine.set_linewidth(spines_linewidth)
    
    ax.tick_params(
        axis='both',
        which='major',
        width=tick_width,
        labelsize=tick_labelsize,
        labelcolor='black'
    )
    
    ax.grid(False)
    
    if save is not None:
        save_figure(fig, save)
    
    if return_fig:
        return fig
    elif show:
        plt.tight_layout()
        plt.show()
        return None
    else:
        return fig


def _stacked_proportion_barplot(
    adata: AnnData,
    groupby: List[str],
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create stacked bar plot showing proportions across groups (no flow lines).
    """
    if not isinstance(groupby, list) or len(groupby) != 2:
        raise ValueError("groupby must be a list of two keys for stacked plot")
    
    outer_group, inner_group = groupby
    
    if outer_group not in adata.obs.columns:
        raise ValueError(f"'{outer_group}' not found in adata.obs")
    if inner_group not in adata.obs.columns:
        raise ValueError(f"'{inner_group}' not found in adata.obs")
    
    df = adata.obs.value_counts(groupby).reset_index(name='count')
    
    pivot_df = df.pivot(index=outer_group, columns=inner_group, values='count').fillna(0)
    
    group_names = pivot_df.index.tolist()
    categories = pivot_df.columns.tolist()
    data_array = pivot_df.to_numpy().T
    
    set_colors_for_categorical_obs(adata, inner_group)
    colors = adata.uns[f"{inner_group}_colors"]
    
    if len(colors) < len(categories):
        colors = plt.cm.get_cmap('tab20')(np.linspace(0, 1, len(categories)))
    
    data_perc = data_array / data_array.sum(axis=0) * 100
    n_groups = data_perc.shape[1]
    x = np.arange(n_groups)
    bar_width = 0.6
    bottoms = np.zeros(n_groups)
    
    figsize = kwargs.pop('figsize', (8, 6))
    fig, ax = plt.subplots(figsize=figsize, dpi=settings.figure_dpi)
    
    for i in range(len(categories)):
        y_vals = data_perc[i]
        
        ax.bar(
            x, y_vals, bar_width,
            bottom=bottoms,
            color=colors[i],
            label=categories[i],
            edgecolor='black',
            linewidth=1.5
        )
        
        bottoms += y_vals
    
    ax.set_xticks(x)
    ax.set_xticklabels(group_names)
    ax.set_ylabel('Fractions (%)', fontsize=tick_labelsize)
    ax.set_ylim(0, 105)
    
    for spine in ax.spines.values():
        spine.set_linewidth(spines_linewidth)
    
    ax.legend(
        title='',
        frameon=False,
        bbox_to_anchor=(1.05, 0.5),
        loc='center left',
        fontsize=12,
        handlelength=1.5,
        handleheight=1.5
    )
    ax.grid(False)
    
    ax.tick_params(
        axis='both',
        which='major',
        width=tick_width,
        labelsize=tick_labelsize,
        labelcolor='black'
    )
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    if save is not None:
        save_figure(fig, save)
    
    if return_fig:
        return fig
    elif show:
        plt.tight_layout()
        plt.show()
        return None
    else:
        return fig


def _flow_stacked_barplot(
    adata: AnnData,
    groupby: List[str],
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
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create flow-stacked bar plot showing proportions across groups.
    """
    if not isinstance(groupby, list) or len(groupby) != 2:
        raise ValueError("groupby must be a list of two keys for flow plot")
    
    outer_group, inner_group = groupby
    
    if outer_group not in adata.obs.columns:
        raise ValueError(f"'{outer_group}' not found in adata.obs")
    if inner_group not in adata.obs.columns:
        raise ValueError(f"'{inner_group}' not found in adata.obs")
    
    df = adata.obs.value_counts(groupby).reset_index(name='count')
    
    pivot_df = df.pivot(index=outer_group, columns=inner_group, values='count').fillna(0)
    
    group_names = pivot_df.index.tolist()
    categories = pivot_df.columns.tolist()
    data_array = pivot_df.to_numpy().T
    
    set_colors_for_categorical_obs(adata, inner_group)
    colors = adata.uns[f"{inner_group}_colors"]
    
    if len(colors) < len(categories):
        colors = plt.cm.get_cmap('tab20')(np.linspace(0, 1, len(categories)))
    
    data_perc = data_array / data_array.sum(axis=0) * 100
    n_cats, n_groups = data_perc.shape
    x = np.arange(n_groups) * spacing
    bar_width = 0.5
    bottoms = np.zeros(n_groups)
    
    figsize = kwargs.pop('figsize', (10, 6))
    fig, ax = plt.subplots(figsize=figsize, dpi=settings.figure_dpi)
    
    for i in range(n_cats):
        y_vals = data_perc[i]
        
        ax.bar(
            x, y_vals, bar_width,
            bottom=bottoms,
            color=colors[i],
            label=categories[i],
            edgecolor='black',
            linewidth=1.5,
            zorder=3
        )
        
        for j in range(n_groups - 1):
            x_range = np.linspace(x[j] + bar_width/2, x[j+1] - bar_width/2, 50 if smooth else 2)
            
            if smooth:
                s = 1 / (1 + np.exp(-curvature * (np.linspace(0, 1, 50) - 0.5)))
                weight = (s - s[0]) / (s[-1] - s[0])
            else:
                weight = np.array([0, 1])
            
            y_bot = bottoms[j] + (bottoms[j+1] - bottoms[j]) * weight
            y_top = y_bot + y_vals[j] + (y_vals[j+1] - y_vals[j]) * weight
            
            ax.fill_between(
                x_range, y_bot, y_top,
                color=colors[i],
                alpha=flow_alpha,
                edgecolor=colors[i],
                linewidth=1.5,
                zorder=2
            )
        
        bottoms += y_vals
    
    ax.set_xticks(x)
    ax.set_xticklabels(group_names)
    ax.set_ylabel('Fractions (%)', fontsize=tick_labelsize)
    ax.set_ylim(-2, 102)
    
    for spine in ax.spines.values():
        spine.set_linewidth(spines_linewidth)
    
    ax.legend(
        title='',
        frameon=False,
        bbox_to_anchor=(1.05, 0.5),
        loc='center left',
        fontsize=12,
        handlelength=1.5,
        handleheight=1.5
    )
    ax.grid(False)
    
    ax.tick_params(
        axis='both',
        which='major',
        width=tick_width,
        labelsize=tick_labelsize,
        labelcolor='black'
    )
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    if save is not None:
        save_figure(fig, save)
    
    if return_fig:
        return fig
    elif show:
        plt.tight_layout()
        plt.show()
        return None
    else:
        return fig


def barplot(
    adata: AnnData,
    groupby: str,
    color: Optional[str] = None,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    value_labelsize: int = 10,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create bar plot for cell counts (wrapper for cell_composition_plot).
    
    This is a convenience wrapper for cell_composition_plot with plot_type='count'.
    """
    return cell_composition_plot(
        adata=adata,
        groupby=groupby,
        plot_type='count',
        color=color,
        swap_axes=swap_axes,
        percentage=percentage,
        spines_linewidth=spines_linewidth,
        tick_width=tick_width,
        tick_labelsize=tick_labelsize,
        value_labelsize=value_labelsize,
        show=show,
        save=save,
        return_fig=return_fig,
        **kwargs
    )


def stacked_barplot(
    adata: AnnData,
    groupby: str,
    color: str,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_linewidth: float = 1.5,
    tick_width: float = 1.5,
    tick_labelsize: int = 14,
    value_labelsize: int = 10,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create stacked bar plot for cell counts (wrapper for cell_composition_plot).
    
    This is a convenience wrapper for cell_composition_plot with plot_type='count' and color parameter.
    """
    return cell_composition_plot(
        adata=adata,
        groupby=groupby,
        plot_type='count',
        color=color,
        swap_axes=swap_axes,
        percentage=percentage,
        spines_linewidth=spines_linewidth,
        tick_width=tick_width,
        tick_labelsize=tick_labelsize,
        value_labelsize=value_labelsize,
        show=show,
        save=save,
        return_fig=return_fig,
        **kwargs
    )

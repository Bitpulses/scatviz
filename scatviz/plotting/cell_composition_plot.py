"""Cell composition bar plots and flow-stacked proportion plots."""

from typing import List, Optional, Tuple, Union

from anndata import AnnData
from matplotlib.axes import Axes
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import config
from ._utils import (
    get_color_palette,
    save_figure,
    set_colors_for_categorical_obs,
    validate_anndata,
)


def _text_color(bg_color) -> str:
    r, g, b, _ = mcolors.to_rgba(bg_color)
    return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.5 else "black"


def _init_fig_ax(
    ax: Optional[Axes],
    kwargs: dict,
    default_figsize: Tuple[float, float],
) -> Tuple[plt.Figure, Axes, bool]:
    figsize = kwargs.pop("figsize", default_figsize)
    if kwargs:
        raise TypeError(
            f"Unsupported keyword argument(s): {sorted(kwargs)}. "
            "Only 'figsize' is accepted as an extra argument."
        )
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize, dpi=config.figure_dpi)
    else:
        fig = ax.figure
    return fig, ax, own_fig


def _finalize(
    fig: plt.Figure,
    own_fig: bool,
    show: bool,
    save: Optional[str],
    return_fig: bool,
) -> Optional[plt.Figure]:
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


def _style_axis(ax: Axes, spines_lw: float, tick_w: float, tick_fs: int) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(spines_lw)
    ax.tick_params(axis="both", which="major", width=tick_w, labelsize=tick_fs, labelcolor="black")
    ax.grid(False)


def _categories(adata: AnnData, key: str) -> list:
    s = adata.obs[key]
    return list(s.cat.categories) if hasattr(s, "cat") else sorted(s.unique())


def _colors_for(
    adata: AnnData,
    key: str,
    columns,
    palette: Optional[Union[str, List[str]]] = None,
) -> List[str]:
    n = len(columns)
    if isinstance(palette, list):
        return [palette[i % len(palette)] for i in range(n)]
    if isinstance(palette, str):
        return get_color_palette(n, palette)

    set_colors_for_categorical_obs(adata, key)
    cats = _categories(adata, key)
    pool = list(adata.uns[f"{key}_colors"])
    if len(pool) < len(cats):
        pool = get_color_palette(len(cats))
    mapping = dict(zip(cats, pool))
    return [mapping.get(col, pool[i % len(pool)]) for i, col in enumerate(columns)]


def _pair_groups(adata: AnnData, groupby, kind: str) -> Tuple[str, str]:
    if not isinstance(groupby, list) or len(groupby) != 2:
        raise ValueError(f"groupby must be a list of two keys for {kind} plot")
    for k in groupby:
        if k not in adata.obs.columns:
            raise ValueError(f"'{k}' not found in adata.obs")
    return groupby[0], groupby[1]


def _proportion_matrix(
    adata: AnnData,
    groupby: List[str],
    palette: Optional[Union[str, List[str]]],
) -> Tuple[List[str], list, np.ndarray, List[str]]:
    outer, inner = _pair_groups(adata, groupby, groupby[0])
    counts = adata.obs.value_counts(groupby).reset_index(name="count")
    pivot = counts.pivot(index=outer, columns=inner, values="count").fillna(0)
    arr = pivot.to_numpy().T
    perc = arr / arr.sum(axis=0) * 100
    cols = _colors_for(adata, inner, pivot.columns, palette=palette)
    return pivot.index.tolist(), pivot.columns.tolist(), perc, cols


def cell_composition_plot(
    adata: AnnData,
    groupby: Union[str, List[str]],
    plot_type: str = "count",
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
    **kwargs,
) -> Optional[plt.Figure]:
    """Create cell composition bar plots ('count', 'stacked', or 'flow')."""
    validate_anndata(adata)
    style = dict(spines_lw=spines_linewidth, tick_w=tick_width, tick_fs=tick_labelsize)
    io = dict(show=show, save=save, return_fig=return_fig, ax=ax)

    if plot_type == "count":
        if isinstance(groupby, list):
            if len(groupby) != 2:
                raise ValueError("groupby must be a list of two keys [outer, inner] for stacked count plot")
            return _stacked_count_plot(adata, groupby, palette=palette, percentage=percentage, **style, **io, **kwargs)
        return _single_count_plot(
            adata, groupby, palette=palette, swap_axes=swap_axes, percentage=percentage,
            val_fs=value_labelsize, **style, **io, **kwargs,
        )
    if plot_type == "stacked":
        return _proportion_plot(adata, groupby, palette=palette, flow=False, **style, **io, **kwargs)
    if plot_type == "flow":
        return _proportion_plot(
            adata, groupby, palette=palette, flow=True, smooth=smooth,
            flow_alpha=flow_alpha, spacing=spacing, curvature=curvature, **style, **io, **kwargs,
        )
    raise ValueError(f"Unknown plot_type: {plot_type}. Must be 'count', 'stacked', or 'flow'.")


def _single_count_plot(
    adata: AnnData,
    groupby: str,
    palette: Optional[Union[str, List[str]]] = None,
    swap_axes: bool = False,
    percentage: bool = False,
    spines_lw: float = 1.5,
    tick_w: float = 1.5,
    tick_fs: int = 14,
    val_fs: int = 10,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs,
) -> Optional[plt.Figure]:
    if groupby not in adata.obs.columns:
        raise ValueError(f"'{groupby}' not found in adata.obs")

    cats = _categories(adata, groupby)
    colors = _colors_for(adata, groupby, cats, palette=palette)
    counts = adata.obs[groupby].value_counts().reindex(cats).fillna(0)
    total_cells = int(counts.sum())
    vals = counts / counts.sum() * 100 if percentage else counts
    labels = counts.index.astype(str)

    fig, ax, own_fig = _init_fig_ax(ax, kwargs, (7, 6) if swap_axes else (4, 4))

    if swap_axes:
        bars = ax.barh(y=labels, width=vals.values, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_ylabel("Sample Names", fontsize=tick_fs)
        ax.set_xlabel("Cell Numbers", fontsize=tick_fs)
        ax.set_xlim(0, max(vals) * 1.1)
        ax.set_title(f"Cell Count\n(Total N = {total_cells})", fontsize=tick_fs)
        ax.set_yticks(np.arange(len(vals)))
        ax.set_yticklabels(labels)
        for bar, clr in zip(bars, colors):
            w = bar.get_width()
            ax.text(
                w - w / 1.5, bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}" if percentage else str(int(w)),
                color=_text_color(clr), ha="left", va="center", fontsize=val_fs,
            )
    else:
        bars = ax.bar(x=labels, height=vals.values, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xlabel("Cell Type", fontsize=tick_fs)
        ax.set_ylabel("Percentage (%)" if percentage else "Cell Count", fontsize=tick_fs)
        hi = max(vals)
        ax.set_ylim(0, round(hi + 0.1 * hi))
        ax.set_title(f"Total Cell Number (N = {total_cells})", fontsize=tick_fs)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h,
                f"{h:.1f}" if percentage else str(int(h)),
                fontsize=val_fs, ha="center", va="bottom",
            )

    _style_axis(ax, spines_lw, tick_w, tick_fs)
    return _finalize(fig, own_fig, show, save, return_fig)


def _stacked_count_plot(
    adata: AnnData,
    groupby: List[str],
    palette: Optional[Union[str, List[str]]] = None,
    percentage: bool = False,
    spines_lw: float = 1.5,
    tick_w: float = 1.5,
    tick_fs: int = 14,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs,
) -> Optional[plt.Figure]:
    outer, inner = _pair_groups(adata, groupby, "stacked count")
    ct = pd.crosstab(adata.obs[outer], adata.obs[inner])
    total_cells = int(ct.to_numpy().sum())
    if percentage:
        ct = ct.div(ct.sum(axis=1), axis=0) * 100

    colors = _colors_for(adata, inner, ct.columns, palette=palette)
    fig, ax, own_fig = _init_fig_ax(ax, kwargs, (6, 4))

    x = range(len(ct))
    bottom = np.zeros(len(ct))
    for i, col in enumerate(ct.columns):
        ax.bar(x, ct[col], bottom=bottom, label=str(col), color=colors[i % len(colors)], edgecolor="black", linewidth=0.5)
        bottom += ct[col].values

    ax.set_xlabel(outer, fontsize=tick_fs)
    ax.set_ylabel("Percentage (%)" if percentage else "Cell Count", fontsize=tick_fs)
    ax.set_title(f"Total Cell Number (N = {total_cells})", fontsize=tick_fs)
    ax.set_xticks(x)
    ax.set_xticklabels(ct.index.astype(str), rotation=45, ha="right", rotation_mode="anchor")
    ax.legend(title=inner, bbox_to_anchor=(1.05, 1), loc="upper left")

    _style_axis(ax, spines_lw, tick_w, tick_fs)
    return _finalize(fig, own_fig, show, save, return_fig)


def _proportion_plot(
    adata: AnnData,
    groupby: List[str],
    palette: Optional[Union[str, List[str]]] = None,
    flow: bool = False,
    smooth: bool = True,
    flow_alpha: float = 0.3,
    spacing: float = 1.2,
    curvature: float = 6.0,
    spines_lw: float = 1.5,
    tick_w: float = 1.5,
    tick_fs: int = 14,
    show: bool = True,
    save: Optional[str] = None,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs,
) -> Optional[plt.Figure]:
    _pair_groups(adata, groupby, "flow" if flow else "stacked")
    group_names, cats, perc, colors = _proportion_matrix(adata, groupby, palette)
    n_cats, n_groups = perc.shape
    bar_w = 0.5 if flow else 0.6
    x = np.arange(n_groups) * (spacing if flow else 1.0)
    bottoms = np.zeros(n_groups)

    fig, ax, own_fig = _init_fig_ax(ax, kwargs, (10, 6) if flow else (8, 6))

    if flow and smooth:
        t = np.linspace(0, 1, 50)
        s = 1 / (1 + np.exp(-curvature * (t - 0.5)))
        smooth_w = (s - s[0]) / (s[-1] - s[0])
    else:
        smooth_w = None

    for i in range(n_cats):
        y = perc[i]
        ax.bar(x, y, width=bar_w, bottom=bottoms, color=colors[i], label=cats[i], edgecolor="black", linewidth=1.5, zorder=3)
        if flow:
            for j in range(n_groups - 1):
                xr = np.linspace(x[j] + bar_w / 2, x[j + 1] - bar_w / 2, 50 if smooth else 2)
                w = smooth_w if smooth else np.array([0.0, 1.0])
                yb = bottoms[j] + (bottoms[j + 1] - bottoms[j]) * w
                yt = yb + y[j] + (y[j + 1] - y[j]) * w
                ax.fill_between(xr, yb, yt, color=colors[i], alpha=flow_alpha, edgecolor=colors[i], linewidth=1.5, zorder=2)
        bottoms += y

    ax.set_xticks(x)
    ax.set_xticklabels(group_names)
    ax.set_ylabel("Fractions (%)", fontsize=tick_fs)
    ax.set_ylim(-2, 102) if flow else ax.set_ylim(0, 105)
    ax.legend(title="", frameon=False, bbox_to_anchor=(1.05, 0.5), loc="center left", fontsize=12, handlelength=0.7, handleheight=0.7)
    _style_axis(ax, spines_lw, tick_w, tick_fs)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    return _finalize(fig, own_fig, show, save, return_fig)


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
    **kwargs,
) -> Optional[plt.Figure]:
    return cell_composition_plot(
        adata=adata, groupby=groupby, plot_type="count", palette=palette,
        swap_axes=swap_axes, percentage=percentage, spines_linewidth=spines_linewidth,
        tick_width=tick_width, tick_labelsize=tick_labelsize, value_labelsize=value_labelsize,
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
    **kwargs,
) -> Optional[plt.Figure]:
    return cell_composition_plot(
        adata=adata, groupby=groupby, plot_type="count", palette=palette,
        swap_axes=swap_axes, percentage=percentage, spines_linewidth=spines_linewidth,
        tick_width=tick_width, tick_labelsize=tick_labelsize, value_labelsize=value_labelsize,
        show=show, save=save, return_fig=return_fig, ax=ax, **kwargs,
    )
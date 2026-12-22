"""Internal utilities for plotting functions."""

import math
from pathlib import Path
from typing import List, Optional, Tuple, Union

from anndata import AnnData
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.colors import rgb2hex
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.sparse import issparse

from ..config import config

_DEFAULT_PALETTE: List[str] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#5254a3", "#8ca252", "#bd9e39", "#ad494a", "#a55194",
    "#6b6ecf", "#b5cf6b", "#e7ba52", "#d6616b", "#ce6dbd",
    "#9c9ede", "#cedb9c", "#e7cb94", "#e7969c", "#de9ed6",
]


def _to_list(keys: Union[str, List[str]]) -> List[str]:
    return [keys] if isinstance(keys, str) else list(keys)


def validate_anndata(adata: AnnData) -> None:
    if not isinstance(adata, AnnData):
        raise TypeError(f"Expected AnnData object, got {type(adata)}")
    if adata.n_obs == 0:
        raise ValueError("AnnData object has no observations (cells)")
    if adata.n_vars == 0:
        raise ValueError("AnnData object has no variables (genes)")


def get_color_palette(n_colors: int, color_map: Optional[str] = None) -> List[str]:
    cmap_name = config.categorical_color_map if color_map is None else color_map
    if cmap_name == "default" and n_colors <= len(_DEFAULT_PALETTE):
        return _DEFAULT_PALETTE[:n_colors]
    resolved_name = "tab20" if cmap_name == "default" else cmap_name
    cmap = colormaps[resolved_name].resampled(n_colors)
    return [rgb2hex(cmap(i)) for i in range(n_colors)]


def set_colors_for_categorical_obs(
    adata: AnnData,
    key: str,
    palette: Optional[Union[str, List[str]]] = None,
    force_update: bool = False,
) -> None:
    if key not in adata.obs.columns:
        raise ValueError(f"Key '{key}' not found in adata.obs")

    color_key = f"{key}_colors"
    if color_key in adata.uns and not force_update:
        return

    series = adata.obs[key]
    categories = series.cat.categories if isinstance(series.dtype, pd.CategoricalDtype) else series.unique()
    n_cat = len(categories)

    if palette is None:
        colors = get_color_palette(n_cat)
    elif isinstance(palette, str):
        colors = get_color_palette(n_cat, palette)
    elif isinstance(palette, list):
        if len(palette) < n_cat:
            raise ValueError(f"Palette has {len(palette)} colors but {n_cat} categories")
        colors = palette[:n_cat]
    else:
        raise TypeError(f"palette must be str, list, or None, got {type(palette)}")

    adata.uns[color_key] = colors


def setup_axes(
    n_panels: int,
    ncols: Optional[int] = None,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: Optional[int] = None,
    sharex: bool = False,
    sharey: bool = False,
    **kwargs,
) -> Tuple[Figure, np.ndarray]:
    cols = min(n_panels, 5) if ncols is None else ncols
    rows = math.ceil(n_panels / cols)
    size = (cols * 4, rows * 4) if figsize is None else figsize
    fig_dpi = config.figure_dpi if dpi is None else dpi

    fig, axes = plt.subplots(
        nrows=rows, ncols=cols, figsize=size, dpi=fig_dpi,
        sharex=sharex, sharey=sharey, **kwargs,
    )

    if n_panels == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    for idx in range(n_panels, rows * cols):
        r, c = divmod(idx, cols)
        axes[r, c].set_visible(False)

    return fig, axes


def save_figure(
    fig: Figure,
    filename: Optional[str] = None,
    format: Optional[str] = None,
    dpi: Optional[int] = None,
    **kwargs,
) -> None:
    if filename is None:
        return

    fmt = format
    if fmt is None:
        ext = Path(filename).suffix.lstrip(".").lower()
        if not (ext and ext in fig.canvas.get_supported_filetypes()):
            fmt = config.figure_format

    kwargs.setdefault("transparent", config.transparent)
    kwargs.setdefault("facecolor", config.figure_facecolor)
    fig.savefig(filename, format=fmt, dpi=config.figure_dpi if dpi is None else dpi, **kwargs)
    print(f"Figure saved to {filename}")


def save_show_return(
    fig: Figure,
    save: Optional[str] = None,
    show: bool = True,
    return_fig: bool = False,
    *,
    tight_layout: bool = True,
    tight_bbox: bool = False,
) -> Optional[Figure]:
    if save is not None:
        save_figure(fig, save, bbox_inches="tight") if tight_bbox else save_figure(fig, save)
    if return_fig:
        return fig
    if show:
        if tight_layout:
            plt.tight_layout()
        plt.show()
        return None
    return fig


def get_obs_values(
    adata: AnnData,
    keys: Union[str, List[str]],
    layer: Optional[str] = None,
    use_raw: bool = False,
) -> Union[np.ndarray, pd.Series, pd.DataFrame]:
    key_list = _to_list(keys)
    obs_keys = [k for k in key_list if k in adata.obs.columns]
    var_keys = [k for k in key_list if k in adata.var_names]

    if len(obs_keys) == len(key_list):
        return adata.obs[key_list] if len(key_list) > 1 else adata.obs[key_list[0]]

    if len(var_keys) == len(key_list):
        if use_raw and adata.raw is not None:
            data = adata.raw[:, var_keys].X
        elif layer is not None:
            data = adata[:, var_keys].layers[layer]
        else:
            data = adata[:, var_keys].X

        arr = data.toarray() if issparse(data) else np.asarray(data)
        return np.ravel(arr) if len(key_list) == 1 else pd.DataFrame(arr, index=adata.obs_names, columns=var_keys)

    missing = set(key_list) - set(obs_keys) - set(var_keys)
    raise ValueError(f"Some keys not found in adata.obs or adata.var_names: {missing}")


def get_group_mean_expression(
    adata: AnnData,
    var_names: Union[str, List[str]],
    groupby: str,
    layer: Optional[str] = None,
    use_raw: bool = False,
) -> pd.DataFrame:
    cols = _to_list(var_names)
    groups = adata.obs[groupby]
    if not isinstance(groups.dtype, pd.CategoricalDtype):
        groups = groups.astype(str)

    df = pd.DataFrame(get_obs_values(adata, cols, layer=layer, use_raw=use_raw), index=adata.obs_names, columns=cols)
    df[groupby] = groups.values
    return df.groupby(groupby, observed=True)[cols].mean()


def scale_expression(
    plot_df: pd.DataFrame,
    standard_scale: Optional[str],
    groupby: Optional[str] = None,
) -> pd.DataFrame:
    if standard_scale == "var":
        return (plot_df - plot_df.min()) / (plot_df.max() - plot_df.min())
    if standard_scale in ("group", "obs") and (standard_scale == "obs" or groupby is not None):
        row_min = plot_df.min(axis=1)
        row_span = plot_df.max(axis=1) - row_min
        return plot_df.sub(row_min, axis=0).div(row_span, axis=0)
    return plot_df


def get_dim_coords(adata: AnnData, basis: str = "X_umap", dim: int = 2) -> np.ndarray:
    if basis not in adata.obsm:
        raise ValueError(f"Basis '{basis}' not found in adata.obsm. Available: {list(adata.obsm.keys())}")
    coords = adata.obsm[basis]
    if coords.shape[1] < dim:
        raise ValueError(f"Basis '{basis}' has {coords.shape[1]} dimensions, but {dim} requested")
    return coords[:, :dim]


def add_colorbar(ax: Axes, label: str = "", orientation: str = "vertical", **kwargs) -> plt.colorbar:
    sm = plt.cm.ScalarMappable(cmap=kwargs.get("cmap", config.color_map))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation=orientation, **kwargs)
    cbar.set_label(label, fontsize=config.fontsize)
    return cbar


def format_axes(
    ax: Axes,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    frameon: Optional[bool] = None,
    fontsize: Optional[int] = None,
) -> None:
    fs = config.fontsize if fontsize is None else fontsize
    show_frame = config.frameon if frameon is None else frameon
    ax.set_title(title, fontsize=config.title_fontsize)
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs)
    if not show_frame:
        ax.set_frame_on(False)
    ax.tick_params(axis="both", labelsize=fs - 2)
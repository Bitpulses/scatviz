"""
Internal utilities for plotting functions

This module contains helper functions used by plotting functions to handle
common tasks such as color management, data validation, and figure setup.
"""

import math
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.colors import rgb2hex
from matplotlib.figure import Figure
from scipy.sparse import issparse

from ..config import config

_DEFAULT_CATEGORICAL_COLORS: List[str] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#5254a3", "#8ca252", "#bd9e39", "#ad494a", "#a55194",
    "#6b6ecf", "#b5cf6b", "#e7ba52", "#d6616b", "#ce6dbd",
    "#9c9ede", "#cedb9c", "#e7cb94", "#e7969c", "#de9ed6",
]


def _as_str_list(value: Union[str, List[str]]) -> List[str]:
    return [value] if isinstance(value, str) else list(value)


def _min_max_normalize(series_or_df: Union[pd.Series, pd.DataFrame], axis: Optional[int] = None) -> Union[pd.Series, pd.DataFrame]:
    if axis is None:
        min_val = series_or_df.min()
        max_val = series_or_df.max()
        return (series_or_df - min_val) / (max_val - min_val)

    min_val = series_or_df.min(axis=axis)
    max_val = series_or_df.max(axis=axis)
    shifted = series_or_df.sub(min_val, axis=0)
    return shifted.div(max_val - min_val, axis=0)


def _extract_var_matrix(
    adata: AnnData,
    var_keys: List[str],
    layer: Optional[str] = None,
    use_raw: bool = False,
) -> np.ndarray:
    if use_raw and adata.raw is not None:
        data = adata.raw[:, var_keys].X
    elif layer is not None:
        data = adata[:, var_keys].layers[layer]
    else:
        data = adata[:, var_keys].X

    return data.toarray() if issparse(data) else np.asarray(data)


def validate_anndata(adata: AnnData) -> None:
    if not isinstance(adata, AnnData):
        raise TypeError(f"Expected AnnData object, got {type(adata)}")

    if adata.n_obs == 0:
        raise ValueError("AnnData object has no observations (cells)")

    if adata.n_vars == 0:
        raise ValueError("AnnData object has no variables (genes)")


def get_color_palette(
    n_colors: int,
    color_map: Optional[str] = None,
) -> List[str]:
    resolved_map = config.categorical_color_map if color_map is None else color_map

    if resolved_map == "default" and n_colors <= len(_DEFAULT_CATEGORICAL_COLORS):
        return _DEFAULT_CATEGORICAL_COLORS[:n_colors]

    cmap_name = "tab20" if resolved_map == "default" else resolved_map
    cmap = colormaps[cmap_name].resampled(n_colors)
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
    categories = (
        series.cat.categories if isinstance(series.dtype, pd.CategoricalDtype) else series.unique()
    )
    n_categories = len(categories)

    if palette is None:
        colors = get_color_palette(n_categories)
    elif isinstance(palette, str):
        colors = get_color_palette(n_categories, palette)
    elif isinstance(palette, list):
        if len(palette) < n_categories:
            raise ValueError(
                f"Palette has {len(palette)} colors but {n_categories} categories"
            )
        colors = palette[:n_categories]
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
    resolved_ncols = min(n_panels, 5) if ncols is None else ncols
    nrows = math.ceil(n_panels / resolved_ncols)
    resolved_figsize = (resolved_ncols * 4, nrows * 4) if figsize is None else figsize
    resolved_dpi = config.figure_dpi if dpi is None else dpi

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=resolved_ncols,
        figsize=resolved_figsize,
        dpi=resolved_dpi,
        sharex=sharex,
        sharey=sharey,
        **kwargs,
    )

    if n_panels == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    elif resolved_ncols == 1:
        axes = axes.reshape(-1, 1)

    total_slots = nrows * resolved_ncols
    if n_panels < total_slots:
        for idx in range(n_panels, total_slots):
            row, col = divmod(idx, resolved_ncols)
            axes[row, col].set_visible(False)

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

    resolved_format = format
    if resolved_format is None:
        suffix = Path(filename).suffix.lstrip(".").lower()
        has_extension = bool(suffix) and suffix in fig.canvas.get_supported_filetypes()
        if not has_extension:
            resolved_format = config.figure_format

    resolved_dpi = config.figure_dpi if dpi is None else dpi
    kwargs.setdefault("transparent", config.transparent)
    kwargs.setdefault("facecolor", config.figure_facecolor)

    fig.savefig(filename, format=resolved_format, dpi=resolved_dpi, **kwargs)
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
        if tight_bbox:
            save_figure(fig, save, bbox_inches="tight")
        else:
            save_figure(fig, save)

    if return_fig:
        return fig
    if show:
        if tight_layout:
            plt.tight_layout()
        plt.show()
        return None
    return fig


def get_group_mean_expression(
    adata: AnnData,
    var_names: Union[str, List[str]],
    groupby: str,
    layer: Optional[str] = None,
    use_raw: bool = False,
) -> pd.DataFrame:
    cols = _as_str_list(var_names)

    groups = adata.obs[groupby]
    if not isinstance(groups.dtype, pd.CategoricalDtype):
        groups = groups.astype(str)

    expr_df = pd.DataFrame(
        get_obs_values(adata, cols, layer=layer, use_raw=use_raw),
        index=adata.obs_names,
        columns=cols,
    )
    expr_df[groupby] = groups.values

    return expr_df.groupby(groupby, observed=True)[cols].mean()


def scale_expression(
    plot_df: pd.DataFrame,
    standard_scale: Optional[str],
    groupby: Optional[str] = None,
) -> pd.DataFrame:
    if standard_scale == "var":
        return _min_max_normalize(plot_df)

    if standard_scale in ("group", "obs") and (standard_scale == "obs" or groupby is not None):
        return _min_max_normalize(plot_df, axis=1)

    return plot_df


def get_obs_values(
    adata: AnnData,
    keys: Union[str, List[str]],
    layer: Optional[str] = None,
    use_raw: bool = False,
) -> Union[np.ndarray, pd.Series, pd.DataFrame]:
    key_list = _as_str_list(keys)

    obs_keys = [k for k in key_list if k in adata.obs.columns]
    var_keys = [k for k in key_list if k in adata.var_names]

    if len(obs_keys) == len(key_list):
        return adata.obs[key_list] if len(key_list) > 1 else adata.obs[key_list[0]]

    if len(var_keys) == len(key_list):
        data = _extract_var_matrix(adata, var_keys, layer=layer, use_raw=use_raw)
        if len(key_list) == 1:
            return np.ravel(data)
        return pd.DataFrame(data, index=adata.obs_names, columns=var_keys)

    missing = set(key_list) - set(obs_keys) - set(var_keys)
    raise ValueError(f"Some keys not found in adata.obs or adata.var_names: {missing}")


def get_dim_coords(
    adata: AnnData,
    basis: str = "X_umap",
    dim: int = 2,
) -> np.ndarray:
    if basis not in adata.obsm:
        raise ValueError(
            f"Basis '{basis}' not found in adata.obsm. "
            f"Available: {list(adata.obsm.keys())}"
        )

    coords = adata.obsm[basis]
    if coords.shape[1] < dim:
        raise ValueError(
            f"Basis '{basis}' has {coords.shape[1]} dimensions, "
            f"but {dim} requested"
        )

    return coords[:, :dim]


def add_colorbar(
    ax: Axes,
    label: str = "",
    orientation: str = "vertical",
    **kwargs,
) -> plt.colorbar:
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
    resolved_fontsize = config.fontsize if fontsize is None else fontsize
    resolved_frameon = config.frameon if frameon is None else frameon

    ax.set_title(title, fontsize=config.title_fontsize)
    ax.set_xlabel(xlabel, fontsize=resolved_fontsize)
    ax.set_ylabel(ylabel, fontsize=resolved_fontsize)

    if not resolved_frameon:
        ax.set_frame_on(False)

    ax.tick_params(axis="both", labelsize=resolved_fontsize - 2)
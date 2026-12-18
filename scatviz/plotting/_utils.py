"""
Internal utilities for plotting functions

This module contains helper functions used by plotting functions to handle
common tasks such as color management, data validation, and figure setup.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..config import config


def validate_anndata(adata: AnnData) -> None:
    """
    Validate AnnData object for plotting.
    
    Parameters:
        adata: AnnData object to validate
        
    Raises:
        ValueError: If adata is not valid
    """
    if not isinstance(adata, AnnData):
        raise TypeError(f"Expected AnnData object, got {type(adata)}")
    
    if adata.n_obs == 0:
        raise ValueError("AnnData object has no observations (cells)")
    
    if adata.n_vars == 0:
        raise ValueError("AnnData object has no variables (genes)")


def get_color_palette(
    n_colors: int,
    color_map: Optional[str] = None
) -> List[str]:
    """
    Get a color palette with n_colors distinct colors.
    
    Parameters:
        n_colors: Number of colors needed
        color_map: Name of colormap to use (None for default)
        
    Returns:
        List of color hex strings
    """
    if color_map is None:
        color_map = config.categorical_color_map
    
    # Default color palette inspired by scanpy
    if color_map == "default":
        # Scanpy-like default colors
        default_colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
            '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
            '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5',
            '#393b79', '#637939', '#8c6d31', '#843c39', '#7b4173',
            '#5254a3', '#8ca252', '#bd9e39', '#ad494a', '#a55194',
            '#6b6ecf', '#b5cf6b', '#e7ba52', '#d6616b', '#ce6dbd',
            '#9c9ede', '#cedb9c', '#e7cb94', '#e7969c', '#de9ed6'
        ]
        
        if n_colors <= len(default_colors):
            return default_colors[:n_colors]
        # Extend with additional colors from tab20
        cmap = colormaps['tab20'].resampled(n_colors)
    else:
        # Use specified colormap
        cmap = colormaps[color_map].resampled(n_colors)
    return [plt.cm.colors.rgb2hex(cmap(i)) for i in range(n_colors)]


def set_colors_for_categorical_obs(
    adata: AnnData,
    key: str,
    palette: Optional[Union[str, List[str]]] = None,
    force_update: bool = False
) -> None:
    """
    Set colors for a categorical observation in adata.uns.
    
    Parameters:
        adata: AnnData object
        key: Key in adata.obs to color
        palette: Color palette name or list of colors
        force_update: Whether to force update existing colors
    """
    if key not in adata.obs.columns:
        raise ValueError(f"Key '{key}' not found in adata.obs")
    
    color_key = f"{key}_colors"
    
    # Check if colors already exist
    if color_key in adata.uns and not force_update:
        return
    
    # Get categories
    if isinstance(adata.obs[key].dtype, pd.CategoricalDtype):
        categories = adata.obs[key].cat.categories
    else:
        categories = adata.obs[key].unique()
    
    n_categories = len(categories)
    
    # Get color palette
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
    
    # Store in adata.uns
    adata.uns[color_key] = colors


def setup_axes(
    n_panels: int,
    ncols: Optional[int] = None,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: Optional[int] = None,
    sharex: bool = False,
    sharey: bool = False,
    **kwargs
) -> Tuple[Figure, np.ndarray]:
    """
    Setup matplotlib figure and axes for multi-panel plots.
    
    Parameters:
        n_panels: Number of panels needed
        ncols: Number of columns (auto-calculated if None)
        figsize: Figure size (width, height)
        dpi: Dots per inch
        sharex: Whether to share x-axis
        sharey: Whether to share y-axis
        **kwargs: Additional arguments passed to plt.subplots
        
    Returns:
        Tuple of (figure, axes_array)
    """
    # Calculate grid dimensions
    if ncols is None:
        ncols = min(n_panels, 5)  # Max 5 columns by default
    
    nrows = int(np.ceil(n_panels / ncols))
    
    # Set figure size
    if figsize is None:
        width = ncols * 4
        height = nrows * 4
        figsize = (width, height)
    
    # Set DPI
    if dpi is None:
        dpi = config.figure_dpi
    
    # Create figure and axes
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        dpi=dpi,
        sharex=sharex,
        sharey=sharey,
        **kwargs
    )
    
    # Ensure axes is always an array
    if n_panels == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    elif ncols == 1:
        axes = axes.reshape(-1, 1)
    
    # Hide unused axes
    if n_panels < nrows * ncols:
        for idx in range(n_panels, nrows * ncols):
            row, col = idx // ncols, idx % ncols
            axes[row, col].set_visible(False)
    
    return fig, axes


def save_figure(
    fig: Figure,
    filename: Optional[str] = None,
    format: Optional[str] = None,
    dpi: Optional[int] = None,
    **kwargs
) -> None:
    """
    Save figure to file.
    
    Parameters:
        fig: Matplotlib figure object
        filename: Output filename
        format: File format (pdf, png, svg, etc.)
        dpi: Dots per inch
        **kwargs: Additional arguments passed to fig.savefig
    """
    if filename is None:
        return
    
    # Only fall back to the configured format when the filename has no usable
    # extension; an explicit `format` would otherwise override e.g. "plot.png"
    if format is None:
        suffix = Path(filename).suffix.lstrip('.').lower()
        has_extension = bool(suffix) and suffix in fig.canvas.get_supported_filetypes()
        if not has_extension:
            format = config.figure_format
    
    if dpi is None:
        dpi = config.figure_dpi
    
    # Set transparent background if configured
    if 'transparent' not in kwargs:
        kwargs['transparent'] = config.transparent
    
    # Set facecolor if not specified
    if 'facecolor' not in kwargs:
        kwargs['facecolor'] = config.figure_facecolor
    
    fig.savefig(filename, format=format, dpi=dpi, **kwargs)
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
    """
    Shared "save / show / return" tail used by the plotting functions.

    Parameters:
        fig: Matplotlib figure object
        save: Filename to save the figure to (None skips saving)
        show: Whether to display the figure (a tight layout is applied first)
        return_fig: Whether to return the figure object instead of showing it
        tight_layout: Whether to call ``plt.tight_layout()`` before showing
        tight_bbox: Save with ``bbox_inches='tight'`` instead of the global save config

    Returns:
        The figure if ``return_fig`` is True or neither showing nor saving is requested
    """
    if save is not None:
        if tight_bbox:
            fig.savefig(save, dpi=config.figure_dpi, bbox_inches='tight')
            print(f"Figure saved to {save}")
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
    """
    Mean expression of ``var_names`` per group of ``adata.obs[groupby]``.

    Shared by heatmap, matrixplot and tracksplot. The rows follow the
    category order when ``groupby`` is categorical (sorted strings otherwise).

    Returns:
        DataFrame with one row per group and one column per gene
    """
    var_names = [var_names] if isinstance(var_names, str) else list(var_names)

    groups = adata.obs[groupby]
    if not isinstance(groups.dtype, pd.CategoricalDtype):
        groups = groups.astype(str)

    expr_df = pd.DataFrame(
        get_obs_values(adata, var_names, layer=layer, use_raw=use_raw),
        index=adata.obs_names, columns=var_names,
    )
    expr_df[groupby] = groups.values

    return expr_df.groupby(groupby, observed=True)[var_names].mean()


def scale_expression(plot_df: pd.DataFrame, standard_scale: Optional[str], groupby: Optional[str] = None) -> pd.DataFrame:
    """
    Min-max scale a group x gene expression matrix.

    Parameters:
        plot_df: Expression matrix (rows: groups or cells, columns: genes)
        standard_scale: ``'var'`` scales each gene (column), ``'group'`` (or
            ``'obs'``) scales each row; None leaves the values unchanged
        groupby: Only meaningful for ``'group'``: without a grouping each row is
            a single cell, so the data are left unchanged (heatmap behaviour)
    """
    if standard_scale == 'var':
        # Standardize per gene (column)
        plot_df = (plot_df - plot_df.min()) / (plot_df.max() - plot_df.min())
    elif standard_scale in ('group', 'obs') and (standard_scale == 'obs' or groupby is not None):
        # Standardize per group / cell (row)
        plot_df = plot_df.sub(plot_df.min(axis=1), axis=0)
        plot_df = plot_df.div(plot_df.max(axis=1) - plot_df.min(axis=1), axis=0)
    return plot_df


def get_obs_values(
    adata: AnnData,
    keys: Union[str, List[str]],
    layer: Optional[str] = None,
    use_raw: bool = False
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Extract values from AnnData object.
    
    Parameters:
        adata: AnnData object
        keys: Key(s) to extract (gene names or obs columns)
        layer: Layer to use for expression data
        use_raw: Whether to use raw data
        
    Returns:
        Array or DataFrame of values
    """
    if isinstance(keys, str):
        keys = [keys]
    
    # Check if keys are in obs
    obs_keys = [k for k in keys if k in adata.obs.columns]
    var_keys = [k for k in keys if k in adata.var_names]
    
    if len(obs_keys) == len(keys):
        # All keys are in obs
        return adata.obs[keys] if len(keys) > 1 else adata.obs[keys[0]]
    
    elif len(var_keys) == len(keys):
        # All keys are genes
        if use_raw and adata.raw is not None:
            data = adata.raw[:, var_keys].X
        elif layer is not None:
            data = adata[:, var_keys].layers[layer]
        else:
            data = adata[:, var_keys].X
        
        # Convert sparse to dense if needed
        from scipy.sparse import issparse
        if issparse(data):
            data = data.toarray()
        
        if len(keys) == 1:
            return np.ravel(data)
        else:
            return pd.DataFrame(data, index=adata.obs_names, columns=var_keys)
    
    else:
        raise ValueError(
            f"Some keys not found in adata.obs or adata.var_names: "
            f"{set(keys) - set(obs_keys) - set(var_keys)}"
        )


def get_dim_coords(
    adata: AnnData,
    basis: str = "X_umap",
    dim: int = 2
) -> np.ndarray:
    """
    Get dimensionality reduction coordinates.
    
    Parameters:
        adata: AnnData object
        basis: Key in adata.obsm for coordinates
        dim: Number of dimensions to return
        
    Returns:
        Array of shape (n_obs, dim)
    """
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
    **kwargs
) -> plt.colorbar:
    """
    Add colorbar to axes.
    
    Parameters:
        ax: Axes object
        label: Colorbar label
        orientation: 'vertical' or 'horizontal'
        **kwargs: Additional arguments for colorbar
        
    Returns:
        Colorbar object
    """
    sm = plt.cm.ScalarMappable(cmap=kwargs.get('cmap', config.color_map))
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
    fontsize: Optional[int] = None
) -> None:
    """
    Format axes appearance.
    
    Parameters:
        ax: Axes object
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        frameon: Whether to show frame
        fontsize: Font size for labels
    """
    if fontsize is None:
        fontsize = config.fontsize
    
    ax.set_title(title, fontsize=config.title_fontsize)
    ax.set_xlabel(xlabel, fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    
    if frameon is None:
        frameon = config.frameon
    
    if not frameon:
        ax.set_frame_on(False)
    
    # Adjust tick label size
    ax.tick_params(axis='both', labelsize=fontsize - 2)

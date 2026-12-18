"""
Density visualization on embedding coordinates.
Separate functions for cell density and gene density visualization.
"""

import math
from typing import List, Literal, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from anndata import AnnData
from matplotlib.axes import Axes
from sklearn.neighbors import KernelDensity

from ..config import config
from .dimplot import _apply_mini_axis_style

Bandwidth = Union[float, Literal['scott', 'silverman']]
Kernel = Literal['gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine']
Algorithm = Literal['kd_tree', 'ball_tree', 'auto']


def _get_embedding(
    adata: AnnData,
    basis: str
) -> Tuple[np.ndarray, str, str]:
    """
    Extract embedding coordinates from AnnData object.

    Parameters:
        adata: AnnData object
        basis: Embedding name (e.g., 'umap', 'pca', 'tsne', 'X_umap')

    Returns:
        Tuple containing:
            - embedding: numpy array of embedding coordinates
            - obsm_key: key used in adata.obsm
            - basis_key: cleaned basis name for labels

    Raises:
        ValueError: If embedding not found in adata.obsm
    """
    # Normalize basis name (accept both 'umap' and 'X_umap')
    basis_key = basis.lower().removeprefix('X_')
    obsm_key = f'X_{basis_key}'

    if obsm_key not in adata.obsm:
        raise ValueError(
            f"Embedding '{obsm_key}' not found in adata.obsm. "
            f"Available: {list(adata.obsm.keys())}"
        )

    embedding = adata.obsm[obsm_key]

    return embedding, obsm_key, basis_key


def _kde_density(
    points: np.ndarray,
    weights: np.ndarray,
    bandwidth: Bandwidth,
    kernel: Kernel,
    algorithm: Algorithm,
    normalize: bool,
) -> np.ndarray:
    """Fit a kernel density estimate on ``points`` and score it on the same points."""
    kde = KernelDensity(kernel=kernel, algorithm=algorithm, bandwidth=bandwidth)
    kde.fit(points, sample_weight=weights)
    density = np.exp(kde.score_samples(points))

    if normalize:
        d_min, d_max = density.min(), density.max()
        if d_max > d_min:
            density = (density - d_min) / (d_max - d_min)
        else:
            density = np.zeros_like(density)

    return density


def _panel_grid(n_panels: int, ncol: int, figsize: Tuple[float, float]):
    """Create a grid with ``ncol`` (at most) columns and ``figsize`` per panel."""
    n_cols = min(ncol, n_panels)
    n_rows = math.ceil(n_panels / n_cols)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(figsize[0] * n_cols, figsize[1] * n_rows),
    )
    if n_rows * n_cols > 1:
        axes = list(axes.flatten())
    else:
        axes = [axes]
    return fig, axes


def _label_colorbar(ax: Axes, colorbar_label: str) -> None:
    """Set the label of the colorbar that scanpy attached next to ``ax``."""
    fig = ax.figure
    cbar_ax = None
    for axis in fig.axes:
        if axis is ax:
            continue
        if len(axis.images) > 0:
            cbar_ax = axis
            break

    if cbar_ax is None and len(fig.axes) > 1:
        cbar_ax = fig.axes[-1]

    if cbar_ax is not None:
        cbar_ax.set_ylabel(colorbar_label, rotation=90, labelpad=10)
        cbar_ax.yaxis.set_label_position("right")
        cbar_ax.yaxis.set_ticks_position("right")


def _plot_density_on_ax(
    adata: AnnData,
    ax: Axes,
    obsm_key: str,
    obs_key: str,
    values: np.ndarray,
    plot_title: str,
    cmap: str,
    frameon: bool,
    colorbar_label: Optional[str],
    basis_key: str,
    mini_axis: bool,
    show_arrow: bool,
    axis_label_fontsize: int,
    spines_line_width: float,
    spine_total_pt: float,
    cross_ratio: float,
    **kwargs
) -> None:
    """Plot one density panel on ``ax`` using a temporary column in ``adata.obs``."""
    # Store the density in adata.obs for plotting (temporary)
    adata.obs[obs_key] = values

    try:
        sc.pl.embedding(
            adata, basis=obsm_key, color=obs_key,
            cmap=cmap, title=plot_title,
            show=False, ax=ax, frameon=frameon, **kwargs
        )
    finally:
        # Clean up temporary obs column
        del adata.obs[obs_key]

    _label_colorbar(ax, colorbar_label if colorbar_label is not None else "Normalized Density")

    # Style axes
    if mini_axis:
        _apply_mini_axis_style(
            ax, basis_key,
            axis_label_fontsize=axis_label_fontsize,
            spines_line_width=spines_line_width,
            spine_total_pt=spine_total_pt,
            cross_ratio=cross_ratio,
            show_arrow=show_arrow
        )
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f'{basis_key.upper()}1')
        ax.set_ylabel(f'{basis_key.upper()}2')


def _finish_density_plot(fig, save: Optional[str], show: bool, return_fig: bool) -> Optional[plt.Figure]:
    """Shared save / show / return tail of the density plots."""
    plt.tight_layout()

    if save:
        fig.savefig(save, dpi=config.figure_dpi, bbox_inches='tight')
    if show:
        plt.show()

    return fig if return_fig else None


def cell_density_plot(
    adata: AnnData,
    basis: str = "umap",
    bandwidth: Bandwidth = 1.0,
    kernel: Kernel = 'gaussian',
    algorithm: Algorithm = 'auto',
    normalize: bool = True,
    cmap: str = "magma",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (5, 4),
    mini_axis: bool = False,
    show_arrow: bool = True,
    axis_label_fontsize: int = 12,
    spines_line_width: float = 1.5,
    spine_total_pt: float = 60,
    cross_ratio: float = 0.2,
    frameon: bool = True,
    colorbar_label: Optional[str] = None,
    splitby: Optional[str] = None,
    ncol: int = 3,
    save: Optional[str] = None,
    show: bool = True,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Plot cell density on embedding coordinates.

    Uses uniform weights to visualize the density of cells in
    the reduced dimensional space.

    Parameters:
        adata: AnnData object
        basis: Embedding to use ('umap', 'pca', 'tsne')
        bandwidth: Bandwidth for kernel density estimation
        kernel: Kernel type for KDE ('gaussian', 'tophat', 'epanechnikov', etc.)
        algorithm: Algorithm for KDE ('kd_tree', 'ball_tree', 'brute')
        normalize: Whether to normalize density to 0-1 range
        cmap: Colormap for density visualization
        title: Plot title (default: "Cell Density")
        figsize: Figure size (width, height)
        mini_axis: Use minimal axis style (only left/bottom spines with arrows)
        show_arrow: Show arrows on axis (only if mini_axis=True)
        axis_label_fontsize: Font size for axis labels
        spines_line_width: Line width for axis lines
        spine_total_pt: Total axis length in points
        cross_ratio: Position of cross point as fraction of total length
        frameon: Whether to show frame around the plot
        colorbar_label: Label for the colorbar (default: "Normalized Density")
        splitby: Column in adata.obs to split the data by (e.g., 'group').
                 If provided, plots separate density for each unique value in the column.
        ncol: Number of columns in the subplot grid when splitby is used
        save: Path to save figure
        show: Whether to display figure
        return_fig: Whether to return figure object
        ax: Existing matplotlib axes to plot on (only for single plot without splitby)
        **kwargs: Additional arguments passed to sc.pl.embedding

    Returns:
        Figure if return_fig=True, else None

    Examples:
        >>> # Basic cell density
        >>> cell_density_plot(adata, basis='umap')
        >>>
        >>> # Cell density with custom bandwidth
        >>> cell_density_plot(adata, basis='umap', bandwidth=2.0)
        >>>
        >>> # Cell density on existing axes
        >>> fig, ax = plt.subplots()
        >>> cell_density_plot(adata, basis='umap', ax=ax)
        >>>
        >>> # Cell density split by group
        >>> cell_density_plot(adata, basis='umap', splitby='group', ncol=2)
    """

    # Get embedding coordinates
    embedding, obsm_key, basis_key = _get_embedding(adata, basis)

    # Extract frameon from kwargs to avoid conflict
    frameon_value = kwargs.pop('frameon', frameon)

    def plot_panel(ax, values, plot_title):
        _plot_density_on_ax(
            adata, ax, obsm_key, "cell_embedding_density_temp", values, plot_title,
            cmap=cmap, frameon=frameon_value, colorbar_label=colorbar_label,
            basis_key=basis_key, mini_axis=mini_axis, show_arrow=show_arrow,
            axis_label_fontsize=axis_label_fontsize, spines_line_width=spines_line_width,
            spine_total_pt=spine_total_pt, cross_ratio=cross_ratio, **kwargs
        )

    # Check if splitby is provided
    if splitby is None:
        # Single plot case
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        # Compute density for all cells
        density = _kde_density(embedding, np.ones(embedding.shape[0]), bandwidth, kernel, algorithm, normalize)
        plot_title = title if title is not None else "Cell Density"
        plot_panel(ax, density, plot_title)

    else:
        # Split by groups
        if splitby not in adata.obs.columns:
            raise ValueError(f"Column '{splitby}' not found in adata.obs")

        groups = adata.obs[splitby].unique()
        fig, axes = _panel_grid(len(groups), ncol, figsize)

        for i, group in enumerate(groups):
            # Boolean mask selecting the cells of this group
            subset_indices = (adata.obs[splitby] == group).values
            if subset_indices.sum() == 0:
                continue  # Skip empty groups

            # Density is estimated and scored on the group's cells only;
            # the other cells stay NaN and are drawn as "not expressed"
            subset_embedding = embedding[subset_indices]
            density = _kde_density(
                subset_embedding, np.ones(subset_embedding.shape[0]),
                bandwidth, kernel, algorithm, normalize,
            )
            values = np.full(embedding.shape[0], np.nan)
            values[subset_indices] = density

            plot_title = f"{group} Density" if title is None else f"{title} - {group}"
            plot_panel(axes[i], values, plot_title)

        # Hide unused axes
        for ax_extra in axes[len(groups):]:
            ax_extra.set_visible(False)

    return _finish_density_plot(fig, save, show, return_fig)


def gene_density_plot(
    adata: AnnData,
    genes: Union[str, List[str]],
    basis: str = "umap",
    layer: Optional[str] = None,
    joint: bool = False,
    only_jointed: bool = False,
    score_method: Literal['product', 'geometric_mean', 'sum'] = 'geometric_mean',
    bandwidth: Bandwidth = 1.0,
    kernel: Kernel = 'gaussian',
    algorithm: Algorithm = 'auto',
    normalize: bool = True,
    cmap: str = "magma",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (5, 4),
    ncol: int = 3,
    mini_axis: bool = False,
    show_arrow: bool = True,
    axis_label_fontsize: int = 12,
    spines_line_width: float = 1.5,
    spine_total_pt: float = 60,
    cross_ratio: float = 0.2,
    frameon: bool = True,
    save: Optional[str] = None,
    show: bool = True,
    return_fig: bool = False,
    colorbar_label: Optional[str] = None,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Plot gene expression weighted density on embedding coordinates.

    Supports single gene, multiple genes with joint density visualization.
    When multiple genes are provided with joint=True, can display individual
    gene densities alongside the combined density.

    Parameters:
        adata: AnnData object
        genes: Gene name(s). Single gene or list of genes.
        basis: Embedding to use ('umap', 'pca', 'tsne')
        layer: Layer to take the expression values from (None uses ``adata.X``)
        joint: Whether to compute joint density for multiple genes.
            - If False: Plot each gene density separately (only_jointed has no effect)
            - If True and only_jointed=False: Plot individual gene densities + joint density
            - If True and only_jointed=True: Plot only the joint density
        only_jointed: Only effective when joint=True. If True, only plot joint density.
        score_method: Method to combine multiple gene expressions
            - 'product': Product of expression values
            - 'geometric_mean': Geometric mean
            - 'sum': Sum of expression values
        bandwidth: Bandwidth for kernel density estimation
        kernel: Kernel type for KDE ('gaussian', 'tophat', 'epanechnikov', etc.)
        algorithm: Algorithm for KDE ('kd_tree', 'ball_tree', 'brute')
        normalize: Whether to normalize density to 0-1 range
        cmap: Colormap for density visualization
        title: Plot title (auto-generated if None)
        figsize: Figure size for single plot (width, height)
        ncol: Number of columns when plotting multiple subplots
        mini_axis: Use minimal axis style (only left/bottom spines with arrows)
        show_arrow: Show arrows on axis (only if mini_axis=True)
        axis_label_fontsize: Font size for axis labels
        spines_line_width: Line width for axis lines
        spine_total_pt: Total axis length in points
        cross_ratio: Position of cross point as fraction of total length
        frameon: Whether to show frame around the plot
        save: Path to save figure
        show: Whether to display figure
        return_fig: Whether to return figure object
        ax: Existing matplotlib axes to plot on (only for single plot without joint)
        **kwargs: Additional arguments passed to sc.pl.embedding

    Returns:
        Figure if return_fig=True, else None

    Examples:
        >>> # Single gene density
        >>> gene_density_plot(adata, genes='Gcg', basis='umap')
        >>>
        >>> # Multiple genes, no joint
        >>> gene_density_plot(adata, genes=['Gcg', 'Ins1', 'Mki67'], basis='umap', joint=False)
        >>>
        >>> # Multiple genes with joint density (individual + combined)
        >>> gene_density_plot(adata, genes=['Gcg', 'Ins1', 'Mki67'], basis='umap',
        >>>                  joint=True, only_jointed=False)
        >>>
        >>> # Multiple genes, only joint density
        >>> gene_density_plot(adata, genes=['Gcg', 'Ins1', 'Mki67'], basis='umap',
        >>>                  joint=True, only_jointed=True)
        >>>
        >>> # Co-expression density (product)
        >>> gene_density_plot(adata, genes=['Gcg', 'Cldn3'], basis='umap',
        >>>                  joint=True, only_jointed=True, score_method='product')
    """

    # Get embedding coordinates
    embedding, obsm_key, basis_key = _get_embedding(adata, basis)

    # Parse genes
    gene_list = [genes] if isinstance(genes, str) else list(genes)

    # Validate genes
    for gene in gene_list:
        if gene not in adata.var_names:
            raise ValueError(f"Gene '{gene}' not found in adata.var_names")
    if layer is not None and layer not in adata.layers:
        raise ValueError(f"Layer '{layer}' not found in adata.layers")

    # Extract frameon from kwargs to avoid conflict
    frameon_value = kwargs.pop('frameon', frameon)

    def get_gene_weights(gene_name):
        """Extract gene expression values."""
        gene_view = adata[:, [gene_name]]
        expr = gene_view.X if layer is None else gene_view.layers[layer]
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
        else:
            expr = np.asarray(expr)
        return expr.flatten()

    def compute_kde(weights):
        """Compute kernel density estimation with given weights."""
        return _kde_density(embedding, weights, bandwidth, kernel, algorithm, normalize)

    def compute_joint_weights():
        """Compute combined gene expression weights."""
        weights_list = [get_gene_weights(g) for g in gene_list]

        label = '+'.join(gene_list)

        if score_method == 'product':
            combined = np.prod(weights_list, axis=0)
        elif score_method == 'geometric_mean':
            combined = np.power(np.prod(weights_list, axis=0), 1.0 / len(weights_list))
        elif score_method == 'sum':
            combined = np.sum(weights_list, axis=0)
        else:
            raise ValueError(f"Unknown score_method '{score_method}'")
        return combined, label

    def plot_density_on_ax(ax, density, label, plot_title: Optional[str] = None):
        """Plot density on given axis."""
        # Create unique obs key
        obs_key = f"gene_density_{hash(label) % 100000}__"

        _plot_density_on_ax(
            adata, ax, obsm_key, obs_key, density, plot_title if plot_title else label,
            cmap=cmap, frameon=frameon_value, colorbar_label=colorbar_label,
            basis_key=basis_key, mini_axis=mini_axis, show_arrow=show_arrow,
            axis_label_fontsize=axis_label_fontsize, spines_line_width=spines_line_width,
            spine_total_pt=spine_total_pt, cross_ratio=cross_ratio, **kwargs
        )

    def single_panel_ax():
        if ax is None:
            fig_, ax_ = plt.subplots(figsize=figsize)
            return fig_, ax_
        return ax.figure, ax

    # Determine what to plot
    single_gene = len(gene_list) == 1

    # Case 1: Single gene
    if single_gene:
        # joint and only_jointed have no meaning for single gene
        weights = get_gene_weights(gene_list[0])
        density = compute_kde(weights)

        fig, ax = single_panel_ax()

        plot_title = title if title else f"{gene_list[0]}"
        plot_density_on_ax(ax, density, gene_list[0], plot_title)

    else:
        if not joint:
            # Case 2: Multiple genes, joint=False -> plot each gene separately
            panels = [(gene, get_gene_weights(gene), gene) for gene in gene_list]
        else:
            joint_weights, joint_label = compute_joint_weights()
            joint_title = title if title else f"Joint Density: {joint_label}"
            if only_jointed:
                # Case 3: only the joint density
                panels = [(joint_label, joint_weights, joint_title)]
            else:
                # Case 4: individual gene densities + joint density
                panels = [(gene, get_gene_weights(gene), gene) for gene in gene_list]
                panels.append((joint_label, joint_weights, title if title else f"Joint: {joint_label}"))

        if len(panels) == 1:
            fig, ax = single_panel_ax()
            axes = [ax]
        else:
            fig, axes = _panel_grid(len(panels), ncol, figsize)

        for ax_panel, (label, weights, plot_title) in zip(axes, panels):
            plot_density_on_ax(ax_panel, compute_kde(weights), label, plot_title)

        # Hide unused axes
        for ax_extra in axes[len(panels):]:
            ax_extra.set_visible(False)

    return _finish_density_plot(fig, save, show, return_fig)

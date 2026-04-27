"""
Gene co-expression density embedding plot.

This module provides functions to visualize gene co-expression patterns
in reduced dimensions using weighted kernel density estimation.
"""

from typing import List, Optional, Tuple, Union

import numpy as np
from anndata import AnnData
from matplotlib.axes import Axes
from sklearn.neighbors import KernelDensity

import scanpy as sc

from ..settings import settings
from .dimplot import _apply_mini_axis_style
import matplotlib.pyplot as plt

def gene_embedding_density(
    adata: AnnData,
    genes: Union[str, List[str]],
    basis: str = "umap",
    score_method: str = "product",
    bandwidth: float = 1.0,
    kernel: str = "gaussian",
    algorithm: str = "kd_tree",
    normalize: bool = True,
    obsm_key: Optional[str] = None,
    figsize: Tuple[float, float] = (5, 4),
    mini_axis: bool = True,
    show_arrow: bool = True,
    axis_label_fontsize: int = 12,
    spines_line_width: float = 1.5,
    spine_total_pt: float = 60,
    cross_ratio: float = 0.2,
    frameon: bool = True,
    cmap: str = "magma",
    title: Optional[str] = None,
    save: Optional[str] = None,
    show: bool = True,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Plot gene co-expression density in reduced dimensions.

    This function calculates the weighted kernel density estimation
    in embedding space based on gene expression values, allowing
    visualization of gene co-expression patterns.

    Parameters:
        adata: AnnData object
        genes: Gene name(s). If single gene, plots single gene density.
               If two genes, calculates co-expression density.
               If more than two, calculates geometric mean of all.
        basis: Embedding to plot ('umap', 'pca', 'tsne', or 'X_umap', etc.)
        score_method: Method to combine multiple gene expressions.
            - 'product': Product of expression values (ga * gb)
            - 'geometric_mean': Geometric mean (sqrt(ga * gb))
            - 'sum': Sum of expression values (ga + gb)
        bandwidth: Bandwidth for kernel density estimation (default: 1.0)
        kernel: Kernel type for KDE (default: 'gaussian')
        algorithm: Algorithm for KDE (default: 'kd_tree')
        normalize: Whether to normalize density to 0-1 range (default: True)
        obsm_key: Custom key for embedding in adata.obsm. If None, uses basis.
        figsize: Figure size (width, height)
        mini_axis: Use minimal axis style (only left/bottom spines)
        show_arrow: Show arrows on axis
        axis_label_fontsize: Font size for axis labels
        spines_line_width: Line width for axis lines
        spine_total_pt: Total axis length in points
        cross_ratio: Position of cross point as fraction of total length
        frameon: Whether to show frame around the plot (passed to scanpy)
        cmap: Colormap for density visualization
        title: Plot title. If None, auto-generates based on gene names.
        save: Filename to save plot
        show: Whether to show plot
        return_fig: Whether to return figure object
        ax: Existing axes to plot on
        **kwargs: Additional arguments passed to scanpy plotting functions

    Returns:
        Figure object if return_fig=True, else None

    Examples:
        >>> import pysckit as pys
        >>>
        >>> # Single gene density
        >>> pys.pl.gene_embedding_density(adata, genes='Gcg', basis='umap')
        >>>
        >>> # Two genes co-expression (product)
        >>> pys.pl.gene_embedding_density(adata, genes=['Gcg', 'Cldn3'], basis='umap')
        >>>
        >>> # Two genes co-expression (geometric mean)
        >>> pys.pl.gene_embedding_density(
        >>>     adata, genes=['Gcg', 'Cldn3'], basis='umap',
        >>>     score_method='geometric_mean'
        >>> )
        >>>
        >>> # Multiple genes
        >>> pys.pl.gene_embedding_density(
        >>>     adata, genes=['Gcg', 'Cldn3', 'Ins1'], basis='umap',
        >>>     score_method='geometric_mean'
        >>> )
        >>>
        >>> # Custom styling
        >>> pys.pl.gene_embedding_density(
        >>>     adata, genes=['Gcg', 'Cldn3'], basis='umap',
        >>>     cmap='viridis', mini_axis=True, frameon=False
        >>> )
    """
    import matplotlib.pyplot as plt

    # Extract frameon from kwargs to avoid conflict
    frameon_value = kwargs.pop('frameon', frameon)

    # Normalize basis name
    basis_key = basis.replace('X_', '').lower()
    if obsm_key is None:
        obsm_key = f'X_{basis_key}' if not basis.startswith('X_') else basis
    
    # Check if embedding exists
    if obsm_key not in adata.obsm:
        raise ValueError(
            f"Embedding '{obsm_key}' not found in adata.obsm. "
            f"Available: {list(adata.obsm.keys())}"
        )

    # Get embedding coordinates
    embedding = adata.obsm[obsm_key]

    # Handle genes input
    if isinstance(genes, str):
        gene_list = [genes]
    else:
        gene_list = list(genes)

    # Validate genes exist
    for gene in gene_list:
        if gene not in adata.var_names:
            raise ValueError(f"Gene '{gene}' not found in adata.var_names")

    # Extract gene expression values
    gene_expr_list = []
    for gene in gene_list:
        expr = adata[:, gene].X
        # Handle both sparse and dense matrices
        if hasattr(expr, 'toarray'):
            expr = expr.toarray().flatten()
        else:
            expr = expr.flatten()
        gene_expr_list.append(expr)

    # Calculate joint score based on method
    if len(gene_expr_list) == 1:
        joint_score = gene_expr_list[0]
    elif score_method == "product":
        joint_score = np.prod(gene_expr_list, axis=0)
    elif score_method == "geometric_mean":
        joint_score = np.power(np.prod(gene_expr_list, axis=0), 1 / len(gene_expr_list))
    elif score_method == "sum":
        joint_score = np.sum(gene_expr_list, axis=0)
    else:
        raise ValueError(
            f"Unknown score_method '{score_method}'. "
            f"Available: 'product', 'geometric_mean', 'sum'"
        )

    # Handle negative values for KDE
    joint_score = np.clip(joint_score, 0, None)

    # Perform weighted kernel density estimation
    kde = KernelDensity(kernel=kernel, algorithm=algorithm, bandwidth=bandwidth)
    kde.fit(embedding, sample_weight=joint_score)

    # Calculate density scores
    log_density = kde.score_samples(embedding)
    density = np.exp(log_density)

    # Normalize to 0-1 if requested
    if normalize:
        density = (density - density.min()) / (density.max() - density.min())

    # Generate obs key name
    if len(gene_list) == 1:
        obs_key = f'{gene_list[0]}_density'
    elif len(gene_list) == 2:
        obs_key = f'{gene_list[0]}_{gene_list[1]}_coexpression'
    else:
        obs_key = f'{"_".join(gene_list[:2])}_coexpression'
    
    # Store in adata.obs for plotting with sc.pl.embedding
    adata.obs[obs_key] = density

    # Generate title if not provided
    if title is None:
        if len(gene_list) == 1:
            title = f"{gene_list[0]} Density"
        elif len(gene_list) == 2:
            title = f"{gene_list[0]}+{gene_list[1]} Co-expression Density"
        else:
            title = f"{'+'.join(gene_list[:2])}... Co-expression Density"

    # Create figure and axes
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Build kwargs for sc.pl.embedding
    plot_kwargs = {
        'color': obs_key,
        'frameon': frameon_value,
        'show': False,
        'ax': ax,
        'cmap': cmap,
        'title': title,
    }
    # Add additional kwargs
    plot_kwargs.update(kwargs)

    # Use sc.pl.embedding to plot
    sc.pl.embedding(adata, basis=basis_key, **plot_kwargs)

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


def gene_density_heatmap(
    adata: AnnData,
    genes: List[str],
    basis: str = "umap",
    score_method: str = "geometric_mean",
    bandwidth: float = 1.0,
    kernel: str = "gaussian",
    algorithm: str = "kd_tree",
    normalize: bool = True,
    obsm_key: Optional[str] = None,
    figsize: Tuple[float, float] = (5, 4),
    ncol: int = 3,
    mini_axis: bool = True,
    show_arrow: bool = True,
    axis_label_fontsize: int = 12,
    spines_line_width: float = 1.5,
    spine_total_pt: float = 60,
    cross_ratio: float = 0.2,
    frameon: bool = True,
    cmap: str = "magma",
    save: Optional[str] = None,
    show: bool = True,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Plot multiple gene co-expression densities in a grid.

    This is a convenience function that creates a subplot grid
    for visualizing density patterns of multiple genes.

    Parameters:
        adata: AnnData object
        genes: List of gene names
        basis: Embedding to plot
        score_method: Method to combine gene expressions
        bandwidth: Bandwidth for KDE
        kernel: Kernel type for KDE
        algorithm: Algorithm for KDE
        normalize: Whether to normalize density to 0-1
        obsm_key: Custom key for embedding
        figsize: Figure size per subplot
        ncol: Number of columns in grid
        mini_axis: Use minimal axis style
        show_arrow: Show arrows on axis
        axis_label_fontsize: Font size for axis labels
        spines_line_width: Line width for axis lines
        spine_total_pt: Total axis length in points
        cross_ratio: Position of cross point
        frameon: Whether to show frame
        cmap: Colormap for density
        save: Filename to save plot
        show: Whether to show plot
        return_fig: Whether to return figure object
        **kwargs: Additional arguments passed to each subplot

    Returns:
        Figure object if return_fig=True, else None

    Examples:
        >>> import pysckit as pys
        >>>
        >>> # Plot multiple gene densities
        >>> pys.pl.gene_density_heatmap(
        >>>     adata,
        >>>     genes=['Gcg', 'Cldn3', 'Ins1', 'Mki67'],
        >>>     basis='umap',
        >>>     ncol=2
        >>> )
    """
    import matplotlib.pyplot as plt
    import math

    n_genes = len(genes)
    n_cols = min(ncol, n_genes)
    n_rows = math.ceil(n_genes / n_cols)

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

    # Plot each gene
    for ax, gene in zip(axes, genes):
        gene_embedding_density(
            adata=adata,
            genes=gene,
            basis=basis,
            score_method=score_method,
            bandwidth=bandwidth,
            kernel=kernel,
            algorithm=algorithm,
            normalize=normalize,
            obsm_key=obsm_key,
            figsize=figsize,
            mini_axis=mini_axis,
            show_arrow=show_arrow,
            axis_label_fontsize=axis_label_fontsize,
            spines_line_width=spines_line_width,
            spine_total_pt=spine_total_pt,
            cross_ratio=cross_ratio,
            frameon=frameon,
            cmap=cmap,
            show=False,
            ax=ax,
            **kwargs
        )

    # Hide extra axes
    for ax in axes[n_genes:]:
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
    

if __name__ == "__main__":
    import sys
    import os
    
    # Add parent directory to path for testing
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    import scanpy as sc
    
    # Example usage
    adata = sc.read_h5ad(r'D:\MyCode\Python\PyScKit\PyScKit_Draft\pysckit\datasets\pancreas_day15.h5ad')
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    
    gene_embedding_density(adata, genes=['Gcg', 'Cldn3'], basis='umap')
"""
Density visualization on embedding coordinates.
Separate functions for cell density and gene density visualization.
"""

from typing import List, Optional, Tuple, Union, Literal
import numpy as np
from anndata import AnnData
from matplotlib.axes import Axes
from sklearn.neighbors import KernelDensity
import scanpy as sc
import matplotlib.pyplot as plt
import math

from pysckit.plotting.dimplot import _apply_mini_axis_style
from pysckit import settings

settings = sc.settings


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
    # Normalize basis name
    basis_key = basis.replace('X_', '').lower()
    
    if not basis_key.startswith('X_'):
        obsm_key = f'X_{basis_key}'
    else:
        obsm_key = basis_key
        basis_key = basis_key.replace('X_', '')
    
    if obsm_key not in adata.obsm:
        raise ValueError(
            f"Embedding '{obsm_key}' not found in adata.obsm. "
            f"Available: {list(adata.obsm.keys())}"
        )
    
    embedding = adata.obsm[obsm_key]
    
    return embedding, obsm_key, basis_key


# ...existing code...

def cell_density_plot(
    adata: AnnData,
    basis: str = "umap",
    bandwidth: Union[float, Literal['scott', 'silverman']] = 1.0,
    kernel: Literal['gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine'] = 'gaussian',
    algorithm: Literal['kd_tree', 'ball_tree', 'auto'] = 'auto',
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
    
    # Helper function to compute KDE for a subset
    def compute_kde_for_subset(subset_indices):
        """Compute kernel density estimation for a subset of cells."""
        subset_embedding = embedding[subset_indices]
        weights = np.ones(len(subset_indices))
        kde = KernelDensity(kernel=kernel, algorithm=algorithm, bandwidth=bandwidth)
        kde.fit(subset_embedding, sample_weight=weights)
        log_density = kde.score_samples(subset_embedding)
        density = np.exp(log_density)
        
        if normalize:
            d_min, d_max = density.min(), density.max()
            if d_max > d_min:
                density = (density - d_min) / (d_max - d_min)
            else:
                density = np.zeros_like(density)
        
        return density
    
    # Helper function to plot density on axis
    def plot_density_on_ax(ax, density, subset_indices, plot_title, colorbar_label=colorbar_label):
        """Plot density on given axis for a subset."""
        # Store in adata.obs for plotting (temporary)
        obs_key = "cell_embedding_density_temp"
        adata.obs[obs_key] = np.nan  # Initialize with NaN
        adata.obs.iloc[subset_indices, adata.obs.columns.get_loc(obs_key)] = density
        
        sc.pl.embedding(
            adata, basis=obsm_key, color=obs_key,
            cmap=cmap, title=plot_title,
            show=False, ax=ax, frameon=frameon_value, **kwargs
        )
        
        if colorbar_label is None:
            colorbar_label = "Normalized Density"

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
        
        # Clean up temporary obs
        del adata.obs[obs_key]
    
    # Check if splitby is provided
    if splitby is None:
        # Single plot case
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        
        # Compute density for all cells
        density = compute_kde_for_subset(np.arange(embedding.shape[0]))
        plot_title = title if title is not None else "Cell Density"
        plot_density_on_ax(ax, density, np.arange(embedding.shape[0]), plot_title)
        
    else:
        # Split by groups
        if splitby not in adata.obs.columns:
            raise ValueError(f"Column '{splitby}' not found in adata.obs")
        
        groups = adata.obs[splitby].unique()
        n_groups = len(groups)
        n_cols = min(ncol, n_groups)
        n_rows = math.ceil(n_groups / n_cols)
        
        fig_width = figsize[0] * n_cols
        fig_height = figsize[1] * n_rows
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
        if n_groups > 1:
            axes = axes.flatten()
        else:
            axes = [axes]
        
        for i, group in enumerate(groups):
            subset_indices = adata.obs[splitby] == group
            subset_indices = subset_indices.values  # Convert to boolean array for indexing
            
            if subset_indices.sum() == 0:
                continue  # Skip empty groups
            
            density = compute_kde_for_subset(subset_indices)
            plot_title = f"{group} Density" if title is None else f"{title} - {group}"
            plot_density_on_ax(axes[i], density, subset_indices, plot_title)
        
        # Hide unused axes
        for i in range(n_groups, len(axes)):
            axes[i].set_visible(False)
    
    plt.tight_layout()
    
    # Save/show
    if save:
        fig.savefig(save, dpi=settings.figure_dpi, bbox_inches='tight')
    if show:
        plt.show()
    
    return fig if return_fig else None



def gene_density_plot(
    adata: AnnData,
    genes: Union[str, List[str]],
    basis: str = "umap",
    layer: Optional[str] = None,
    joint: bool = False,
    only_jointed: bool = False,
    score_method: Literal['product', 'geometric_mean', 'sum'] = 'geometric_mean',
    bandwidth: Union[float, Literal['scott', 'silverman']] = 1.0,
    kernel: Literal['gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine'] = 'gaussian',
    algorithm: Literal['kd_tree', 'ball_tree', 'auto'] = 'auto',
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
    
    import matplotlib.pyplot as plt
    
    # Get embedding coordinates
    embedding, obsm_key, basis_key = _get_embedding(adata, basis)
    
    # Parse genes
    gene_list = [genes] if isinstance(genes, str) else list(genes)
    
    # Validate genes
    for gene in gene_list:
        if gene not in adata.var_names:
            raise ValueError(f"Gene '{gene}' not found in adata.var_names")
    
    # Extract frameon from kwargs to avoid conflict
    frameon_value = kwargs.pop('frameon', frameon)
    
    # Helper function to get gene expression weights
    def get_gene_weights(gene_name):
        """Extract gene expression values."""
        if layer is None:
            expr = adata[:, gene_name].X
        else:
            if layer not in adata.layers:
                raise ValueError(f"Layer '{layer}' not found in adata.layers")
            expr = adata.layers[layer][:, gene_name]
        if hasattr(expr, 'toarray'):
            expr = expr.toarray().flatten()
        else:
            expr = np.asarray(expr).flatten()
        return expr
    
    # Helper function to compute KDE
    def compute_kde(weights):
        """Compute kernel density estimation with given weights."""
        kde = KernelDensity(kernel=kernel, algorithm=algorithm, bandwidth=bandwidth)
        kde.fit(embedding, sample_weight=weights)
        log_density = kde.score_samples(embedding)
        density = np.exp(log_density)
        
        if normalize:
            d_min, d_max = density.min(), density.max()
            if d_max > d_min:
                density = (density - d_min) / (d_max - d_min)
            else:
                density = np.zeros_like(density)
        
        return density
    
    # Helper function to compute joint weights
    def compute_joint_weights():
        """Compute combined gene expression weights."""
        weights_list = [get_gene_weights(g) for g in gene_list]

        label = '_'.join(gene_list)
        
        if score_method == 'product':
            combined = np.prod(weights_list, axis=0)
        elif score_method == 'geometric_mean':
            combined = np.power(np.prod(weights_list, axis=0), 1.0 / len(weights_list))
        elif score_method == 'sum':
            combined = np.sum(weights_list, axis=0)
        else:
            raise ValueError(f"Unknown score_method '{score_method}'")
        return combined, label
    
    # Helper function to plot single density
    def plot_density_on_ax(ax, density, label,
                           plot_title:Optional[str] = None,
                           colorbar_label: Optional[str] = None):
        """Plot density on given axis."""
        # Create unique obs key
        obs_key = f"gene_density_{hash(label) % 100000}__"
        adata.obs[obs_key] = density

        sc.pl.embedding(
            adata, basis=obsm_key, color=obs_key,
            cmap=cmap, title=plot_title if plot_title else label,
            show=False, ax=ax, frameon=frameon_value,**kwargs
        )

        if colorbar_label is None:
            colorbar_label = "Normalized Density"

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
        
        # Clean up temporary obs
        del adata.obs[obs_key]
    
    # Determine what to plot
    single_gene = len(gene_list) == 1
    
    # Case 1: Single gene
    if single_gene:
        # joint and only_jointed have no meaning for single gene
        weights = get_gene_weights(gene_list[0])
        density = compute_kde(weights)
        
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        
        plot_title = title if title else f"{gene_list[0]} Density"
        plot_density_on_ax(ax, density, gene_list[0], plot_title)
        
    # Case 2: Multiple genes, joint=False -> plot each gene separately
    elif not joint:
        n_genes = len(gene_list)
        n_cols = min(ncol, n_genes)
        n_rows = math.ceil(n_genes / n_cols)
        
        fig_width = figsize[0] * n_cols
        fig_height = figsize[1] * n_rows
        
        if n_genes > 1:
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
            axes = axes.flatten()
        else:
            fig, ax_single = plt.subplots(figsize=figsize)
            axes = [ax_single]
        
        for i, gene in enumerate(gene_list):
            weights = get_gene_weights(gene)
            density = compute_kde(weights)
            plot_density_on_ax(axes[i], density, gene, f"{gene} Density")
        
        # Hide unused axes
        for i in range(len(gene_list), len(axes)):
            axes[i].set_visible(False)
        
    # Case 3: Multiple genes, joint=True, only_jointed=True -> only joint density
    elif joint and only_jointed:
        joint_weights, joint_label = compute_joint_weights()
        density = compute_kde(joint_weights)
        
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        
        plot_title = title if title else f"Joint Density: {joint_label}"
        plot_density_on_ax(ax, density, joint_label, plot_title)
        
    # Case 4: Multiple genes, joint=True, only_jointed=False -> individual + joint
    elif joint and not only_jointed:
        n_genes = len(gene_list)
        n_plots = n_genes + 1  # individual genes + joint density
        n_cols = min(ncol, n_plots)
        n_rows = math.ceil(n_plots / n_cols)
        
        fig_width = figsize[0] * n_cols
        fig_height = figsize[1] * n_rows
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
        axes = axes.flatten() if n_plots > 1 else [axes]
        
        plot_idx = 0
        
        # Plot individual gene densities
        for gene in gene_list:
            weights = get_gene_weights(gene)
            density = compute_kde(weights)
            plot_density_on_ax(axes[plot_idx], density, gene, f"{gene}")
            plot_idx += 1
        
        # Plot joint density
        joint_weights, joint_label = compute_joint_weights()
        joint_density = compute_kde(joint_weights)
        
        joint_title = f"Joint: {joint_label}"
        if title:
            joint_title = title
            
        plot_density_on_ax(axes[plot_idx], joint_density, joint_label, joint_title)
        plot_idx += 1
        
        # Hide unused axes
        for i in range(plot_idx, len(axes)):
            axes[i].set_visible(False)
    
    plt.tight_layout()
    
    # Save/show
    if save:
        fig.savefig(save, dpi=settings.figure_dpi, bbox_inches='tight')
    if show:
        plt.show()
    
    return fig if return_fig else None




if __name__ == "__main__":
    """
    Example usage of cell_density_plot and gene_density_plot functions.
    """
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Load example data
    adata = sc.read_h5ad(r'D:\MyCode\Python\PyScKit\PyScKit_Draft\pysckit\datasets\pancreas_day15.h5ad')
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    
    print("=" * 60)
    print("Example 1: Cell density plot")
    print("=" * 60)
    cell_density_plot(adata, basis='umap', bandwidth=1.0)
    
    print("\n" + "=" * 60)
    print("Example 2: Single gene density")
    print("=" * 60)
    gene_density_plot(adata, genes='Gcg', basis='umap', bandwidth=1.0)
    
    print("\n" + "=" * 60)
    print("Example 3: Multiple genes, joint=False (separate plots)")
    print("=" * 60)
    gene_density_plot(adata, genes=['Gcg', 'Ins1', 'Mki67'], 
                     basis='umap', joint=False, ncol=2)
    
    print("\n" + "=" * 60)
    print("Example 4: Multiple genes, joint=True, only_jointed=True")
    print("=" * 60)
    gene_density_plot(adata, genes=['Gcg', 'Ins1', 'Mki67'], 
                     basis='umap', joint=True, only_jointed=True,
                     score_method='geometric_mean', bandwidth=1.5)
    
    print("\n" + "=" * 60)
    print("Example 5: Multiple genes, joint=True, only_jointed=False")
    print("=" * 60)
    gene_density_plot(adata, genes=['Gcg', 'Ins1', 'Mki67'], 
                     basis='umap', joint=True, only_jointed=False,
                     score_method='product', bandwidth=1.5, ncol=4)
    
    print("\n" + "=" * 60)
    print("Example 6: Co-expression of two genes")
    print("=" * 60)
    gene_density_plot(adata, genes=['Gcg', 'Cldn3'], 
                     basis='umap', joint=True, only_jointed=True,
                     score_method='product', cmap='viridis')
    
    print("\n" + "=" * 60)
    print("Example 7: Cell density with mini_axis style")
    print("=" * 60)
    cell_density_plot(adata, basis='umap', bandwidth=1.0, 
                     mini_axis=True, frameon=False)
    
    print("\n" + "=" * 60)
    print("Example 8: Return figure for further customization")
    print("=" * 60)
    fig = gene_density_plot(
        adata, genes=['Gcg', 'Ins1'], basis='umap',
        joint=True, only_jointed=True,
        bandwidth=1.0, return_fig=True, show=False
    )
    plt.show()
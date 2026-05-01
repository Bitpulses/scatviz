"""
Density visualization on embedding coordinates.
Supports both cell density and gene expression weighted density.
"""

from typing import List, Optional, Tuple, Union, Literal
import numpy as np
from anndata import AnnData
from matplotlib.axes import Axes
from sklearn.neighbors import KernelDensity
import scanpy as sc
settings = sc.settings
import matplotlib.pyplot as plt


def embedding_density(
    adata: AnnData,
    basis: str = "umap",
    genes: Optional[Union[str, List[str]]] = None,
    mode: Literal['cell', 'gene'] = 'gene',
    bandwidth: float = 1.0,
    cmap: str = "magma",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (5, 4),
    save: Optional[str] = None,
    show: bool = True,
    return_fig: bool = False,
    ax: Optional[Axes] = None,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Plot density on embedding coordinates.
    
    Supports two modes:
    - 'cell': Cell density (uniform weights, same as sc.pl.embedding_density)
    - 'gene': Gene expression weighted density (uses gene expression as KDE weights)
    
    Parameters:
        adata: AnnData object
        basis: Embedding to use ('umap', 'pca', 'tsne')
        genes: Gene name(s) for 'gene' mode. Multiple genes use product of expressions.
        mode: Density mode ('cell' or 'gene')
        bandwidth: Bandwidth for kernel density estimation
        cmap: Colormap for density
        title: Plot title (auto-generated if None)
        figsize: Figure size (width, height)
        save: Path to save figure
        show: Whether to display figure
        return_fig: Whether to return figure object
        ax: Existing matplotlib axes to plot on
        
    Returns:
        Figure if return_fig=True, else None
        
    Examples:
        >>> # Cell density (like sc.pl.embedding_density)
        >>> embedding_density(adata, basis='umap', mode='cell')
        >>> 
        >>> # Single gene density
        >>> embedding_density(adata, genes='Gcg', mode='gene')
        >>> 
        >>> # Co-expression density
        >>> embedding_density(adata, genes=['Gcg', 'Ins1'], mode='gene')
    """
    # Get embedding coordinates
    basis_key = f'X_{basis.replace("X_", "").lower()}'
    if basis_key not in adata.obsm:
        raise ValueError(f"Embedding '{basis_key}' not found in adata.obsm")
    embedding = adata.obsm[basis_key]
    
    # Compute weights based on mode
    if mode == 'cell':
        weights = np.ones(embedding.shape[0])  # uniform weights
        label = 'Cell'
    elif mode == 'gene':
        if genes is None:
            raise ValueError("'genes' parameter required for 'gene' mode")
        
        gene_list = [genes] if isinstance(genes, str) else list(genes)
        weights = []
        for gene in gene_list:
            expr = adata[:, gene].X
            expr = expr.toarray().flatten() if hasattr(expr, 'toarray') else np.asarray(expr).flatten()
            weights.append(expr)
        
        weights = np.clip(np.prod(weights, axis=0) if len(weights) > 1 else weights[0], 0, None)
        label = ' + '.join(gene_list)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'cell' or 'gene'")
    
    # Kernel density estimation
    kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
    kde.fit(embedding, sample_weight=weights)
    density = np.exp(kde.score_samples(embedding))
    density = (density - density.min()) / (density.max() - density.min())
    
    # Store density
    obs_key = f"__density_{label.replace(' ', '_').replace('+', '_')}"
    adata.obs[obs_key] = density
    
    # Create plot
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    if title is None:
        title = f"{label} density"
    
    # Plot density on embedding
    sc.pl.embedding(adata, basis=basis_key, color=obs_key, cmap=cmap,
                    title=title, show=False, ax=ax, **kwargs)
    
    # Style axes
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f'{basis.upper()}1')
    ax.set_ylabel(f'{basis.upper()}2')
    
    # Save/show
    if save:
        fig.savefig(save, dpi=settings.figure_dpi, bbox_inches='tight')
    if show:
        plt.tight_layout()
        plt.show()
    
    return fig if return_fig else None


if __name__ == "__main__":
    """
    Example usage of embedding_density function.
    """
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Load example data
    adata = sc.read_h5ad(r'D:\MyCode\Python\PyScKit\PyScKit_Draft\pysckit\datasets\pancreas_day15.h5ad')
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    
    print("=" * 60)
    print("Example 1: Cell density on UMAP")
    print("=" * 60)
    embedding_density(adata, basis='umap', mode='cell', bandwidth=1.0)
    
    print("\n" + "=" * 60)
    print("Example 2: Single gene density on UMAP")
    print("=" * 60)
    embedding_density(adata, basis='umap', genes='Gcg', mode='gene', bandwidth=1.0)
    
    print("\n" + "=" * 60)
    print("Example 3: Co-expression density (product of two genes)")
    print("=" * 60)
    embedding_density(adata, basis='umap', genes=['Gcg', 'Cldn3'], mode='gene', bandwidth=2.0)
    
    print("\n" + "=" * 60)
    print("Example 4: Custom styling")
    print("=" * 60)
    embedding_density(
        adata, 
        basis='umap', 
        genes=['Gcg', 'Ins1'], 
        mode='gene',
        bandwidth=1.5,
        cmap='viridis',
        figsize=(6, 5),
        title='Gcg + Ins1 Co-expression',
        frameon=False
    )
    
    print("\n" + "=" * 60)
    print("Example 5: Return figure for further customization")
    print("=" * 60)
    fig = embedding_density(
        adata, 
        basis='umap', 
        genes='Mki67', 
        mode='gene',
        bandwidth=1.0,
        return_fig=True,
        show=False
    )
    fig.suptitle('Custom Super Title', fontsize=16, fontweight='bold')
    plt.show()
    
    print("\n" + "=" * 60)
    print("Example 6: Save to file")
    print("=" * 60)
    embedding_density(
        adata, 
        basis='umap', 
        genes=['Gcg', 'Cldn3'], 
        mode='gene',
        bandwidth=1.5,
        save='gene_coexpression_density.png',
        show=False
    )
    print("Saved to 'gene_coexpression_density.png'")
    
    print("\n" + "=" * 60)
    print("Example 7: Cell density vs Gene density comparison")
    print("=" * 60)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    embedding_density(
        adata, basis='umap', mode='cell', 
        bandwidth=1.0, ax=ax1, show=False
    )
    
    embedding_density(
        adata, basis='umap', genes='Gcg', mode='gene', 
        bandwidth=1.0, ax=ax2, show=False
    )
    
    fig.suptitle('Cell Density vs Gene Density', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
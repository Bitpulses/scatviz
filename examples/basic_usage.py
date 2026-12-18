"""
Basic usage example for scatviz

This example demonstrates the basic functionality of scatviz
for single-cell RNA-seq data analysis and visualization.
"""

import scatviz as pys
import scanpy as sc

# Load example data
print("Loading data...")
adata = sc.datasets.pbmc3k()

# Basic preprocessing
print("Preprocessing...")
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# Identify highly variable genes
sc.pp.highly_variable_genes(adata, n_top_genes=2000)

# Dimensionality reduction
print("Computing PCA...")
sc.tl.pca(adata, n_comps=50)

print("Computing neighbors...")
sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)

print("Computing UMAP...")
sc.tl.umap(adata)

# Clustering
print("Clustering...")
sc.tl.leiden(adata, resolution=0.5)

# Visualization with scatviz
print("Creating visualizations...")

# 1. UMAP plot colored by cluster
pys.pl.dimplot(
    adata,
    color='leiden',
    basis='umap',
    title='PBMC 3k - Clusters',
    save='umap_clusters.pdf'
)

# 2. UMAP plot with multiple genes
marker_genes = [g for g in ['CD4', 'CD8A', 'CD19', 'CD14'] if g in adata.var_names]
if not marker_genes:
    marker_genes = adata.var_names[adata.var['highly_variable']][:4].tolist()
pys.pl.dimplot(
    adata,
    color=marker_genes,
    basis='umap',
    ncol=2,
    cmap='Reds',
    save='umap_markers.pdf'
)

# 3. Violin plot for marker genes
pys.pl.violin(
    adata,
    var_names=marker_genes,
    groupby='leiden',
    rotation=45,
    save='violin_markers.pdf'
)

# 4. Dot plot
pys.pl.dotplot(
    adata,
    var_names=marker_genes,
    groupby='leiden',
    save='dotplot_markers.pdf'
)

# 5. Heatmap
pys.pl.heatmap(
    adata,
    var_names=marker_genes,
    groupby='leiden',
    standard_scale='var',
    save='heatmap_markers.pdf'
)

# Differential expression analysis
print("Finding markers...")
markers = pys.tl.find_markers(
    adata,
    groupby='leiden',
    log2fc_min=0.25,
    pval_cutoff=0.05,
    copy=True,
)

# Save markers to file
markers.to_csv('cluster_markers.csv')

# Score genes
print("Scoring genes...")
t_cell_genes = ['CD3E', 'CD3D', 'CD4', 'CD8A']
sc.tl.score_genes(adata, [g for g in t_cell_genes if g in adata.var_names], score_name='t_cell_score')

# Visualize scores
pys.pl.dimplot(
    adata,
    color='t_cell_score',
    basis='umap',
    cmap='Reds',
    title='T Cell Score',
    save='umap_tcell_score.pdf'
)

print("Analysis complete!")
print(f"Total cells: {adata.n_obs}")
print(f"Total genes: {adata.n_vars}")
print(f"Number of clusters: {len(adata.obs['leiden'].unique())}")

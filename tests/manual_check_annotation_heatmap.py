"""
Test the refactored annotation_heatmap module
Output both PDF and PNG formats
"""
import os
import warnings
from pathlib import Path

import scanpy as sc
import pandas as pd
import scatviz as pys
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')


DATA_DIR = Path(__file__).resolve().parents[1] / 'scatviz' / 'datasets'
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'test_outs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("Testing refactored annotation_heatmap")
print("=" * 60)

print("\nLoading data...")
adata = sc.read_h5ad(DATA_DIR / 'pancreas_day15.h5ad')
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

markers = pd.read_csv(DATA_DIR / 'markers.csv')

# ========== list ==========
top_markers = markers[markers['pvals_adj'] < 0.05] \
    .groupby('group') \
    .apply(lambda x: x.nlargest(10, 'logfoldchanges'), include_groups=True) \
    .reset_index(drop=True) \
    .drop_duplicates(subset=['names'], keep='first')

gene_list = top_markers['names'].drop_duplicates().tolist()
print(f"Total {len(gene_list)} Genes")

# ========== group gene ==========
gene_to_group = dict(zip(top_markers['names'], top_markers['group']))
gene_groups_series = pd.Series(
    [gene_to_group[g] for g in gene_list],
    index=gene_list
)

def save_figure(name):
    pdf_path = os.path.join(OUTPUT_DIR, f"{name}.pdf")
    png_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {pdf_path} and {png_path}")

# ========== Test 1: Basic usage ==========
print("\nTest 1: Basic usage")

hm = pys.pl.AnnotationHeatmap(
    adata, 
    genes=gene_list, 
    groupby='clusters',
    standard_scale='gene',
    aggregate='mean'
)
hm.add_column_annotation(columns=['clusters'])
hm.add_row_annotation(gene_groups=gene_groups_series)
hm.plot(
    figsize=(8, 10),
    row_cluster=False,
    col_cluster=True,
    col_dendrogram=True,
    row_split=True,
    row_split_gap=1,
    col_split=2,
    col_split_gap=1,
    vmin=-2, vmax=2, center=0,
    cmap='RdBu_r',
    show_rownames=True,
    row_names_side='left',
    label="Scaled Expr",
    show=False, 
    return_fig=True
)
save_figure("test_refactored_basic")

# ========== Test 2: Using convenience function ==========
print("\nTest 2: Using convenience function")

pys.pl.annotation_heatmap(
    adata, 
    genes=gene_list, 
    groupby='clusters',
    markers=top_markers,
    gene_groupby='group',
    standard_scale='gene',
    aggregate='mean',
    col_annotations=['clusters'],
    row_annotation=gene_groups_series,
    row_cluster=False,
    col_cluster=True,
    col_dendrogram=True,
    row_split=True,
    row_split_gap=1,
    col_split=2,
    col_split_gap=1,
    vmin=-2, vmax=2, center=0,
    cmap='RdBu_r',
    show_rownames=True,
    row_names_side='left',
    label="Scaled Expr",
    show=False, 
    return_fig=True
)
save_figure("test_refactored_convenience")

# ========== Test 3: With row clustering ==========
print("\nTest 3: With row clustering")

hm = pys.pl.AnnotationHeatmap(
    adata, 
    genes=gene_list[:30], 
    groupby='clusters',
    standard_scale='gene',
    aggregate='mean'
)
hm.add_column_annotation(columns=['clusters'])
hm.add_row_annotation(gene_groups=gene_groups_series[gene_list[:30]])
hm.plot(
    figsize=(10, 12),
    row_cluster=True,
    col_cluster=False,
    row_dendrogram=True,
    col_dendrogram=False,
    row_split=False,
    vmin=-2, vmax=2, center=0,
    cmap='RdBu_r',
    show_rownames=True,
    row_names_side='left',
    label="Scaled Expr",
    show=False, 
    return_fig=True
)
save_figure("test_refactored_clustered")

# ========== Test 4: User's exact code style ==========
print("\nTest 4: User's exact code style")

hm = pys.pl.AnnotationHeatmap(
    adata, 
    genes=gene_list, 
    groupby='clusters',
    standard_scale='gene',
    aggregate=None
)
hm.add_column_annotation(columns=['clusters','S_score','G2M_score'])
hm.add_row_annotation(gene_groups=gene_groups_series)
hm.plot(
    figsize=(8, 10),
    row_cluster=False,
    col_cluster=True,
    col_dendrogram=True,
    row_split=True,
    row_split_gap=1,
    col_split=2,
    col_split_gap=1,
    vmin=-2, vmax=2, center=0,
    cmap='RdBu_r',
    show_rownames=True,
    row_names_side='left',
    label="Scaled Expr",
    show=False, 
    return_fig=True
)
save_figure("test_refactored_user_style")

print("\n" + "=" * 60)
print("All tests completed successfully!")
print("=" * 60)

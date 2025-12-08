# pysckit

A Python toolkit for single-cell RNA sequencing data analysis.

## Description

pysckit is a comprehensive toolkit designed for the analysis of single-cell RNA sequencing data. It provides a set of utilities and functions that complement existing tools like Scanpy, with a focus on ease of use and reproducibility.

## Installation

To install pysckit, you can use pip:

```bash
pip install pysckit
```

Or for development installation:

```bash
pip install -e .
```

## Features

- Integration with Scanpy and AnnData data structures
- Advanced plotting capabilities for single-cell data visualization:
  - UMAP plots
  - t-SNE plots
  - Scatter plots
  - Dot plots
  - Heatmaps
- Utility functions for common single-cell analysis tasks:
  - Differential gene expression analysis
  - Gene filtering based on statistical thresholds
- Reproducible workflows

## Modules

### Plotting Module (`pysckit.pl`)

The plotting module provides various visualization functions:

- `umap()`: Create UMAP embeddings
- `ptsne()`: Create t-SNE embeddings
- `scatterplot()`: Create scatter plots
- `dotplot()`: Create dot plots for gene expression
- `heatmap()`: Create heatmaps for gene expression

### Tools Module (`pysckit.tl`)

The tools module provides analytical functions:

- `compute_de_genes()`: Compute differential expression genes between cell groups
- `filter_de_genes()`: Filter differential expression genes based on thresholds

## Usage

```python
import anndata
import pysckit as pys

# Load data
adata = anndata.read_h5ad('data.h5ad')

# Plotting
pys.pl.umap(adata, color='cell_type')
pys.pl.sne(adata, color='cell_type')
pys.pl.dotplot(adata, var_names=['Gene1', 'Gene2'], groupby='cell_type')

# Differential expression analysis
de_results = pys.tl.compute_de_genes(adata, groupby='cell_type')
filtered_genes = pys.tl.filter_de_genes(de_results, logfc_threshold=1.0, pval_threshold=0.05)
```

## Dependencies

- Python >= 3.8
- numpy
- pandas
- scanpy
- anndata
- matplotlib
- seaborn

## License

This project is licensed under the MIT License - see the LICENSE file for details.

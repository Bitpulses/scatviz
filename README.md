# PySckit ( Under development )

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

-`umap()`: Create UMAP embeddings

-`tsne()`: Create t-SNE embeddings

-`scatterplot()`: Create scatter plots

-`dotplot()`: Create dot plots for gene expression

-`heatmap()`: Create heatmaps for gene expression

### Tools Module (`pysckit.tl`)

The tools module provides analytical functions:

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

```

## Dependencies

- Python >= 3.14

## License

This project is licensed under the MIT License - see the LICENSE file for details.

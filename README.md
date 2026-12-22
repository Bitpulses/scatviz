# ScVizTK (Single-Cell Visualization Toolkit) [Under Development!]

**A comprehensive Python toolkit for single-cell RNA sequencing data analysis and visualization.**

[![Python Version](<https://img.shields.io/badge/python-%3E%3D3.10-blue.svg>)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Overview

ScVizTK is a powerful and flexible Python package designed for analyzing and visualizing single-cell RNA sequencing (scRNA-seq) data. Built on top of [AnnData](https://anndata.readthedocs.io/) and compatible with [Scanpy](https://scanpy.readthedocs.io/), scviztk provides:

- **Publication-quality figures** with enhanced aesthetics and customization
- **Seamless integration** with existing scRNA-seq workflows
- **Consistent API** following Scanpy conventions for easy adoption

Whether you're exploring cell clusters, analyzing differential expression, or creating figures for publication, scviztk offers intuitive and aesthetically pleasing solutions.

---

## Key Features

### 📊 Comprehensive Visualization

- **Dimensionality Reduction**: UMAP, t-SNE, PCA with publication-quality minimal axis styling
- **Gene Expression**: Violin plots, heatmaps, dot plots, matrix plots, tracks plots
- **Differential Expression**: Volcano plots (single and multi-group), DEG differential percentage plots
- **Cell Transitions**: Sankey diagrams for cell type transitions
- **Advanced Plots**: Stacked violin plots, annotated heatmaps, cell composition plots

### 🎨 Publication-Ready Aesthetics

- Enhanced legend with cell counts
- Minimal axis styling with physical unit positioning
- Customizable color schemes and gradients
- Support for PDF and PNG output formats

### 🔧 Flexible API

- Both function-based and class-based interfaces
- Chainable method calls for complex customizations
- Global settings for consistent styling across plots

### 🔄 Scanpy Compatible

- Drop-in replacement for many Scanpy visualization functions
- Works with existing Scanpy preprocessing and analysis pipelines
- No need to change your existing workflows

---

## Installation

### From Source

```bash
git clone https://github.com/Bitpulses/scviztk.git
cd scviztk
pip install -e .
```

### Dependencies

scviztk requires the following packages (automatically installed):

- `anndata>=0.9.0`
- `numpy>=1.23.0`
- `pandas>=1.5.0`
- `scipy>=1.9.0`
- `matplotlib>=3.6.0`
- `seaborn>=0.12.0`
- `scanpy>=1.9.0`
- `scikit-learn>=1.1.0`

**Optional dependencies:**

- `PyComplexHeatmap` - Required for `annotation_heatmap`
- `adjustText` - Optional, for improved text placement in volcano plots

---

## Quick Start

```python
import scviztk as scv
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt

# load example data
adata = scv.datasets.load_example_data()

# add group annotation
adata.obs["group"] = np.random.choice(
    [f"group_{i+1}" for i in range(6)],
    size=adata.n_obs
)

# preprocess data
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata

# Visualize with scviztk
scv.pl.dimplot(
        adata,
        figsize=(4, 3),
        color='clusters',
        basis='umap',
        mini_axis=False,
        frameon=False,
        palette='Set2',
        show_arrow=False,
        show=False
    )

plt.savefig('../figures/umap_clusters.png', dpi=300, bbox_inches='tight')
plt.show()
```

---

## Module Overview

scviztk follows Scanpy's API convention with four main modules:

### Plotting Module (`scv.pl`)

Comprehensive visualization functions for single-cell data.

#### 1. Dimensionality Reduction

| Function               | Description                                            |
| ---------------------- | ------------------------------------------------------ |
| [`dimplot`](#dimplot) | Scatter plots in reduced dimensions (UMAP, t-SNE, PCA) |

**Key Features:**

- Minimal axis styling with arrows and physical unit positioning
- Enhanced legend showing cell counts per category
- Support for `splitby` to create faceted plots
- Customizable colors for categorical and continuous annotations

```python
# Basic usage
## Fig1

scv.pl.dimplot(
        adata,
        figsize=(4, 3),
        color='clusters',
        basis='umap',
        mini_axis=False,
        frameon=False,
        palette='Set2',
        show_arrow=False,
        show=True)
```

```python
# mini_axis
## fig2
scv.pl.dimplot(
        adata,
        figsize=(4, 3),
        color='clusters',
        basis='umap',
        mini_axis=True,
         palette='Set2',
        show_arrow=False,
        show=True)
```

```python
# mini_axis and show_arrow
## fig3
scv.pl.dimplot(
        adata,
        figsize=(4, 3),
        color='clusters',
        basis='umap',
        mini_axis=True,
         palette='Set2',
        show_arrow=True,
        show=True)
```

```python
## Fig4
# Without minimal axis style
scv.pl.dimplot(adata, color='clusters', basis='umap', figsize=(3, 3), mini_axis=False,show=False)
plt.savefig('../umap_clusters_raw.png', dpi=300, bbox_inches='tight')
plt.show()
```

![](figures/umap_clusters_mini_axis.png)

```python
# Split by group
scv.pl.dimplot(
        adata,
        color='clusters',
        splitby='group',
        figsize=(5, 3),
        basis='umap',
        palette='Set2',
        ncol = 3,
        mini_axis=True,
        show_arrow=False,
        show=True
    )
```

![](figures/umap_clusters_splitby_group.png)

#### 2. Gene Expression Visualization

| Function                             | Description                                | Return Type       |
| ------------------------------------ | ------------------------------------------ | ----------------- |
| [`violin`](#violin)                 | Violin plots with optional boxplot overlay | `plt.Figure`    |
| [`heatmap`](#heatmap)               | Heatmaps of gene expression                | `plt.Figure`    |
| [`dotplot`](#dotplot)               | Dot plots (expression + cell fraction)     | `DotPlot`       |
| [`stacked_violin`](#stacked_violin) | Stacked violin plots using seaborn         | `sns.FacetGrid` |
| [`matrixplot`](#matrixplot)         | Compact matrix-style visualization         | `plt.Figure`    |
| [`tracksplot`](#tracksplot)         | Filled area plots for expression trends    | `plt.Figure`    |

---

#### 3. Cell Composition Plot

##### Cell Number & Ratio Plot

Visualize cell type composition across groups.

```python
# Count plot
scv.pl.cell_composition_plot(
    adata,
    groupby='sample',
    plot_type='count'
)

# Stacked percentage plot (two keys: outer group, inner group)
scv.pl.cell_composition_plot(
    adata,
    groupby=['sample', 'cell_type'],
    plot_type='stacked',
    percentage=True
)

# Flow plot with smooth curves
scv.pl.cell_composition_plot(
    adata,
    groupby=['timepoint', 'cell_type'],
    plot_type='flow',
    smooth=True,
    curvature=3.0
)


# Convenience wrappers
scv.pl.barplot(adata, groupby='sample')
scv.pl.stacked_barplot(
    adata,
    groupby=['sample', 'cell_type'],
    percentage=True
)
```

<div style="display: flex; justify-content: space-between;">
  <img src="figures/cell_composition_plots.png" width="100%">
</div>

##### Sankey Plot

Visualize cell type transitions between two categorical variables.

```python
# Create Sankey plot
scv.pl.sankeyplot(adata,left_col="group",right_col="clusters",show_flow_edge=True,show=False)
plt.savefig('sankey_plot_group_to_clusters.png', dpi=300, bbox_inches='tight')
plt.show()
```

![](figures/sankey_plot_group_to_clusters.png)

### 4. Gene Expression Plot

##### Violin Plot

Enhanced violin plots with boxplot overlay and gradient background.

```python
scv.pl.violin(
    adata,
    var_names=['Gcg','Pyy','Ttr','Iapp','Gnas','Rbp4','Slc38a5','Slc25a5','Tmem27','Pcsk1n'],
    groupby='leiden',
    add_boxplot=True,      # Overlay boxplots
    add_bgfill=True,       # Gradient background
    spine_color='black',
    stripplot=True,
    jitter=0.4
)
```

![](figures/multiple_genes_violin.png)

##### Annotation Heatmap

Gene expression heatmaps with optional dendrogram.

```python

hm = scv.pl.AnnotationHeatmap(
    adata, 
    genes=gene_list, 
    groupby='clusters',
    standard_scale='gene',
    aggregate=None,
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
    show=True, 
    return_fig=True
)
```

##### Dot Plot

Dot plots showing mean expression (color) and cell fraction (size).

```python
scv.pl.dotplot(adata,
               var_names=top_markers['names'].tolist(),
               groupby='clusters',
               dot_shape='D',
               standard_scale='var',
               cmap='RdBu_r',
               show=False,
               figsize=(16, 4))
plt.savefig('dotplot_top_markers.png', dpi=300, bbox_inches='tight')
plt.show()
```

![](figures/dotplot_top_markers.png)

##### Stacked Violin

Compact stacked violin plots using seaborn FacetGrid.

```python
scv.pl.stacked_violin(
    adata,
    keys =gene_list[:9],
    bg_mode='row',bg_alpha=0.2,
    palette='tab10',
    groupby='clusters',
    swap_axes=False,figsize=(4,6))
plt.savefig('multiple_genes_stacked_violin.png', dpi=300, bbox_inches='tight')
plt.show()
```

![](figures/multiple_gene_stackedviolin.png)

##### Gene Eexpression Embedding

Visualize gene expression on dimensionality reduction embeddings.

```python
scv.pl.gene_density_plot(adata, genes=['Dbi', 'Cldn3'], 
                    basis='umap', joint=True, only_jointed=False,
                    score_method='geometric_mean', cmap='viridis',show=False)

plt.savefig('gene_density_plot_geometric_mean.png', dpi=300, bbox_inches='tight')
plt.show()
```

![](figures/gene_density_plot_geometric_mean.png)

---

#### 3. Differential Expression Visualization

| Function                                     | Description                       | Return Type          |
| -------------------------------------------- | --------------------------------- | -------------------- |
| [`volcanoplot`](#volcanoplot)               | Volcano plots for DE analysis     | `VolcanoPlot`      |
| [`group_volcano_plot`](#group_volcano_plot) | Multi-group volcano plots         | `GroupVolcanoPlot` |
| [`deg_diffpct_plot`](#deg_diffpct_plot)     | DEG differential percentage plots | `DegDiffPctPlot`   |

##### Volcano Plot

Publication-ready volcano plots with automatic annotation.

```python
# Single group
markers = scv.tl.find_markers(adata, groupby='leiden', groups=['0'])
vp = scv.pl.VolcanoPlot(markers)
vp.style(up_color='firebrick', dn_color='steelblue')
vp.annotate(n_top=20, min_y=5)
vp.cutoffs(padj_cutoff=0.05, lfc_cutoff=1)
vp.make_figure()

# Using convenience function
scv.pl.volcanoplot(markers, n_top=15, show=True)
```

##### Multi-Group Volcano Plot

Compare DE results across multiple groups in a single plot.

```python
all_markers = sc.get.rank_genes_groups_df(adata, None)
gvp = scv.pl.GroupVolcanoPlot(
    all_markers,
    groups=['0', '1', '2'],
    dot_size=12,
    jitter_width=0.45
)
gvp.make_figure()
```

##### DEG Differential Percentage Plot

Visualize the relationship between differential percentage and significance.

```python
de_df = sc.get.rank_genes_groups_df(adata, group='0')
ddp = scv.pl.DegDiffPctPlot(
    de_df,
    cmap='RdBu_r',
    n_top=15,
    min_diff_pct=0.4
)
ddp.make_figure()
```

---

### Tools Module (`scv.tl`)

Analytical tools for single-cell data processing.

| Function                         | Description                      | Returns          |
| -------------------------------- | -------------------------------- | ---------------- |
| [`find_markers`](#find_markers) | Differential expression analysis | `pd.DataFrame` |

#### find_markers

Identify marker genes for each group using statistical tests.

```python
# Find markers for all clusters
markers = scv.tl.find_markers(
    adata,
    groupby='leiden',
    method='wilcoxon',           # Statistical test
    corr_method='benjamini-hochberg',
    pval_cutoff=0.05,
    log2fc_min=0.25,
    pts=True                     # Include percentage of cells
)

# Filter for specific groups
markers_cluster_0 = markers[markers['group'] == '0']

# Find top markers
top_markers = scv.tl.find_markers(
    adata,
    groupby='leiden',
    n_genes=50,                  # Top N genes
    method='t-test'
)
```

**Supported Methods:**

- `wilcoxon` - Wilcoxon rank-sum test (recommended)
- `t-test` - Student's t-test
- `t-test_overestim_var` - T-test with overestimated variance
- `logreg` - Logistic regression

---

### Utils Module (`scv.utils`)

Utility functions for data manipulation and I/O.

| Function             | Description                    | Returns        |
| -------------------- | ------------------------------ | -------------- |
| `read_10x_mtx`     | Read 10x Genomics data         | `AnnData`    |
| `read_h5ad`        | Read h5ad file                 | `AnnData`    |
| `write_h5ad`       | Write h5ad file                | `None`       |
| `merge_adata`      | Merge multiple AnnData objects | `AnnData`    |
| `subsample_adata`  | Subsample cells                | `AnnData`    |
| `normalize_counts` | CPM normalization              | `AnnData` or `np.ndarray` (depending on `inplace`) |
| `log_transform`    | Log transformation             | `AnnData` or `np.ndarray` (depending on `inplace`) |

```python
# Read data
adata = scv.utils.read_10x_mtx('path/to/mtx/')
adata = scv.utils.read_h5ad('data.h5ad')

# Merge datasets
merged = scv.utils.merge_adata(
    [adata1, adata2, adata3],
    batch_key='batch',
    join='inner'
)

# Normalize and transform
scv.utils.normalize_counts(adata, target_sum=1e4)
scv.utils.log_transform(adata, base=2)

# Subsample
scv.utils.subsample_adata(adata, n_obs=10000, random_state=42)
```

---

### Datasets Module (`scv.datasets`)

Example datasets for testing and demonstration.

| Function              | Description             | Returns     |
| --------------------- | ----------------------- | ----------- |
| `load_pbmc3k`       | Load PBMC 3k dataset    | `AnnData` |
| `load_example_data` | Load the local example data | `AnnData` |
| `simulate_data`     | Simulate scRNA-seq data | `AnnData` |

```python
# Load real dataset
adata = scv.datasets.load_pbmc3k()

# Simulate data for testing
adata = scv.datasets.simulate_data(
    n_cells=1000,
    n_genes=2000,
    n_clusters=5,
    n_markers=50,
    random_state=42
)
```

---

### Settings (`scv.config`)

Global configuration for consistent styling across all plots.

```python
import scviztk as scv

# View current settings
print(scv.config)

# Modify settings
scv.config.set(
    figure_dpi=300,              # High-res output
    figure_format='pdf',         # Default format
    fontsize=12,                 # Base font size
    title_fontsize=14,
    legend_fontsize=10,
    color_map='viridis',         # Continuous color
    frameon=True,                # Show frame
    transparent=False            # Transparent background
)

# Reset to defaults
scv.config.reset()
```

**Available Settings:**

| Setting                   | Default   | Description                   |
| ------------------------- | --------- | ----------------------------- |
| `figure_dpi` / `dpi`  | 150       | DPI for saved figures         |
| `figure_format`         | 'pdf'     | Default save format           |
| `fontsize`              | 14        | Base font size                |
| `title_fontsize`        | 16        | Title font size               |
| `legend_fontsize`       | 12        | Legend font size              |
| `color_map`             | 'viridis' | Colormap for continuous data  |
| `categorical_color_map` | 'default' | Colormap for categorical data |
| `frameon`               | True      | Show figure frame             |
| `transparent`           | False     | Transparent background        |
| `max_categories`        | 50        | Maximum categories to plot    |
| `loglevel`              | 'info'    | Logging level                 |

---

## Visualization Gallery

scviztk provides 15+ visualization types for comprehensive single-cell data exploration:

| Category                           | Plot Types                                           |
| ---------------------------------- | ---------------------------------------------------- |
| **Dimensionality Reduction** | UMAP, t-SNE, PCA                                     |
| **Gene Expression**          | Violin, Heatmap, Dot, Matrix, Tracks, Stacked Violin |
| **Differential Expression**  | Volcano, Multi-group Volcano, DEG Diff%              |
| **Cell Transitions**         | Sankey Diagrams                                      |
| **Advanced**                 | Annotation Heatmap, Cell Composition                 |

---

**Best Practice:** Use Scanpy for analysis, scviztk for visualization.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Citation

If you use scviztk in your research, please cite:

```bibtex
@software{scviztk2026,
  author = {Bitpulses},
  title = {scviztk: A Python Toolkit for Single-Cell RNA-seq Visualization and Analysis.},
  year = {2026},
  url = {https://github.com/Bitpulses/scviztk},
  version = {0.1.0}
}
```

---

## Support

- **Issues**: [GitHub Issues](https://github.com/Bitpulses/scviztk/issues)
- **Discussions**: [GitHub Discussions](https://github.com/Bitpulses/scviztk/discussions)

---

## Acknowledgments

- Built on top of [AnnData](https://anndata.readthedocs.io/)
- Inspired by [Scanpy](https://scanpy.readthedocs.io/)
- Visualization powered by [Matplotlib](https://matplotlib.org/) and [Seaborn](https://seaborn.pydata.org/)
- Annotation heatmaps use [PyComplexHeatmap](https://github.com/DingWB/PyComplexHeatmap)

---

<p align="center">
  <strong>Made with ❤️ for the single-cell community</strong>
</p>

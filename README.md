# PyScKit (Under Development!)

**A comprehensive Python toolkit for single-cell RNA sequencing data analysis and visualization.**

[![Python Version](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Overview

PyScKit is a powerful and flexible Python package designed for analyzing and visualizing single-cell RNA sequencing (scRNA-seq) data. Built on top of [AnnData](https://anndata.readthedocs.io/) and compatible with [Scanpy](https://scanpy.readthedocs.io/), PyScKit provides:

- **Publication-quality figures** with enhanced aesthetics and customization
- **Seamless integration** with existing scRNA-seq workflows
- **Consistent API** following Scanpy conventions for easy adoption

Whether you're exploring cell clusters, analyzing differential expression, or creating figures for publication, PyScKit offers intuitive and aesthetically pleasing solutions.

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
git clone https://github.com/Bitpulses/PyScKit.git
cd PyScKit
pip install -e .
```

### Using UV

```bash
uv pip install pysckit
```

### Dependencies

PyScKit requires the following packages (automatically installed):
- `anndata>=0.9.0`
- `numpy>=1.23.0`
- `pandas>=1.5.0`
- `scipy>=1.9.0`
- `matplotlib>=3.6.0`
- `seaborn>=0.12.0`
- `scanpy>=1.9.0`

**Optional dependencies:**
- `PyComplexHeatmap` - Required for `annotation_heatmap`
- `adjustText` - Optional, for improved text placement in volcano plots

---

## Quick Start

```python
import pysckit as pys
import scanpy as sc

# load example data
adata = pys.datasets.load_example_data()

# add group annotation
adata.obs["group"] = np.random.choice(
    [f"group_{i+1}" for i in range(6)],
    size=adata.n_obs
)

# preprocess data
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata

# Visualize with PyScKit
pys.pl.dimplot(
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

PyScKit follows Scanpy's API convention with four main modules:

### Plotting Module (`pys.pl`)

Comprehensive visualization functions for single-cell data.

#### 1. Dimensionality Reduction

| Function | Description |
|----------|-------------|
| [`dimplot`](#dimplot) | Scatter plots in reduced dimensions (UMAP, t-SNE, PCA) |

**Key Features:**
- Minimal axis styling with arrows and physical unit positioning
- Enhanced legend showing cell counts per category
- Support for `splitby` to create faceted plots
- Customizable colors for categorical and continuous annotations

```python
# Basic usage
pys.pl.dimplot(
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
![](figures/umap_clusters.png)


```python
# mini_axis
pys.pl.dimplot(
        adata,
        figsize=(4, 3),
        color='clusters',
        basis='umap',
        mini_axis=True,
         palette='Set2',
        show_arrow=False,
        show=True)

```
![](figures/umap_clusters_mini_axis.png)

```python
# mini_axis and show_arrow
pys.pl.dimplot(
        adata,
        figsize=(4, 3),
        color='clusters',
        basis='umap',
        mini_axis=True,
         palette='Set2',
        show_arrow=True,
        show=True)

```
![](figures/umap_clusters_arrow.png)


```python
# Split by group
pys.pl.dimplot(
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


```python
# Without minimal axis style
pys.pl.dimplot(adata, color='clusters', basis='umap', figsize=(3, 3), mini_axis=False,show=False)
plt.savefig('../umap_clusters_raw.png', dpi=300, bbox_inches='tight')
plt.show()
```
![](figures/umap_clusters_raw.png)

#### 2. Gene Expression Visualization

| Function | Description | Return Type |
|----------|-------------|-------------|
| [`violin`](#violin) | Violin plots with optional boxplot overlay | `plt.Figure` |
| [`heatmap`](#heatmap) | Heatmaps of gene expression | `plt.Figure` |
| [`dotplot`](#dotplot) | Dot plots (expression + cell fraction) | `DotPlot` |
| [`stacked_violin`](#stacked_violin) | Stacked violin plots using seaborn | `sns.FacetGrid` |
| [`matrixplot`](#matrixplot) | Compact matrix-style visualization | `plt.Figure` |
| [`tracksplot`](#tracksplot) | Filled area plots for expression trends | `plt.Figure` |

##### Violin Plot

Enhanced violin plots with boxplot overlay and gradient background.

```python
pys.pl.violin(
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

##### Heatmap

Gene expression heatmaps with optional dendrogram.

```python

hm = pys.pl.AnnotationHeatmap(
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
![](figures/Heatmap.png)

##### Dot Plot

Dot plots showing mean expression (color) and cell fraction (size).

```python
pys.pl.dotplot(adata,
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
pys.pl.stacked_violin(adata, keys =gene_list[:9],bg_mode='row',bg_alpha=0.2,
                      palette='tab10',
                      groupby='clusters',swap_axes=False,figsize=(4,6))
plt.savefig('multiple_genes_stacked_violin.png', dpi=300, bbox_inches='tight')
plt.show()

```
<div style="display: flex; justify-content: space-between;">
  <img src="figures/multiple_genes_stacked_violin.png" width="45%">
  <img src="figures/multiple_genes_stacked_boxplot.png" width="45%">
</div>

##### Matrix Plot

Compact matrix visualization of gene expression.

```python
pys.pl.matrixplot(
    adata,
    var_names=genes,
    groupby='leiden',
    standard_scale='var',
    cmap='viridis'
)
```

##### Tracks Plot

Filled area plots showing expression patterns across groups.

```python
pys.pl.tracksplot(
    adata,
    var_names=genes,
    groupby='leiden',
    standard_scale='var'
)
```

#### 3. Differential Expression Visualization

| Function | Description | Return Type |
|----------|-------------|-------------|
| [`volcanoplot`](#volcanoplot) | Volcano plots for DE analysis | `VolcanoPlot` |
| [`group_volcano_plot`](#group_volcano_plot) | Multi-group volcano plots | `GroupVolcanoPlot` |
| [`deg_diffpct_plot`](#deg_diffpct_plot) | DEG differential percentage plots | `DegDiffPctPlot` |

##### Volcano Plot

Publication-ready volcano plots with automatic annotation.

```python
# Single group
markers = pys.tl.find_markers(adata, groupby='leiden', groups=['0'])
vp = pys.pl.VolcanoPlot(markers)
vp.style(up_color='firebrick', dn_color='steelblue')
vp.annotate(n_top=20, min_y=5)
vp.cutoffs(padj_cutoff=0.05, lfc_cutoff=1)
vp.make_figure()

# Using convenience function
pys.pl.volcanoplot(markers, n_top=15, show=True)
```

##### Multi-Group Volcano Plot

Compare DE results across multiple groups in a single plot.

```python
all_markers = sc.get.rank_genes_groups_df(adata, None)
gvp = pys.pl.GroupVolcanoPlot(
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
ddp = pys.pl.DegDiffPctPlot(
    de_df,
    group_name='0',
    cmap='RdBu_r',
    n_top=15,
    min_diff_pct=0.4
)
ddp.make_figure()
```

#### 5. Advanced Visualizations

| Function | Description | Return Type |
|----------|-------------|-------------|
| [`sankeyplot`](#sankeyplot) | Sankey diagrams for cell transitions | `SankeyPlot` |
| [`annotation_heatmap`](#annotation_heatmap) | Heatmaps with row/column annotations | `plt.Figure` |
| [`cell_composition_plot`](#cell_composition_plot) | Cell composition bar/stacked/flow plots | `plt.Figure` |

##### Sankey Plot

Visualize cell type transitions between two categorical variables.

```python
# Create Sankey plot
pys.pl.sankeyplot(adata,left_col="group",right_col="clusters",show_flow_edge=True,show=False)
plt.savefig('sankey_plot_group_to_clusters.png', dpi=300, bbox_inches='tight')
plt.show()
```
![](figures/sankey_plot_group_to_clusters.png)


##### Annotation Heatmap

Publication-quality heatmaps with comprehensive annotations (requires `PyComplexHeatmap`).

```python
# Class-based approach
hm = pys.pl.AnnotationHeatmap(
    adata,
    genes=marker_genes,
    groupby='leiden',
    standard_scale='gene',
    aggregate='mean'
)
hm.add_column_annotation(columns=['leiden', 'S_score', 'G2M_score'])
hm.add_row_annotation(gene_groups=gene_categories)
hm.plot(
    figsize=(10, 12),
    row_cluster=False,
    col_cluster=True,
    row_split=True,
    cmap='RdBu_r'
)

# Using convenience function
pys.pl.annotation_heatmap(
    adata,
    genes=marker_genes,
    groupby='leiden',
    col_annotations=['leiden'],
    standard_scale='gene',
    aggregate='mean'
)
```

##### Cell Composition Plot

Visualize cell type composition across groups.

```python
# Count plot
pys.pl.cell_composition_plot(
    adata,
    groupby='sample',
    plot_type='count',
    color='cell_type'
)

# Stacked percentage plot
pys.pl.cell_composition_plot(
    adata,
    groupby=['sample', 'condition'],
    plot_type='stacked',
    color='cell_type',
    percentage=True
)

# Flow plot with smooth curves
pys.pl.cell_composition_plot(
    adata,
    groupby='timepoint',
    plot_type='flow',
    color='cell_type',
    smooth=True,
    curvature=6.0
)

# Convenience wrappers
pys.pl.barplot(adata, groupby='sample', color='cell_type')
pys.pl.stacked_barplot(adata, groupby='sample', color='cell_type', percentage=True)
```

---

### Tools Module (`pys.tl`)

Analytical tools for single-cell data processing.

| Function | Description | Returns |
|----------|-------------|---------|
| [`find_markers`](#find_markers) | Differential expression analysis | `pd.DataFrame` |

#### find_markers

Identify marker genes for each group using statistical tests.

```python
# Find markers for all clusters
markers = pys.tl.find_markers(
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
top_markers = pys.tl.find_markers(
    adata,
    groupby='leiden',
    n_genes=50,                  # Top N genes per group
    method='t-test'
)
```

**Supported Methods:**
- `wilcoxon` - Wilcoxon rank-sum test (recommended)
- `t-test` - Student's t-test
- `t-test_overestim_var` - T-test with overestimated variance
- `logreg` - Logistic regression

---

### Utils Module (`pys.utils`)

Utility functions for data manipulation and I/O.

| Function | Description | Returns |
|----------|-------------|---------|
| `read_10x_mtx` | Read 10x Genomics data | `AnnData` |
| `read_h5ad` | Read h5ad file | `AnnData` |
| `write_h5ad` | Write h5ad file | `None` |
| `merge_adata` | Merge multiple AnnData objects | `AnnData` |
| `subsample_adata` | Subsample cells | `AnnData` |
| `normalize_counts` | CPM normalization | `np.ndarray` |
| `log_transform` | Log transformation | `np.ndarray` |

```python
# Read data
adata = pys.utils.read_10x_mtx('path/to/mtx/')
adata = pys.utils.read_h5ad('data.h5ad')

# Merge datasets
merged = pys.utils.merge_adata(
    [adata1, adata2, adata3],
    batch_key='batch',
    join='inner'
)

# Normalize and transform
pys.utils.normalize_counts(adata, target_sum=1e4)
pys.utils.log_transform(adata, base=2)

# Subsample
pys.utils.subsample_adata(adata, n_obs=10000, random_state=42)
```

---

### Datasets Module (`pys.datasets`)

Example datasets for testing and demonstration.

| Function | Description | Returns |
|----------|-------------|---------|
| `load_pbmc3k` | Load PBMC 3k dataset | `AnnData` |
| `load_example_data` | Generate example data | `AnnData` |
| `simulate_data` | Simulate scRNA-seq data | `AnnData` |

```python
# Load real dataset
adata = pys.datasets.load_pbmc3k()

# Simulate data for testing
adata = pys.datasets.simulate_data(
    n_cells=1000,
    n_genes=2000,
    n_clusters=5,
    n_markers=50,
    random_state=42
)
```

---

### Settings (`pys.settings`)

Global configuration for consistent styling across all plots.

```python
import pysckit as pys

# View current settings
print(pys.settings)

# Modify settings
pys.settings.set(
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
pys.settings.reset()
```

**Available Settings:**

| Setting | Default | Description |
|---------|---------|-------------|
| `figure_dpi` / `dpi` | 150 | DPI for saved figures |
| `figure_format` | 'pdf' | Default save format |
| `fontsize` | 14 | Base font size |
| `title_fontsize` | 16 | Title font size |
| `legend_fontsize` | 12 | Legend font size |
| `color_map` | 'viridis' | Colormap for continuous data |
| `categorical_color_map` | 'default' | Colormap for categorical data |
| `frameon` | True | Show figure frame |
| `transparent` | False | Transparent background |
| `max_categories` | 50 | Maximum categories to plot |
| `loglevel` | 'info' | Logging level |

---

## Visualization Gallery

PyScKit provides 15+ visualization types for comprehensive single-cell data exploration:

| Category | Plot Types |
|----------|-----------|
| **Dimensionality Reduction** | UMAP, t-SNE, PCA |
| **Gene Expression** | Violin, Heatmap, Dot, Matrix, Tracks, Stacked Violin |
| **Differential Expression** | Volcano, Multi-group Volcano, DEG Diff% |
| **Cell Transitions** | Sankey Diagrams |
| **Advanced** | Annotation Heatmap, Cell Composition |

---

## API Convention

PyScKit follows Scanpy's API convention:

```python
import pysckit as pys

pys.pl.*     # Plotting functions
pys.tl.*     # Tools/analysis functions
pys.utils.*  # Utility functions
pys.datasets.*  # Dataset loading
pys.settings  # Global settings
```

**Consistent Parameters:**
- `adata`: AnnData object (first parameter)
- `show`: Whether to display plot (default: `True`)
- `save`: Filename to save figure (default: `None`)
- `return_fig`: Whether to return figure object (default: `False`)

---

## Advanced Usage

### Class-based Plotting

Complex plots offer class-based API for fine-grained control:

```python
# DotPlot with customization
dp = pys.pl.DotPlot(adata, var_names=genes, groupby='leiden')
dp.style(cmap='Blues', dot_max=100, smallest_dot=5)
dp.legend(show_size_legend=True, show_colorbar=True)
dp.make_figure()

# VolcanoPlot with annotation
vp = pys.pl.VolcanoPlot(de_results)
vp.style(up_color='red', dn_color='blue', dot_size=30)
vp.annotate(n_top=20, fontsize=8)
vp.cutoffs(padj_cutoff=0.01, lfc_cutoff=0.5)
vp.make_figure()

# SankeyPlot with custom colors
sp = pys.pl.SankeyPlot(adata, left_col='t1', right_col='t2')
sp.style(title='Transitions', flow_alpha=0.4)
sp.colors(left_colors=palette1, right_colors=palette2)
sp.make_figure()
```

### Global Configuration

Set global styles for all plots:

```python
pys.settings.set(
    figure_dpi=300,
    fontsize=12,
    color_map='plasma'
)

# All subsequent plots use these settings
pys.pl.dimplot(adata, color='leiden')
pys.pl.violin(adata, var_names=genes)
```

### Customizing Plots

Most functions support additional matplotlib/seaborn kwargs:

```python
pys.pl.dimplot(
    adata,
    color='leiden',
    size=50,
    alpha=0.8,
    edgecolor='black',
    linewidth=0.5
)

pys.pl.heatmap(
    adata,
    var_names=genes,
    groupby='leiden',
    cbar_kws={'label': 'Expression'},
    robust=True
)
```

---

## Examples

### Basic Workflow

```python
import pysckit as pys
import scanpy as sc

# 1. Load data
adata = sc.datasets.pbmc3k()

# 2. Quality control
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)

# 3. Normalization
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# 4. Feature selection
sc.pp.highly_variable_genes(adata, n_top_genes=2000)

# 5. Dimensionality reduction
sc.tl.pca(adata)
sc.pp.neighbors(adata)
sc.tl.umap(adata)

# 6. Clustering
sc.tl.leiden(adata, resolution=0.5)

# 7. Visualization
pys.pl.dimplot(adata, color='leiden', basis='umap', save='umap.pdf')
pys.pl.violin(adata, var_names=['CD4', 'CD8A'], groupby='leiden', save='violin.pdf')
```

### Differential Expression Analysis

```python
# Find marker genes
markers = pys.tl.find_markers(
    adata,
    groupby='leiden',
    method='wilcoxon',
    pts=True
)

# Save results
markers.to_csv('markers.csv', index=False)

# Visualize
cluster0_markers = markers[markers['group'] == '0']
pys.pl.volcanoplot(cluster0_markers, n_top=15, save='volcano_cluster0.pdf')

# Multi-group comparison
all_markers = sc.get.rank_genes_groups_df(adata, None)
pys.pl.group_volcano_plot(all_markers, groups=['0', '1', '2'], save='multi_volcano.pdf')
```

### Publication-Quality Figures

```python
# High-resolution UMAP
pys.settings.set(figure_dpi=300, fontsize=12)

pys.pl.dimplot(
    adata,
    color='leiden',
    basis='umap',
    mini_axis=True,
    show_cell_count=True,
    legend_fontsize=10,
    save='figure1_umap.pdf'
)

# Annotated heatmap
hm = pys.pl.AnnotationHeatmap(
    adata,
    genes=top_markers,
    groupby='leiden',
    standard_scale='gene',
    aggregate='mean'
)
hm.add_column_annotation(columns=['leiden'])
hm.add_row_annotation(gene_groups=gene_annotations)
hm.plot(
    figsize=(10, 12),
    row_cluster=False,
    col_dendrogram=True,
    save='figure2_heatmap.pdf'
)
```

---

## Comparison with Scanpy

PyScKit complements Scanpy rather than replacing it:

| Feature | Scanpy | PyScKit |
|---------|--------|---------|
| **Focus** | Complete analysis pipeline | Visualization & specific tools |
| **Plotting Functions** | Basic, functional | Enhanced aesthetics, publication-ready |
| **API Style** | Function-based | Function + Class-based |
| **Axis Styling** | Standard | Minimal, publication-quality |
| **Legend** | Basic | Enhanced with cell counts |
| **Volcano Plots** | Not included | ✅ Single & multi-group |
| **Sankey Diagrams** | Not included | ✅ |
| **Annotation Heatmaps** | Basic | ✅ Comprehensive (via PyComplexHeatmap) |
| **Global Settings** | Limited | ✅ Centralized configuration |

**When to use PyScKit:**
- You need publication-quality figures
- You want enhanced volcano plots or Sankey diagrams
- You prefer class-based API for complex customizations
- You want consistent styling across all plots via global settings

**When to use Scanpy:**
- Complete analysis pipeline (QC, normalization, clustering, etc.)
- Standard visualization needs
- Established workflows

**Best Practice:** Use Scanpy for analysis, PyScKit for visualization.

---

## Development

### Setting up Development Environment

```bash
# Clone repository
git clone https://github.com/Bitpulses/PyScKit.git
cd PyScKit

# Install with development dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Format code
black pysckit/
isort pysckit/

# Type checking
mypy pysckit/
```

### Building Package

```bash
# Install build tools
pip install hatchling

# Build wheel and source distribution
python -m build

# Output: dist/pysckit-0.1.0-py3-none-any.whl
```

### Running Tests

```bash
# All tests
pytest tests/ -v

# Specific test file
pytest tests/test_plotting_all.py -v

# Without coverage
pytest tests/ -v -o "addopts="
```

---

## Contributing

Contributions are welcome! Please follow these steps:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

### Guidelines

- Follow existing code style (use `black` and `isort`)
- Add docstrings following Google style
- Write tests for new features
- Update documentation as needed

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Citation

If you use PyScKit in your research, please cite:

```bibtex
@software{pysckit2024,
  author = {Bitpulses},
  title = {PyScKit: A Python Toolkit for Single-Cell RNA-seq Visualization and Analysis.},
  year = {2024},
  url = {https://github.com/Bitpulses/PyScKit},
  version = {0.1.0}
}
```

---

## Support

- **Issues**: [GitHub Issues](https://github.com/Bitpulses/PyScKit/issues)
- **Discussions**: [GitHub Discussions](https://github.com/Bitpulses/PyScKit/discussions)
- **Email**: [Bitpulses@gmail.com](mailto:Bitpulses@gmail.com)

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

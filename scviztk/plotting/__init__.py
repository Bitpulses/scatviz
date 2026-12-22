"""
Plotting module for single-cell data visualization

This module provides various plotting functions for visualizing single-cell RNA-seq data
stored in AnnData objects. The functions follow the scanpy API convention and produce
publication-quality figures.

Main plotting functions:
    - dimplot: Plot cells in reduced dimensions (UMAP, t-SNE, PCA)
    - violin: Plot expression distributions as violin plots
    - heatmap: Create heatmaps of gene expression
    - dotplot: Create dot plots showing expression and percentage
    - stacked_violin: Create stacked violin plots
    - matrixplot: Create matrix plots
    - tracksplot: Create tracks plots
    - sankeyplot: Create Sankey plots for cell transitions
    - deg_diffpct_plot: Create differential percentage marker plots
    - volcanoplot / group_volcano_plot: Create volcano plots
    - annotation_heatmap: Create annotated heatmaps
    - cell_density_plot / gene_density_plot: Create density plots on embeddings
    - cell_composition_plot: Create cell composition plots
"""

from ._utils import (
    get_color_palette,
    save_figure,
    save_show_return,
    set_colors_for_categorical_obs,
    setup_axes,
    validate_anndata,
)
from .annotation_heatmap import AnnotationHeatmap, annotation_heatmap
from .cell_composition_plot import barplot, cell_composition_plot, stacked_barplot
from .deg_diffpct_plot import DegDiffPctPlot, deg_diffpct_plot
from .dimplot import dimplot
from .dotplot import DotPlot, dotplot
from .embedding_density import cell_density_plot, gene_density_plot
from .heatmap import heatmap
from .matrixplot import matrixplot
from .sankeyplot import SankeyPlot, sankeyplot
from .stacked_violin import stacked_violin
from .tracksplot import tracksplot
from .violin import violin
from .volcanoplot import (
    GroupVolcanoPlot,
    VolcanoPlot,
    group_volcano_plot,
    volcanoplot,
)

__all__ = [
    "validate_anndata",
    "get_color_palette",
    "set_colors_for_categorical_obs",
    "setup_axes",
    "save_figure",
    "save_show_return",
    "dimplot",
    "violin",
    "stacked_violin",
    "heatmap",
    "dotplot",
    "DotPlot",
    "matrixplot",
    "tracksplot",
    "volcanoplot",
    "VolcanoPlot",
    "group_volcano_plot",
    "GroupVolcanoPlot",
    "cell_composition_plot",
    "barplot",
    "stacked_barplot",
    "sankeyplot",
    "SankeyPlot",
    "deg_diffpct_plot",
    "DegDiffPctPlot",
    "annotation_heatmap",
    "AnnotationHeatmap",
    "cell_density_plot",
    "gene_density_plot",
]

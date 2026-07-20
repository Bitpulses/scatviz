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
    - diffpct_marker_plot: Create differential percentage marker plots
"""

from ._utils import (
    set_colors_for_categorical_obs,
    validate_anndata,
    get_color_palette,
    setup_axes,
    save_figure,
)

from .dimplot import dimplot
from .violin import violin
from .stacked_violin import stacked_violin
from .heatmap import heatmap
from .dotplot import dotplot, DotPlot
from .matrixplot import matrixplot
from .tracksplot import tracksplot
from .volcanoplot import volcanoplot, VolcanoPlot, group_volcano_plot, group_volcano_plot
from .sankeyplot import sankeyplot, SankeyPlot
from .deg_diffpct_plot import deg_diffpct_plot, DegDiffPctPlot
from .annotation_heatmap import annotation_heatmap, AnnotationHeatmap
from .embedding_density import cell_density_plot, gene_density_plot
from .cell_composition_plot import cell_composition_plot, barplot,stacked_barplot

__all__ = [
    "validate_anndata",
    "get_color_palette",
    "setup_axes",
    "save_figure",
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
    "cell_composition_plot",
    "barplot",
    "stacked_barplot",
    "group_volcano_plot",
    "sankeyplot",
    "SankeyPlot",
    "deg_diffpct_plot",
    "DegDiffPctPlot",
    "annotation_heatmap",
    "AnnotationHeatmap",
    "cell_density_plot",
    "gene_density_plot"
]

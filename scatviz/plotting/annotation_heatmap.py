"""
Annotation Heatmap for single-cell gene expression visualization

This module provides a wrapper around PyComplexHeatmap for creating
annotated heatmaps of gene expression data from AnnData objects.
"""

from typing import Optional, Union, List, Dict, Sequence, Literal, Any

import numpy as np
import pandas as pd
from anndata import AnnData
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import Colormap
from matplotlib.collections import QuadMesh
from matplotlib.legend import Legend

# PyComplexHeatmap is an optional dependency: only the annotated heatmap needs it,
# so it must not make the whole plotting module unimportable when it is missing
try:
    from PyComplexHeatmap import (
        ClusterMapPlotter,
        HeatmapAnnotation,
        anno_simple,
    )
    _HAS_PYCOMPLEXHEATMAP = True
except ImportError:
    _HAS_PYCOMPLEXHEATMAP = False


def _require_pycomplexheatmap() -> None:
    """Raise a clear error when the optional PyComplexHeatmap dependency is missing."""
    if not _HAS_PYCOMPLEXHEATMAP:
        raise ImportError(
            "PyComplexHeatmap is required for annotation_heatmap. "
            "Install it with: pip install PyComplexHeatmap"
        )


class AnnotationHeatmap:
    """
    Annotated heatmap for single-cell gene expression visualization.
    
    This class wraps PyComplexHeatmap to create heatmaps with row and column
    annotations for visualizing gene expression patterns across cell groups.
    
    Parameters:
        adata: AnnData object containing expression data
        genes: List of genes to plot
        groupby: Column in adata.obs for grouping cells (columns)
        gene_groupby: Column in markers DataFrame for grouping genes (rows)
        markers: DataFrame with marker genes (optional, for gene grouping)
        layer: Layer to use for expression data
        use_raw: Whether to use raw data
        standard_scale: Whether to standardize expression values
            - None: no scaling (use raw values)
            - 'gene': z-score per gene (row)
            - 'cell': z-score per cell (column)
        aggregate: How to aggregate cells within groups
            - None: plot all cells
            - 'mean': plot mean expression per group
            - 'median': plot median expression per group
        categories_order: Order of categories for the groupby column.
            If None, uses the natural order from adata.obs.
    """
    
    def __init__(
        self,
        adata: AnnData,
        genes: List[str],
        groupby: str,
        gene_groupby: Optional[str] = None,
        markers: Optional[pd.DataFrame] = None,
        layer: Optional[str] = None,
        use_raw: bool = False,
        standard_scale: Optional[Literal['gene', 'cell']] = None,
        aggregate: Optional[Literal['mean', 'median']] = None,
        categories_order: Optional[List[str]] = None,
    ):
        self.adata = adata
        self.genes = genes
        self.groupby = groupby
        self.gene_groupby = gene_groupby
        self.markers = markers
        self.layer = layer
        self.use_raw = use_raw
        self.standard_scale = standard_scale
        self.aggregate = aggregate
        self.categories_order = categories_order
        
        self._validate_inputs()
        self._prepare_data()
        
        self.col_annotation_cols: List[str] = []
        self.row_annotation_data: Optional[pd.Series] = None
        self.col_colors: Dict = {}
        self.row_colors: Dict = {}
        self.col_heights: Dict = {}
        self.col_color_maps: Dict = {}
        
    def _validate_inputs(self):
        """Validate input parameters."""
        _require_pycomplexheatmap()

        if self.groupby not in self.adata.obs.columns:
            raise ValueError(f"'{self.groupby}' not found in adata.obs")

        # adata.raw must exist before its var_names are accessed below
        if self.use_raw and self.adata.raw is None:
            raise ValueError("adata.raw is None. Cannot use use_raw=True")

        source_var_names = self.adata.raw.var_names if self.use_raw else self.adata.var_names
        missing_genes = [g for g in self.genes if g not in source_var_names]
        if missing_genes:
            raise ValueError(f"The following genes are not in adata: {missing_genes}")
        
        if self.layer is not None and self.use_raw:
            raise ValueError("Cannot specify both 'layer' and 'use_raw'")
        
        if self.layer is not None and self.layer not in self.adata.layers:
            raise ValueError(f"Layer '{self.layer}' not found in adata.layers")

    def _prepare_data(self):
        """Prepare expression matrix for plotting."""
        group_values = self.adata.obs[self.groupby]
        if self.categories_order is not None:
            # Do not overwrite the column in the caller's AnnData: sort by an
            # ordered copy of the labels instead
            group_values = pd.Categorical(group_values, categories=self.categories_order, ordered=True)

        sort_idx = group_values.sort_values().index
        adata_plot = self.adata[sort_idx, self.genes].copy()

        if self.use_raw:
            # keep only the requested genes; adata_plot.raw.X would hold every gene
            X = self.adata.raw[sort_idx, self.genes].X
        elif self.layer is not None:
            X = adata_plot.layers[self.layer]
        else:
            X = adata_plot.X

        if hasattr(X, 'toarray'):
            X = X.toarray()

        expr_df = pd.DataFrame(X, index=adata_plot.obs_names, columns=self.genes)
        if self.aggregate is not None:
            groups = group_values.loc[adata_plot.obs_names]
            agg = expr_df.groupby(groups.values).mean() if self.aggregate == 'mean' \
                else expr_df.groupby(groups.values).median()
            self.expr_df = agg.T
            self.is_aggregated = True
        else:
            self.expr_df = expr_df.T
            self.is_aggregated = False
        self.adata_plot = adata_plot
        
        if self.standard_scale is not None:
            self.expr_df = self._scale_data(self.expr_df, self.standard_scale)
    
    def _scale_data(self, df: pd.DataFrame, axis: str) -> pd.DataFrame:
        """Z-score normalize data along specified axis."""
        if axis == 'gene':
            df = df.sub(df.mean(axis=1), axis=0)
            df = df.div(df.std(axis=1), axis=0)
        elif axis == 'cell':
            df = df.sub(df.mean(axis=0), axis=1)
            df = df.div(df.std(axis=0), axis=1)
        return df.fillna(0)
    
    def _make_color_dict(self, categories: Sequence, cmap_name: Union[str, Colormap] = 'tab20') -> Dict:
        """Create a color dictionary for categories."""
        categories = list(dict.fromkeys(categories))
        n = len(categories)
        cmap = cmap_name if isinstance(cmap_name, Colormap) else colormaps[cmap_name]
        colors = cmap(np.linspace(0, 1, n))
        return dict(zip(categories, colors))
    
    def add_column_annotation(
        self,
        columns: Optional[Union[str, List[str]]] = None,
        color_maps: Optional[Dict[str, str]] = None,
        heights: Optional[Dict[str, int]] = None,
    ):
        """
        Add column annotations (cell-level annotations).
        
        Parameters:
            columns: Column name(s) from adata.obs to add as annotations.
                If None, uses the groupby column.
            color_maps: Dict mapping column names to colormap names.
            heights: Dict mapping column names to annotation heights.
        """
        if columns is None:
            columns = [self.groupby]
        elif isinstance(columns, str):
            columns = [columns]
        
        self.col_annotation_cols = columns
        self.col_color_maps = color_maps or {}
        self.col_heights = heights or {}
        
        for col in columns:
            if col not in self.adata.obs.columns:
                raise ValueError(f"'{col}' not found in adata.obs")
            
            if self.adata.obs[col].dtype.name == 'category':
                self.col_colors[col] = self._make_color_dict(
                    self.adata.obs[col].unique(), 
                    self.col_color_maps.get(col, 'tab20')
                )
    
    def add_row_annotation(
        self,
        gene_groups: Optional[pd.Series] = None,
        cmap_name: str = 'Set3',
    ):
        """
        Add row annotations (gene-level annotations).
        
        Parameters:
            gene_groups: Series mapping gene names to group labels.
                If None, uses gene_groupby from markers.
            cmap_name: Colormap name for gene groups.
        """
        if gene_groups is not None:
            self.row_annotation_data = gene_groups
        elif self.row_annotation_data is None and self.gene_groupby and self.markers is not None:
            gene_to_group = dict(zip(self.markers['names'], self.markers[self.gene_groupby]))
            self.row_annotation_data = pd.Series(
                [gene_to_group.get(g, 'Unknown') for g in self.genes],
                index=self.genes
            )
        
        if self.row_annotation_data is None:
            raise ValueError("No gene grouping data available. Provide gene_groups or set gene_groupby and markers.")
        
        unique_groups = self.row_annotation_data.unique()
        self.row_colors = self._make_color_dict(unique_groups, cmap_name)
    
    def _create_col_annotation(self) -> Optional[HeatmapAnnotation]:
        """
        Create column annotation object.
        
        Note: legend_kws is only passed to categorical data annotations,
        not to continuous data (Colorbar), to avoid errors.
        """
        if not self.col_annotation_cols:
            return None
        
        legend_kws = {'frameon': False}
        anno_dict = {}
        
        for col in self.col_annotation_cols:
            if self.is_aggregated:
                if self.adata.obs[col].dtype.name == 'category':
                    col_data = pd.Series(self.expr_df.columns, index=self.expr_df.columns)
                    col_colors = self._make_color_dict(
                        col_data.unique(),
                        self.col_color_maps.get(col, 'tab20')
                    )
                else:
                    groups = self.adata_plot.obs[self.groupby]
                    col_data = self.adata.obs.loc[self.adata_plot.obs_names, col].groupby(groups.values).mean()
                    col_data = pd.Series(col_data.values, index=col_data.index)
                    col_colors = None
            else:
                col_data = self.adata.obs.loc[self.adata_plot.obs_names, col]
                col_colors = self.col_colors.get(col)
            
            if self.adata.obs[col].dtype.name == 'category':
                anno_dict[col] = anno_simple(
                    col_data,
                    colors=col_colors,
                    add_text=False,
                    legend=True,
                    legend_kws=legend_kws
                )
            else:
                anno_dict[col] = anno_simple(
                    col_data,
                    height=self.col_heights.get(col, 4),
                    cmap=self.col_color_maps.get(col, 'RdYlBu_r'),
                    label=col,
                    legend=True
                )
        
        return HeatmapAnnotation(**anno_dict, verbose=0)
    
    def _create_row_annotation(self) -> Optional[HeatmapAnnotation]:
        """Create row annotation object."""
        if self.row_annotation_data is None:
            return None
        
        legend_kws = {'frameon': False}
        
        max_text_len = self.row_annotation_data.astype(str).str.len().max()
        annotation_width = max_text_len * 2
        
        return HeatmapAnnotation(
            Group=anno_simple(
                self.row_annotation_data,
                height=annotation_width,
                colors=self.row_colors,
                add_text=True,
                legend=True,
                text_kws={
                    'fontsize': 8,
                    'rotation': 0,
                    'verticalalignment': 'center',
                    'horizontalalignment': 'left'
                },
                legend_kws=legend_kws,
            ),
            axis=0,
            show_label=False,
            label_kws={'rotation': 0, 'fontsize': 0, 'verticalalignment': 'center'},
            verbose=0
        )
    
    def plot(
        self,
        figsize: tuple = (8, 10),
        row_cluster: bool = False,
        col_cluster: bool = False,
        row_dendrogram: bool = False,
        col_dendrogram: bool = False,
        row_split: Optional[Union[bool, int, pd.Series, pd.DataFrame]] = None,
        col_split: Optional[Union[int, str, pd.Series, pd.DataFrame]] = None,
        show_rownames: bool = True,
        row_names_side: Literal['left', 'right'] = 'left',
        show: bool = True,
        return_fig: bool = False,
        **kwargs
    ) -> Optional[plt.Figure]:
        """
        Plot the annotated heatmap.
        
        Parameters:
            figsize: Figure size (width, height)
            row_cluster: Whether to cluster rows
            col_cluster: Whether to cluster columns
            row_dendrogram: Whether to show row dendrogram (cluster tree).
                If False and row_cluster=True, dendrogram will be shown automatically.
            col_dendrogram: Whether to show column dendrogram (cluster tree).
                If False and col_cluster=True, dendrogram will be shown automatically.
            row_split: How to split rows
                - None: no split (default)
                - True: split by gene groups (if add_row_annotation was called)
                - int: split into N groups based on hierarchical clustering
                - pd.Series: split by categorical values (index must match row names)
                - pd.DataFrame: split by multiple columns
            col_split: How to split columns
                - None: no split (default)
                - int: split into N groups based on hierarchical clustering
                - str: column name from adata.obs (convenience feature)
                - pd.Series: split by categorical values (index must match column names)
                - pd.DataFrame: split by multiple columns
            show_rownames: Whether to show row names
            row_names_side: Side for row names ('left' or 'right')
            show: Whether to display the figure
            return_fig: Whether to return the figure
            **kwargs: Additional arguments passed to ClusterMapPlotter
                Clustering: row_cluster_method, row_cluster_metric, col_cluster_method, col_cluster_metric
                Dendrogram: row_dendrogram_size, col_dendrogram_size, row_dendrogram_kws, col_dendrogram_kws
                Split: row_split_order, col_split_order, row_split_gap, col_split_gap, subplot_gap
                Legend: legend, legend_kws, legend_order, legend_anchor, legend_gap, legend_width,
                        legend_hpad, legend_vpad, legend_side
                Heatmap: cmap, label, vmin, vmax, center, xlabel, ylabel, xlabel_kws, ylabel_kws,
                         xlabel_side, ylabel_side, rasterized, verbose
                Labels: show_colnames, col_names_side, xticklabels_kws, yticklabels_kws
                Other: annot, fmt, mask, linewidths, linecolor, na_col, etc.
            
        Returns:
            Figure if return_fig is True, else None
        
        Note:
            When row_cluster=True, row_dendrogram is automatically set to True unless explicitly specified.
            When col_cluster=True, col_dendrogram is automatically set to True unless explicitly specified.
        """
        col_ha = self._create_col_annotation()
        left_ha = self._create_row_annotation()
        
        row_split_arg = None
        if row_split is True:
            row_split_arg = self.row_annotation_data
        elif row_split is not None and row_split is not False:
            row_split_arg = row_split
        
        col_split_arg = None
        if col_split is not None:
            if isinstance(col_split, str):
                if self.is_aggregated:
                    col_split_arg = pd.Series(self.expr_df.columns, index=self.expr_df.columns)
                else:
                    col_split_arg = self.adata.obs.loc[self.adata_plot.obs_names, col_split]
            else:
                col_split_arg = col_split
        
        plt.figure(figsize=figsize)
        
        plotter_kwargs: Dict[str, Any] = {
            'data': self.expr_df,
            'row_cluster': row_cluster,
            'col_cluster': col_cluster,
            'top_annotation': col_ha,
            'right_annotation': left_ha,
            'show_rownames': show_rownames,
            'row_names_side': row_names_side,
            'verbose': 0,
        }
        
        if row_dendrogram:
            plotter_kwargs['row_dendrogram'] = True
        elif row_cluster and 'row_dendrogram' not in kwargs:
            plotter_kwargs['row_dendrogram'] = True
        
        if col_dendrogram:
            plotter_kwargs['col_dendrogram'] = True
        elif col_cluster and 'col_dendrogram' not in kwargs:
            plotter_kwargs['col_dendrogram'] = True
        
        if row_split_arg is not None:
            plotter_kwargs['row_split'] = row_split_arg
        if col_split_arg is not None:
            plotter_kwargs['col_split'] = col_split_arg
        
        plotter_kwargs.update(kwargs)
        
        ClusterMapPlotter(**plotter_kwargs)
        
        self._post_processing()
        
        if return_fig:
            return plt.gcf()
        
        if show:
            plt.show()
        
        return None
    
    def _post_processing(self):
        """
        Post-processing for legend and figure styling.
        
        Only processes Legend objects (categorical data), skips Colorbar (continuous data).
        """
        fig = plt.gcf()
        
        for ax in fig.axes:
            legends = [lgd for lgd in ([ax.get_legend()] + list(ax.get_children())) 
                       if isinstance(lgd, Legend)]
            
            for lgd in legends:
                lgd.set_frame_on(False)
                handles = getattr(lgd, 'legend_handles', None) or getattr(lgd, 'legendHandles', [])
                for h in handles:
                    h = h[0] if isinstance(h, list) else h
                    if hasattr(h, 'set_edgecolor'):
                        h.set_edgecolor('black')
                        h.set_linewidth(1.2)
                        h.set_alpha(1)
        
        for ax in fig.axes:
            if any(isinstance(c, QuadMesh) for c in ax.collections):
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor('black')
                    spine.set_linewidth(1)
                    spine.set_zorder(100)
                    spine.set_capstyle('projecting')


def annotation_heatmap(
    adata: AnnData,
    genes: List[str],
    groupby: str,
    gene_groupby: Optional[str] = None,
    markers: Optional[pd.DataFrame] = None,
    layer: Optional[str] = None,
    use_raw: bool = False,
    standard_scale: Optional[Literal['gene', 'cell']] = 'gene',
    aggregate: Optional[Literal['mean', 'median']] = None,
    categories_order: Optional[List[str]] = None,
    col_annotations: Optional[Union[str, List[str]]] = None,
    col_split: Optional[Union[int, str, pd.Series, pd.DataFrame]] = None,
    row_split: Optional[Union[int, pd.Series, pd.DataFrame]] = None,
    row_annotation: Optional[pd.Series] = None,
    show: bool = True,
    return_fig: bool = False,
    **kwargs
) -> Optional[plt.Figure]:
    """
    Create an annotated heatmap for gene expression visualization.
    
    This is a convenience function for AnnotationHeatmap.
    
    Parameters:
        adata: AnnData object containing expression data
        genes: List of genes to plot
        groupby: Column in adata.obs for grouping cells
        gene_groupby: Column in markers DataFrame for grouping genes
        markers: DataFrame with marker genes
        layer: Layer to use for expression data
        use_raw: Whether to use raw data
        standard_scale: Whether to standardize expression values
            - None: no scaling
            - 'gene': z-score per gene (default)
            - 'cell': z-score per cell
        aggregate: How to aggregate cells within groups
            - None: plot all cells
            - 'mean': plot mean expression per group
            - 'median': plot median expression per group
        categories_order: Order of categories for the groupby column
        col_annotations: Column(s) from adata.obs for column annotations
        col_split: How to split columns
            - None: no split (default)
            - int: split into N groups based on clustering
            - pd.Series: split by categorical values
            - pd.DataFrame: split by multiple columns
            - str: column name from adata.obs (convenience feature)
        row_split: How to split rows
            - None: no split (default)
            - int: split into N groups based on clustering
            - pd.Series: split by categorical values
            - pd.DataFrame: split by multiple columns
            - True: split by gene groups (if gene_groupby is provided)
        row_annotation: Series mapping gene names to group labels
        show: Whether to display the figure
        return_fig: Whether to return the figure
        **kwargs: Additional arguments passed to plot()
            Clustering: row_cluster, col_cluster, row_cluster_method, row_cluster_metric,
                        col_cluster_method, col_cluster_metric
            Dendrogram: row_dendrogram, col_dendrogram, row_dendrogram_size, col_dendrogram_size
            Split: row_split_order, col_split_order, row_split_gap, col_split_gap, subplot_gap
            Legend: legend, legend_kws, legend_order, legend_anchor, legend_gap, legend_width,
                    legend_hpad, legend_vpad, legend_side
            Heatmap: cmap, label, vmin, vmax, center, xlabel, ylabel, rasterized, verbose
            Other: annot, fmt, mask, linewidths, linecolor, na_col, etc.
        
    Returns:
        Figure if return_fig is True, else None
    """
    hm = AnnotationHeatmap(
        adata=adata,
        genes=genes,
        groupby=groupby,
        gene_groupby=gene_groupby,
        markers=markers,
        layer=layer,
        use_raw=use_raw,
        standard_scale=standard_scale,
        aggregate=aggregate,
        categories_order=categories_order,
    )
    
    if col_annotations:
        hm.add_column_annotation(columns=col_annotations)
    
    if row_annotation is not None or (gene_groupby and markers is not None):
        hm.add_row_annotation(gene_groups=row_annotation)
    
    if row_split is True and hm.row_annotation_data is not None:
        row_split = hm.row_annotation_data
    
    return hm.plot(show=show, return_fig=return_fig, row_split=row_split, col_split=col_split, **kwargs)

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Optional, Union, Dict, Any


def plot_umap(
    metadata: pd.DataFrame,
    x_col: str = "UMAP1",
    y_col: str = "UMAP2",
    group_col: str = "groups",
    cluster_col: str = "clusters",
    split_by_group: bool = True,
    n_cols: int = 3,
    figsize_per_subplot: tuple = (4.5, 2.5),
    s: int = 2,
    cmap_name: str = "Set2",
    show_legend: bool = True,
    legend_bbox_to_anchor: tuple = (1.02, 0.5),
    show_grid: bool = True,
    grid_alpha: float = 0.3,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    share_axes: bool = True,
    padding: float = 0.05,
    hide_inner_axis_labels: bool = True,
    fig: Optional[plt.Figure] = None,
    ax: Optional[Union[plt.Axes, np.ndarray]] = None,
    **kwargs
) -> tuple:
    """
    绘制UMAP散点图。
    """
    # 设置默认标签
    xlabel = xlabel or x_col
    ylabel = ylabel or y_col
    title = title or f"UMAP Visualization{' by Group' if split_by_group else ''}"
    
    # 确保聚类列为分类类型
    metadata[cluster_col] = metadata[cluster_col].astype('category')
    
    # 获取颜色映射
    codes = metadata[cluster_col].cat.codes
    cmap = plt.get_cmap(cmap_name, len(metadata[cluster_col].cat.categories))
    
    # 创建图形
    if split_by_group:
        group_names = sorted(metadata[group_col].unique())
        n_rows = -(-len(group_names) // n_cols)  # 向上取整
        
        if fig is None or ax is None:
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(figsize_per_subplot[0] * n_cols, figsize_per_subplot[1] * n_rows), sharex=share_axes, sharey=share_axes)
        else:
            axes = np.array(ax).reshape(n_rows, n_cols)
        
        for idx, group_name in enumerate(group_names):
            row, col = divmod(idx, n_cols)
            current_ax = axes[row, col]
            
            group_mask = metadata[group_col] == group_name
            group_data = metadata[group_mask]
            current_ax.scatter(x=group_data[x_col], y=group_data[y_col], s=s, c=codes[group_mask], cmap=cmap, **kwargs)
            
            current_ax.set_title(f"Group: {group_name}")
            if show_grid:
                current_ax.grid(True, alpha=grid_alpha)
            _set_axis_labels(current_ax, xlabel, ylabel, idx, n_rows, n_cols, hide_inner_axis_labels)
        
        _hide_extra_axes(axes, len(group_names))
        
    else:
        if fig is None or ax is None:
            fig, ax = plt.subplots(figsize=figsize_per_subplot)
        else:
            ax = ax.flatten()[0]
        
        ax.scatter(x=metadata[x_col], y=metadata[y_col], s=s, c=codes, cmap=cmap, **kwargs)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if show_grid:
            ax.grid(True, alpha=grid_alpha)
        
    if show_legend:
        _add_legend(fig, metadata, cmap, cluster_col, legend_bbox_to_anchor)
    
    return fig, ax

def _set_axis_labels(ax, xlabel, ylabel, idx, n_rows, n_cols, hide_inner_axis_labels):
    if hide_inner_axis_labels:
        if idx % n_cols != 0: ax.set_ylabel('')
        if idx < (n_rows-1)*n_cols: ax.set_xlabel('')
    else:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

def _hide_extra_axes(axes, n_groups):
    for idx in range(n_groups, axes.size):
        row, col = divmod(idx, axes.shape[1])
        axes[row, col].axis('off')

def _add_legend(fig, metadata, cmap, cluster_col, bbox_to_anchor):
    handles = [plt.Line2D([0], [0], marker='o', color='w', label=cat, markerfacecolor=cmap(i), markersize=10) 
               for i, cat in enumerate(metadata[cluster_col].cat.categories)]
    fig.legend(handles=handles, labels=metadata[cluster_col].cat.categories.tolist(), 
               bbox_to_anchor=bbox_to_anchor, frameon=False, title=cluster_col)

# test
fig, ax = plot_umap(
    metadata=metadata,
    x_col="UMAP1",
    y_col="UMAP2",
    group_col="groups",
    cluster_col="clusters",
    split_by_group=True
)
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from anndata import AnnData
from matplotlib.colors import ListedColormap

# 假设 adata 是已经被加载的 AnnData 对象，并且包含 'cell_type' 信息
basis = "umap"
basis_values = adata.obsm[f"X_{basis}"]
cell_types = adata.obs['clusters'].values  # 获取细胞类型信息

if size is None:
    # 避免 NaN 值影响计算
    valid_points = ~np.isnan(basis_values).any(axis=1)
    size = 2
    if valid_points > 120000:
        size = 120000 / valid_points.sum()  # 关键默认大小计算

fig, ax = plt.subplots(figsize=(4.5,2.5))

# 创建一个颜色映射
unique_cell_types = np.unique(cell_types)
colors = plt.cm.get_cmap('tab20', len(unique_cell_types))  # 使用 tab20 色板，也可以选择其他色板
cmap = dict(zip(unique_cell_types, colors(np.linspace(0, 1, len(unique_cell_types)))))
color_list = [cmap[cell_type] for cell_type in cell_types]

# 绘制散点图 (2D 核心逻辑)

raster=False
sc = ax.scatter(
    basis_values[:, 0],
    basis_values[:, 1],
    s=size,                  # 应用点大小
    c=color_list,            # 按照细胞类型上色
    marker=".",              # 默认点标记 (非圆圈)
    rasterized=raster,         # 优化大图渲染
)

# TODO：
# 修改坐标轴为小箭头
# 图片边框粗细
# 去掉lenged边框

# 添加图例
legend_elements = [plt.Line2D([0], [0], marker='.', color='w', label=ct,
                              markerfacecolor=cmap[ct], markersize=20)
                   for ct in unique_cell_types]

ax.legend(handles=legend_elements, 
          bbox_to_anchor=(1.0, 0.5), 
          labelspacing=0.3,
          loc='center left')

ax.set_xlabel(f"{basis.upper()}1")
ax.set_ylabel(f"{basis.upper()}2")

# 关键：设置坐标轴线条粗细
boder_linewidth = 1
ax.spines['bottom'].set_linewidth(boder_linewidth)  # x轴粗细
ax.spines['left'].set_linewidth(boder_linewidth) 
ax.spines['top'].set_linewidth(boder_linewidth) # y轴粗细
ax.spines['top'].set_visible(True)    # 隐藏顶部边框
ax.spines['right'].set_visible(True)  # 隐藏右侧边框
ax.spines['right'].set_linewidth(boder_linewidth) 

# 可选：同时设置刻度线粗细以匹配
ax.tick_params(axis='both', width=1.5, length=6)  # width控制刻度线粗细

plt.tight_layout()
# 保存下来的图片和jupyterlab显示的图片不一样，如何解决？
plt.savefig("test.pdf")
#plt.tight_layout()
plt.show()


# TODO
## 实现Seurat 的split.by参数的功能
## 实现小箭头坐标功能
## 实现是否显示坐标轴刻度
## 实现lenged显示细胞计数
## 实现颜色自定义pattelt
## 实现legend的位置自定义



##################################################################
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Optional, Union, Dict, Any


def umap(
    metadata,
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
    legend_loc: str = "center left",
    legend_bbox_to_anchor: tuple = (1.02, 0.5),
    show_grid: bool = True,
    grid_alpha: float = 0.3,
    grid_style: str = "--",
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    share_axes: bool = True,
    x_padding: float = 0.05,
    y_padding: float = 0.05,
    hide_inner_axis_labels: bool = True,
    fig: Optional[plt.Figure] = None,
    ax: Optional[Union[plt.Axes, np.ndarray]] = None,
    **kwargs
) -> tuple:
    """
    绘制UMAP散点图，可选择按组分子图或整体绘制
    
    Parameters
    ----------
    metadata : pandas.DataFrame
        包含数据的DataFrame
    x_col : str, default="UMAP1"
        x轴数据列名
    y_col : str, default="UMAP2"
        y轴数据列名
    group_col : str, default="groups"
        分组列名
    cluster_col : str, default="clusters"
        聚类列名
    split_by_group : bool, default=True
        是否按组分子图绘制
    n_cols : int, default=3
        当split_by_group=True时，每行的子图数
    figsize_per_subplot : tuple, default=(4.5, 2.5)
        每个子图的大小
    s : int, default=2
        散点大小
    cmap_name : str, default="Set2"
        颜色映射名称
    show_legend : bool, default=True
        是否显示图例
    legend_loc : str, default="center left"
        图例位置
    legend_bbox_to_anchor : tuple, default=(1.02, 0.5)
        图例锚点位置
    show_grid : bool, default=True
        是否显示网格
    grid_alpha : float, default=0.3
        网格透明度
    grid_style : str, default="--"
        网格线样式
    xlabel : str, optional
        x轴标签，默认为x_col
    ylabel : str, optional
        y轴标签，默认为y_col
    title : str, optional
        图形标题
    share_axes : bool, default=True
        是否共享坐标轴
    x_padding : float, default=0.05
        x轴边界填充比例
    y_padding : float, default=0.05
        y轴边界填充比例
    hide_inner_axis_labels : bool, default=True
        是否隐藏内部子图的坐标轴标签
    fig : matplotlib.figure.Figure, optional
        可传入现有Figure对象
    ax : matplotlib.axes.Axes or numpy.ndarray, optional
        可传入现有Axes对象
    **kwargs : dict
        传递给scatter函数的其他参数
        
    Returns
    -------
    tuple
        (fig, axes) 图形和坐标轴对象
    """
    
    # 设置默认标签
    if xlabel is None:
        xlabel = x_col
    if ylabel is None:
        ylabel = y_col
    if title is None:
        title = "UMAP Visualization" + (" by Group" if split_by_group else "")
    
    # 确保聚类列为分类类型
    if not hasattr(metadata[cluster_col], 'cat'):
        metadata[cluster_col] = metadata[cluster_col].astype('category')
    
    # 获取聚类编码和颜色映射
    codes = metadata[cluster_col].cat.codes
    n_categories = len(metadata[cluster_col].cat.categories)
    cmap = plt.get_cmap(cmap_name, n_categories)
    
    # 初始化返回变量
    fig_obj = fig
    axes_obj = ax
    
    if split_by_group:
        # 按组分多个子图绘制
        group_names = sorted(metadata[group_col].unique())
        n_groups = len(group_names)
        
        # 计算子图布局
        n_cols = min(n_cols, n_groups)
        n_rows = int(np.ceil(n_groups / n_cols))
        
        # 创建图形
        if fig_obj is None or axes_obj is None:
            fig_obj, axes_obj = plt.subplots(
                n_rows, n_cols,
                figsize=(figsize_per_subplot[0] * n_cols, 
                        figsize_per_subplot[1] * n_rows),
                layout='constrained',
                sharex=share_axes,
                sharey=share_axes
            )
        else:
            # 如果传入了ax，则使用传入的ax
            axes = axes_obj
            
        # 扁平化axes数组以便迭代
        if n_rows > 1 or n_cols > 1:
            if isinstance(axes_obj, np.ndarray) and axes_obj.ndim > 1:
                axes_flat = axes_obj.flatten()
            else:
                axes_flat = np.array([axes_obj]).flatten()
        else:
            axes_flat = [axes_obj]
        
        # 计算全局坐标范围
        x_min, x_max = metadata[x_col].min(), metadata[x_col].max()
        y_min, y_max = metadata[y_col].min(), metadata[y_col].max()
        
        # 添加边界填充
        x_pad = (x_max - x_min) * x_padding
        y_pad = (y_max - y_min) * y_padding
        x_min -= x_pad
        x_max += x_pad
        y_min -= y_pad
        y_max += y_pad
        
        # 绘制每个组的子图
        for idx, (current_ax, group_name) in enumerate(zip(axes_flat, group_names)):
            # 筛选当前组的数据
            group_mask = metadata[group_col] == group_name
            group_data = metadata[group_mask]
            group_codes = codes[group_mask]
            
            # 绘制散点图
            current_ax.scatter(
                x=group_data[x_col],
                y=group_data[y_col],
                s=s,
                c=group_codes,
                cmap=cmap,
                **kwargs
            )
            
            current_ax.set_title(f"Group: {group_name}", fontsize=12, pad=10)
            current_ax.set_xlim(x_min, x_max)
            current_ax.set_ylim(y_min, y_max)
            
            if show_grid:
                current_ax.grid(True, alpha=grid_alpha, linestyle=grid_style)
            
            # 坐标轴标签处理
            if hide_inner_axis_labels:
                row_idx = idx // n_cols
                col_idx = idx % n_cols
                
                # 只在最下侧行显示x轴标签
                if row_idx == n_rows - 1:
                    current_ax.set_xlabel(xlabel, fontsize=10)
                else:
                    current_ax.set_xlabel("")
                    current_ax.tick_params(axis='x', labelbottom=False)
                
                # 只在最左侧列显示y轴标签
                if col_idx == 0:
                    current_ax.set_ylabel(ylabel, fontsize=10)
                else:
                    current_ax.set_ylabel("")
                    current_ax.tick_params(axis='y', labelleft=False)
            else:
                # 所有子图都显示坐标轴标签
                current_ax.set_xlabel(xlabel, fontsize=10)
                current_ax.set_ylabel(ylabel, fontsize=10)
        
        # 隐藏多余的子图
        for i in range(len(group_names), len(axes_flat)):
            axes_flat[i].axis('off')
            
    else:
        # 绘制整体图
        if fig_obj is None or axes_obj is None:
            fig_obj, axes_obj = plt.subplots(figsize=figsize_per_subplot, layout='constrained')
        else:
            # 如果传入了ax，确保它是单个Axes对象
            if isinstance(axes_obj, np.ndarray):
                axes_obj = axes_obj.flatten()[0]
        
        # 绘制散点图
        scatter = axes_obj.scatter(
            x=metadata[x_col],
            y=metadata[y_col],
            s=s,
            c=codes,
            cmap=cmap,
            **kwargs
        )
        
        axes_obj.set_xlabel(xlabel, fontsize=12)
        axes_obj.set_ylabel(ylabel, fontsize=12)
        axes_obj.set_title(title, fontsize=14, pad=12)
        
        if show_grid:
            axes_obj.grid(True, alpha=grid_alpha, linestyle=grid_style)
    
    # 添加图例
    if show_legend:
        handles = [
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=cmap(i), markersize=10, label=cat)
            for i, cat in enumerate(metadata[cluster_col].cat.categories)
        ]
        
        if split_by_group:
            legend_ax = fig_obj
        else:
            legend_ax = axes_obj
            
        legend_ax.legend(
            handles=handles,
            loc=legend_loc,
            bbox_to_anchor=legend_bbox_to_anchor,
            frameon=False,
            labelspacing=0.6,
            fontsize=9,
            title=cluster_col
        )
    
    # 设置整体标题
    if split_by_group:
        fig_obj.suptitle(title, fontsize=14, y=0.98)
    
    return fig_obj, axes_obj

# test.py


# 使用示例
if __name__ == "__main__":
    # 示例1: 按组分子图绘制
    fig1, axes1 = plot_umap_group(
        metadata=metadata,
        split_by_group=True,
        n_cols=3,
        figsize_per_subplot=(2.5, 2.5),
        s=3,
        cmap_name="tab20c",
        show_grid=True,
        title="UMAP Visualization by Group"
    )
    plt.savefig("umap_by_groups.pdf", bbox_inches='tight', dpi=300)
    plt.show()
    
    # 示例2: 整体绘制
    fig2, ax2 = umap(
        metadata=metadata,
        split_by_group=False,
        figsize_per_subplot=(4, 2.5),
        s=1,
        cmap_name="Set2",
        show_legend=True,
        title="UMAP Visualization (All Groups)"
    )
    plt.savefig("umap_all_groups.pdf", bbox_inches='tight', dpi=300)
    plt.show()
    
    # 示例3: 自定义参数
    fig3, axes3 = umap(
        metadata=metadata,
        x_col="UMAP1",
        y_col="UMAP2",
        split_by_group=True,
        n_cols=4,
        figsize_per_subplot=(2.5, 2.5),
        s=1.5,
        cmap_name="viridis",
        show_grid=False,
        hide_inner_axis_labels=False,
        x_padding=0.1,
        y_padding=0.1
    )
    plt.show()

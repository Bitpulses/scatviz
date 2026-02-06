"""
修复后的 StandaloneDotPlot 实现
确保 legend 能够正确显示
"""

from __future__ import annotations

from typing import Sequence, Mapping, Literal, TYPE_CHECKING
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colormaps, gridspec
from matplotlib.colors import Normalize
import warnings

if TYPE_CHECKING:
    from anndata import AnnData
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.colors import Colormap


class StandaloneDotPlot:
    """
    完全独立的 DotPlot 实现，不继承 scanpy.BasePlot
    功能：支持灵活的 legend 位置、自定义样式、数值标注等
    """
    
    # 默认值
    DEFAULT_COLORMAP = "RdYlBu_r"
    DEFAULT_DOT_MAX = None
    DEFAULT_DOT_MIN = None
    DEFAULT_SMALLEST_DOT = 0.0
    DEFAULT_LARGEST_DOT = 200.0
    DEFAULT_SIZE_EXPONENT = 1.5
    DEFAULT_LEGEND_WIDTH = 1.5  # 英寸
    DEFAULT_LEGEND_HEIGHT = 1.2  # 英寸
    
    def __init__(
        self,
        adata: AnnData,
        var_names: list[str] | Mapping[str, list[str]],
        groupby: str,
        *,
        use_raw: bool = False,
        layer: str | None = None,
        expression_cutoff: float = 0.0,
        mean_only_expressed: bool = False,
        standard_scale: Literal["var", "group"] | None = None,
        categories_order: Sequence[str] | None = None,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        cmap: str = DEFAULT_COLORMAP,
        dot_max: float | None = DEFAULT_DOT_MAX,
        dot_min: float | None = DEFAULT_DOT_MIN,
        smallest_dot: float = DEFAULT_SMALLEST_DOT,
        largest_dot: float = DEFAULT_LARGEST_DOT,
        size_exponent: float = DEFAULT_SIZE_EXPONENT,
        # 新增个性化参数
        legend_loc: Literal["right", "left", "top", "bottom", "none", "external"] = "right",
        legend_width: float = DEFAULT_LEGEND_WIDTH,
        legend_height: float = DEFAULT_LEGEND_HEIGHT,
        dot_shape: Literal["circle", "square", "diamond"] = "circle",
        color_on: Literal["dot", "square"] = "dot",
        show_values: bool = False,
        value_format: str = "{:.1f}",
        grid_visible: bool = False,
        dot_edge_color: str | None = "black",
        dot_edge_lw: float = 0.2,
        vmin: float | None = None,
        vmax: float | None = None,
    ):
        self.adata = adata
        self.groupby = groupby
        self.var_names = var_names
        self.use_raw = use_raw
        self.layer = layer
        self.expression_cutoff = expression_cutoff
        self.mean_only_expressed = mean_only_expressed
        self.standard_scale = standard_scale
        self.categories_order = categories_order
        self.title = title
        self.figsize = figsize
        
        # 样式参数
        self.cmap = cmap
        self.dot_max = dot_max
        self.dot_min = dot_min
        self.smallest_dot = smallest_dot
        self.largest_dot = largest_dot
        self.size_exponent = size_exponent
        self.legend_loc = legend_loc
        self.legend_width = legend_width
        self.legend_height = legend_height
        self.dot_shape = dot_shape
        self.color_on = color_on
        self.show_values = show_values
        self.value_format = value_format
        self.grid_visible = grid_visible
        self.dot_edge_color = dot_edge_color
        self.dot_edge_lw = dot_edge_lw
        self.vmin = vmin
        self.vmax = vmax
        
        # ===== 关键修复：初始化 legend 相关属性 =====
        # 这些属性在 __init__ 中设置默认值，而不是依赖 legend() 方法
        self.show_size_legend = True
        self.show_colorbar = True
        self.size_legend_title = "Fraction of cells\nin group (%)"
        self.colorbar_title = "Mean expression\nin group"
        
        # 计算数据
        self._prepare_data()
    
    def _prepare_data(self):
        """准备 dot size 和 color 数据"""
        # 获取表达数据
        if self.use_raw and self.adata.raw is not None:
            X = self.adata.raw.X
            var_names = self.adata.raw.var_names
        elif self.layer is not None:
            X = self.adata.layers[self.layer]
            var_names = self.adata.var_names
        else:
            X = self.adata.X
            var_names = self.adata.var_names
        
        # 处理 var_names（支持字典格式）
        if isinstance(self.var_names, dict):
            self.var_labels = []
            self.var_groups = {}
            for group, genes in self.var_names.items():
                self.var_groups[group] = []
                for g in genes:
                    if g in var_names:
                        self.var_labels.append(g)
                        self.var_groups[group].append(g)
        else:
            self.var_labels = [v for v in self.var_names if v in var_names]
            self.var_groups = None
        
        # 获取分组信息
        obs_df = self.adata.obs[[self.groupby]].copy()
        
        # 构建表达矩阵
        var_idx = [var_names.get_loc(v) for v in self.var_labels]
        if hasattr(X, 'toarray'):
            expr = X[:, var_idx].toarray()
        else:
            expr = np.asarray(X[:, var_idx])
        
        # 创建 DataFrame
        self.obs_tidy = pd.DataFrame(
            expr,
            columns=self.var_labels,
            index=self.adata.obs_names
        )
        self.obs_tidy[self.groupby] = self.adata.obs[self.groupby].values
        
        # 计算 dot size（表达比例）
        obs_bool = self.obs_tidy[self.var_labels] > self.expression_cutoff
        self.dot_size_df = (
            obs_bool.groupby(self.obs_tidy[self.groupby]).sum()
            / obs_bool.groupby(self.obs_tidy[self.groupby]).count()
        )
        
        # 计算 dot color（平均表达）
        if self.mean_only_expressed:
            self.dot_color_df = (
                self.obs_tidy[self.var_labels]
                .mask(~obs_bool)
                .groupby(self.obs_tidy[self.groupby])
                .mean()
                .fillna(0)
            )
        else:
            self.dot_color_df = (
                self.obs_tidy[self.var_labels]
                .groupby(self.obs_tidy[self.groupby])
                .mean()
            )
        
        # 标准化
        if self.standard_scale == "group":
            self.dot_color_df = self.dot_color_df.sub(self.dot_color_df.min(1), axis=0)
            self.dot_color_df = self.dot_color_df.div(self.dot_color_df.max(1), axis=0).fillna(0)
        elif self.standard_scale == "var":
            self.dot_color_df -= self.dot_color_df.min(0)
            self.dot_color_df = (self.dot_color_df / self.dot_color_df.max(0)).fillna(0)
        
        # 排序
        if self.categories_order is not None:
            self.dot_size_df = self.dot_size_df.loc[self.categories_order]
            self.dot_color_df = self.dot_color_df.loc[self.categories_order]
        else:
            self.categories_order = list(self.dot_size_df.index)
        
        self.categories = self.categories_order
    
    def style(
        self,
        *,
        cmap: str | None = None,
        dot_max: float | None = None,
        dot_min: float | None = None,
        smallest_dot: float | None = None,
        largest_dot: float | None = None,
        dot_shape: str | None = None,
        color_on: str | None = None,
        grid_visible: bool | None = None,
        dot_edge_color: str | None = None,
        dot_edge_lw: float | None = None,
        **kwargs
    ) -> "StandaloneDotPlot":
        """链式调用设置样式"""
        if cmap is not None:
            self.cmap = cmap
        if dot_max is not None:
            self.dot_max = dot_max
        if dot_min is not None:
            self.dot_min = dot_min
        if smallest_dot is not None:
            self.smallest_dot = smallest_dot
        if largest_dot is not None:
            self.largest_dot = largest_dot
        if dot_shape is not None:
            self.dot_shape = dot_shape
        if color_on is not None:
            self.color_on = color_on
        if grid_visible is not None:
            self.grid_visible = grid_visible
        if dot_edge_color is not None:
            self.dot_edge_color = dot_edge_color
        if dot_edge_lw is not None:
            self.dot_edge_lw = dot_edge_lw
        return self
    
    def legend(
        self,
        *,
        loc: str | None = None,
        show_size_legend: bool = True,
        show_colorbar: bool = True,
        size_title: str = "Fraction of cells\nin group (%)",
        colorbar_title: str = "Mean expression\nin group",
        width: float | None = None,
        height: float | None = None,
        **kwargs
    ) -> "StandaloneDotPlot":
        """链式调用设置图例"""
        if loc is not None:
            self.legend_loc = loc
        self.show_size_legend = show_size_legend
        self.show_colorbar = show_colorbar
        self.size_legend_title = size_title
        self.colorbar_title = colorbar_title
        if width is not None:
            self.legend_width = width
        if height is not None:
            self.legend_height = height
        return self
    
    def _get_marker(self) -> str:
        """获取 matplotlib marker"""
        markers = {"circle": "o", "square": "s", "diamond": "D"}
        return markers.get(self.dot_shape, "o")
    
    def _calculate_sizes(self, frac: np.ndarray) -> tuple[np.ndarray, float, float]:
        """计算点大小"""
        if self.dot_max is None:
            dot_max = np.ceil(np.max(frac) * 10) / 10
        else:
            dot_max = self.dot_max
        
        if self.dot_min is None:
            dot_min = 0.0
        else:
            dot_min = self.dot_min
        
        frac = np.clip(frac, dot_min, dot_max)
        if dot_max != dot_min:
            frac_norm = (frac - dot_min) / (dot_max - dot_min)
        else:
            frac_norm = np.zeros_like(frac)
        
        sizes = frac_norm ** self.size_exponent
        sizes = sizes * (self.largest_dot - self.smallest_dot) + self.smallest_dot
        
        return sizes, dot_min, dot_max
    
    def _plot_main(self, ax: Axes) -> Normalize:
        """绘制主图"""
        color_df = self.dot_color_df
        size_df = self.dot_size_df
        
        y_idx, x_idx = np.indices(color_df.shape)
        y_flat = y_idx.flatten() + 0.5
        x_flat = x_idx.flatten() + 0.5
        
        frac_values = size_df.values.flatten()
        color_values = color_df.values.flatten()
        
        sizes, self._dot_min, self._dot_max = self._calculate_sizes(frac_values)
        
        cmap = colormaps.get_cmap(self.cmap)
        
        # 颜色归一化
        vmin = self.vmin if self.vmin is not None else np.min(color_values)
        vmax = self.vmax if self.vmax is not None else np.max(color_values)
        norm = Normalize(vmin=vmin, vmax=vmax)
        
        if self.color_on == "square":
            # 背景色块 + 空心点
            ax.pcolor(color_df.values, cmap=cmap, norm=norm, zorder=1)
            ax.scatter(
                x_flat, y_flat,
                s=sizes,
                c="none",
                edgecolors=self.dot_edge_color or "black",
                linewidths=self.dot_edge_lw,
                marker=self._get_marker(),
                zorder=10
            )
        else:
            # 彩色点
            colors = cmap(norm(color_values))
            edgecolors = "none" if self.dot_edge_color is None else self.dot_edge_color
            linewidths = 0.0 if self.dot_edge_color is None else self.dot_edge_lw
            
            ax.scatter(
                x_flat, y_flat,
                s=sizes,
                c=colors,
                edgecolors=edgecolors,
                linewidths=linewidths,
                marker=self._get_marker(),
                zorder=10
            )
        
        # 添加数值标注
        if self.show_values:
            for x, y, val in zip(x_flat, y_flat, color_values):
                if not np.isnan(val):
                    text = self.value_format.format(val)
                    ax.text(
                        x, y, text,
                        ha='center', va='center',
                        fontsize=5, color='white' if val > (vmin + vmax)/2 else 'black',
                        weight='bold', zorder=20
                    )
        
        # 设置坐标轴
        ax.set_yticks(np.arange(len(color_df.index)) + 0.5)
        ax.set_yticklabels(color_df.index, fontsize=9)
        ax.set_xticks(np.arange(len(color_df.columns)) + 0.5)
        ax.set_xticklabels(color_df.columns, rotation=90, ha='center', fontsize=9)
        
        # 设置范围
        ax.set_xlim(0, len(color_df.columns))
        ax.set_ylim(len(color_df.index), 0)
        
        # 网格
        if self.grid_visible:
            ax.grid(True, color='gray', linewidth=0.5, alpha=0.3)
            ax.set_axisbelow(True)
        
        # 移除边框
        for spine in ax.spines.values():
            spine.set_visible(False)
        
        if self.title:
            ax.set_title(self.title, fontsize=12, weight='bold')
        
        return norm
    
    def _plot_size_legend(self, ax: Axes, horizontal: bool = False):
        """绘制 size legend"""
        diff = self._dot_max - self._dot_min
        
        if 0.3 < diff <= 0.6:
            step = 0.1
        elif diff <= 0.3:
            step = 0.05
        else:
            step = 0.2
        
        # 生成 size range（确保包含 dot_max）
        size_range = np.arange(self._dot_max, self._dot_min, -step)
        # 如果最后一个值不是 dot_min，添加 dot_min
        if len(size_range) == 0 or not np.isclose(size_range[-1], self._dot_min):
            size_range = np.append(size_range, self._dot_min)
        size_range = size_range[::-1]  # 反转，从大到小
        
        # 计算归一化大小
        if self._dot_max != self._dot_min:
            frac_norm = (size_range - self._dot_min) / (self._dot_max - self._dot_min)
        else:
            frac_norm = np.zeros_like(size_range)
        
        sizes = frac_norm ** self.size_exponent
        sizes = sizes * (self.largest_dot - self.smallest_dot) + self.smallest_dot
        
        # 清除 axes
        ax.clear()
        
        if horizontal:
            # 水平排列
            x = np.linspace(0.1, 0.9, len(sizes))
            y = np.repeat(0.5, len(sizes))
            ax.scatter(x, y, s=sizes, c='gray', edgecolors='black', linewidths=0.5, 
                    marker=self._get_marker(), zorder=10)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{int(x*100)}%" for x in size_range], fontsize=8)
            ax.set_yticks([])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            # 设置标题位置
            ax.set_title(self.size_legend_title, fontsize=9, pad=5)
        else:
            # 垂直排列
            x = np.repeat(0.5, len(sizes))
            y = np.linspace(0.9, 0.1, len(sizes))  # 从上到下
            ax.scatter(x, y, s=sizes, c='gray', edgecolors='black', linewidths=0.5,
                    marker=self._get_marker(), zorder=10)
            ax.set_yticks(y)
            ax.set_yticklabels([f"{int(x*100)}%" for x in size_range], fontsize=8)
            ax.set_xticks([])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            # 设置标题位置
            ax.set_title(self.size_legend_title, fontsize=9, pad=10)
        
        # 移除边框
        for spine in ax.spines.values():
            spine.set_visible(False)
        
        # 确保 axes 可见
        ax.set_visible(True)
    
    def _plot_colorbar(self, ax: Axes, norm: Normalize, horizontal: bool = False):
        """绘制 colorbar"""
        from matplotlib.colorbar import ColorbarBase
        
        # 清除 axes
        ax.clear()
        
        orientation = 'horizontal' if horizontal else 'vertical'
        
        # 创建 colorbar
        cb = ColorbarBase(
            ax, 
            cmap=colormaps.get_cmap(self.cmap), 
            norm=norm, 
            orientation=orientation,
            ticklocation='auto'
        )
        
        # 设置标题
        if horizontal:
            ax.set_title(self.colorbar_title, fontsize=9, pad=5)
        else:
            ax.set_ylabel(self.colorbar_title, fontsize=9)
        
        # 确保 axes 可见
        ax.set_visible(True)
    
    def make_figure(self) -> dict:
        """创建完整图形"""
        n_rows, n_cols = self.dot_color_df.shape
        
        # 自动计算 figsize
        if self.figsize is None:
            base_width = max(6, n_cols * 0.5)
            base_height = max(4, n_rows * 0.4)
        else:
            base_width, base_height = self.figsize
        
        # 计算总尺寸
        if self.legend_loc in ["left", "right"]:
            total_width = base_width + self.legend_width
            total_height = base_height
        elif self.legend_loc in ["top", "bottom"]:
            total_width = base_width
            total_height = base_height + self.legend_height
        else:
            total_width = base_width
            total_height = base_height
        
        self.fig = plt.figure(figsize=(total_width, total_height))
        
        # 创建 grid
        if self.legend_loc == "none":
            main_ax = self.fig.add_subplot(111)
            legend_axes = {}
            
        elif self.legend_loc == "right":
            # 主图 + 右侧 legend
            gs = gridspec.GridSpec(1, 2, width_ratios=[base_width, self.legend_width])
            main_ax = self.fig.add_subplot(gs[0])
            # legend 区域分为上下两部分
            legend_gs = gs[1].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.3)
            legend_axes = {}
            if self.show_size_legend:
                legend_axes['size'] = self.fig.add_subplot(legend_gs[0])
            if self.show_colorbar:
                legend_axes['color'] = self.fig.add_subplot(legend_gs[1])
                
        elif self.legend_loc == "left":
            # 左侧 legend + 主图
            gs = gridspec.GridSpec(1, 2, width_ratios=[self.legend_width, base_width])
            main_ax = self.fig.add_subplot(gs[1])
            legend_gs = gs[0].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.3)
            legend_axes = {}
            if self.show_size_legend:
                legend_axes['size'] = self.fig.add_subplot(legend_gs[0])
            if self.show_colorbar:
                legend_axes['color'] = self.fig.add_subplot(legend_gs[1])
                
        elif self.legend_loc == "top":
            # 顶部 legend + 主图
            gs = gridspec.GridSpec(2, 1, height_ratios=[self.legend_height, base_height])
            main_ax = self.fig.add_subplot(gs[1])
            # legend 区域分为左右两部分
            legend_gs = gs[0].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.3)
            legend_axes = {}
            if self.show_size_legend:
                legend_axes['size'] = self.fig.add_subplot(legend_gs[0])
            if self.show_colorbar:
                legend_axes['color'] = self.fig.add_subplot(legend_gs[1])
                
        elif self.legend_loc == "bottom":
            # 主图 + 底部 legend
            gs = gridspec.GridSpec(2, 1, height_ratios=[base_height, self.legend_height])
            main_ax = self.fig.add_subplot(gs[0])
            legend_gs = gs[1].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.3)
            legend_axes = {}
            if self.show_size_legend:
                legend_axes['size'] = self.fig.add_subplot(legend_gs[0])
            if self.show_colorbar:
                legend_axes['color'] = self.fig.add_subplot(legend_gs[1])
                
        else:
            main_ax = self.fig.add_subplot(111)
            legend_axes = {}
        
        # 绘制主图
        norm = self._plot_main(main_ax)
        
        # 绘制 legend（关键修复：直接检查布尔值，不使用 hasattr）
        horizontal = self.legend_loc in ["top", "bottom"]
        
        if 'size' in legend_axes and self.show_size_legend:
            self._plot_size_legend(legend_axes['size'], horizontal=horizontal)
        if 'color' in legend_axes and self.show_colorbar:
            self._plot_colorbar(legend_axes['color'], norm, horizontal=horizontal)
        
        # 调整布局
        plt.tight_layout()
        
        return {
            'mainplot_ax': main_ax,
            **legend_axes
        }
    
    def show(self):
        """显示图形"""
        if not hasattr(self, 'fig') or self.fig is None:
            self.make_figure()
        plt.show()
        return self
    
    def savefig(self, filename: str, **kwargs):
        """保存图形"""
        if not hasattr(self, 'fig') or self.fig is None:
            self.make_figure()
        self.fig.savefig(filename, bbox_inches='tight', dpi=300, **kwargs)


# ===== 便捷函数 =====

def custom_dotplot(
    adata: AnnData,
    var_names: list[str] | Mapping[str, list[str]],
    groupby: str,
    *,
    legend_loc: str = "right",
    return_fig: bool = False,
    show: bool = True,
    **kwargs
):
    """
    创建自定义 dotplot
    
    Parameters
    ----------
    adata : AnnData
    var_names : list or dict
    groupby : str
    legend_loc : str
        'right', 'left', 'top', 'bottom', 'none'
    return_fig : bool
        返回对象而不是显示
    show : bool
        是否立即显示
    **kwargs
        传递给 StandaloneDotPlot
    
    Returns
    -------
    StandaloneDotPlot or None
    """
    dp = StandaloneDotPlot(adata, var_names, groupby, legend_loc=legend_loc, **kwargs)
    
    if return_fig:
        return dp
    
    axes_dict = dp.make_figure()
    
    if show:
        plt.show()
    
    return axes_dict


# ===== 测试代码 =====

if __name__ == "__main__":
    import scanpy as sc
    
    # 加载数据
    adata = sc.datasets.pbmc68k_reduced()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    
    markers = {
        "T-cell": ["CD3D", "CD3E"],
        "B-cell": ["CD79A", "CD79B", "MS4A1"],
        "Monocyte": ["LYZ", "CD14"],
    }
    
    print("测试1: 默认图例在右侧")
    dp1 = StandaloneDotPlot(adata, markers, groupby="bulk_labels")
    dp1.make_figure()
    plt.savefig("test_right.png", dpi=150, bbox_inches="tight")
    print("已保存 test_right.png")
    plt.close()
    
    print("测试2: 图例在左侧")
    dp2 = StandaloneDotPlot(adata, markers, groupby="bulk_labels", legend_loc="left")
    dp2.make_figure()
    plt.savefig("test_left.png", dpi=150, bbox_inches="tight")
    print("已保存 test_left.png")
    plt.close()
    
    print("测试3: 图例在顶部，链式调用")
    dp3 = (StandaloneDotPlot(adata, markers, groupby="bulk_labels", legend_loc="top")
           .style(cmap="viridis", dot_shape="square")
           .legend(size_title="Cell %", colorbar_title="Avg Exp"))
    dp3.make_figure()
    plt.savefig("test_top.png", dpi=150, bbox_inches="tight")
    print("已保存 test_top.png")
    plt.close()
    
    print("测试4: 图例在底部，显示数值")
    dp4 = StandaloneDotPlot(
        adata, markers, groupby="bulk_labels",
        legend_loc="bottom",
        show_values=True,
        value_format="{:.1f}"
    )
    dp4.make_figure()
    plt.savefig("test_bottom.png", dpi=150, bbox_inches="tight")
    print("已保存 test_bottom.png")
    plt.close()
    
    print("测试5: 无图例")
    dp5 = StandaloneDotPlot(adata, markers, groupby="bulk_labels", legend_loc="none")
    dp5.make_figure()
    plt.savefig("test_none.png", dpi=150, bbox_inches="tight")
    print("已保存 test_none.png")
    plt.close()
    
    print("所有测试完成！")

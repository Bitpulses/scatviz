"""
修复版 StandaloneDotPlot - 确保 top 和 bottom legend 排布完全一致
"""

from __future__ import annotations

from typing import Sequence, Mapping, Literal, TYPE_CHECKING
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colormaps, gridspec
from matplotlib.colors import Normalize

if TYPE_CHECKING:
    from anndata import AnnData
    from matplotlib.axes import Axes


class StandaloneDotPlot:
    """
    优化版 DotPlot - top 和 bottom legend 排布完全一致
    """
    
    DEFAULT_COLORMAP = "Reds"
    DEFAULT_DOT_MAX = None
    DEFAULT_DOT_MIN = None
    DEFAULT_SMALLEST_DOT = 0.0
    DEFAULT_LARGEST_DOT = 200.0
    DEFAULT_SIZE_EXPONENT = 1.5
    
    # Legend 尺寸
    DEFAULT_LEGEND_WIDTH_VERTICAL = 0.25      # left/right
    DEFAULT_LEGEND_WIDTH_HORIZONTAL = 0.15    # top/bottom 占主图宽度比例
    DEFAULT_LEGEND_HEIGHT = 0.4              # 高度减半
    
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
        legend_loc: Literal["right", "left", "top", "bottom", "none"] = "right",
        legend_align: Literal["left", "center", "right"] = "right",
        legend_width: float | None = None,
        legend_height: float | None = None,
        spines: Literal["left_bottom", "all", "remove"] = "left_bottom",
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
        
        self.cmap = cmap
        self.dot_max = dot_max
        self.dot_min = dot_min
        self.smallest_dot = smallest_dot
        self.largest_dot = largest_dot
        self.size_exponent = size_exponent
        self.legend_loc = legend_loc
        self.legend_align = legend_align
        self.spines = spines
        self.dot_shape = dot_shape
        self.color_on = color_on
        self.show_values = show_values
        self.value_format = value_format
        self.grid_visible = grid_visible
        self.dot_edge_color = dot_edge_color
        self.dot_edge_lw = dot_edge_lw
        self.vmin = vmin
        self.vmax = vmax
        
        self.legend_width = legend_width
        self.legend_height = legend_height or self.DEFAULT_LEGEND_HEIGHT
        
        self.show_size_legend = True
        self.show_colorbar = True
        self.size_legend_title = "Fraction of cells\nin group"
        self.colorbar_title = "Mean expression\nin group"
        
        self._prepare_data()
    
    def _get_effective_legend_width(self, is_vertical: bool) -> float:
        if self.legend_width is not None:
            return self.legend_width
        if is_vertical:
            return self.DEFAULT_LEGEND_WIDTH_VERTICAL
        return self.DEFAULT_LEGEND_WIDTH_HORIZONTAL
    
    def _prepare_data(self):
        if self.use_raw and self.adata.raw is not None:
            X = self.adata.raw.X
            var_names = self.adata.raw.var_names
        elif self.layer is not None:
            X = self.adata.layers[self.layer]
            var_names = self.adata.var_names
        else:
            X = self.adata.X
            var_names = self.adata.var_names
        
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
        
        var_idx = [var_names.get_loc(v) for v in self.var_labels]
        if hasattr(X, 'toarray'):
            expr = X[:, var_idx].toarray()
        else:
            expr = np.asarray(X[:, var_idx])
        
        self.obs_tidy = pd.DataFrame(
            expr,
            columns=self.var_labels,
            index=self.adata.obs_names
        )
        self.obs_tidy[self.groupby] = self.adata.obs[self.groupby].values
        
        obs_bool = self.obs_tidy[self.var_labels] > self.expression_cutoff
        self.dot_size_df = (
            obs_bool.groupby(self.obs_tidy[self.groupby]).sum()
            / obs_bool.groupby(self.obs_tidy[self.groupby]).count()
        )
        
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
        
        if self.standard_scale == "group":
            self.dot_color_df = self.dot_color_df.sub(self.dot_color_df.min(1), axis=0)
            self.dot_color_df = self.dot_color_df.div(self.dot_color_df.max(1), axis=0).fillna(0)
        elif self.standard_scale == "var":
            self.dot_color_df -= self.dot_color_df.min(0)
            self.dot_color_df = (self.dot_color_df / self.dot_color_df.max(0)).fillna(0)
        
        if self.categories_order is not None:
            self.dot_size_df = self.dot_size_df.loc[self.categories_order]
            self.dot_color_df = self.dot_color_df.loc[self.categories_order]
        else:
            self.categories_order = list(self.dot_size_df.index)
        
        self.categories = self.categories_order
    
    def style(self, *, cmap=None, dot_max=None, dot_min=None, 
              smallest_dot=None, largest_dot=None, dot_shape=None,
              color_on=None, grid_visible=None, dot_edge_color=None,
              dot_edge_lw=None, spines=None, **kwargs):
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
        if spines is not None:
            self.spines = spines
        return self
    
    def legend(self, *, loc=None, align=None, show_size_legend=True,
               show_colorbar=True, size_title="Fraction of cells\nin group",
               colorbar_title="Mean expression\nin group", width=None,
               height=None, **kwargs):
        if loc is not None:
            self.legend_loc = loc
        if align is not None:
            self.legend_align = align
        self.show_size_legend = show_size_legend
        self.show_colorbar = show_colorbar
        self.size_legend_title = size_title
        self.colorbar_title = colorbar_title
        if width is not None:
            self.legend_width = width
        if height is not None:
            self.legend_height = height
        return self
    
    def _get_marker(self):
        markers = {"circle": "o", "square": "s", "diamond": "D"}
        return markers.get(self.dot_shape, "o")
    
    def _calculate_sizes(self, frac):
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
    
    def _setup_spines(self, ax):
        if self.spines == "remove":
            for spine in ax.spines.values():
                spine.set_visible(False)
        elif self.spines == "all":
            for spine in ax.spines.values():
                spine.set_visible(True)
        elif self.spines == "left_bottom":
            for spine_name, spine in ax.spines.items():
                spine.set_visible(spine_name in ["left", "bottom"])
    
    def _plot_main(self, ax):
        color_df = self.dot_color_df
        size_df = self.dot_size_df
        
        y_idx, x_idx = np.indices(color_df.shape)
        y_flat = y_idx.flatten() + 0.5
        x_flat = x_idx.flatten() + 0.5
        
        frac_values = size_df.values.flatten()
        color_values = color_df.values.flatten()
        
        sizes, self._dot_min, self._dot_max = self._calculate_sizes(frac_values)
        cmap = colormaps.get_cmap(self.cmap)
        
        vmin = self.vmin if self.vmin is not None else np.min(color_values)
        vmax = self.vmax if self.vmax is not None else np.max(color_values)
        norm = Normalize(vmin=vmin, vmax=vmax)
        
        if self.color_on == "square":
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
        
        if self.show_values:
            for x, y, val in zip(x_flat, y_flat, color_values):
                if not np.isnan(val):
                    text = self.value_format.format(val)
                    ax.text(x, y, text, ha='center', va='center',
                           fontsize=5, color='white' if val > (vmin+vmax)/2 else 'black',
                           weight='bold', zorder=20)
        
        ax.set_yticks(np.arange(len(color_df.index)) + 0.5)
        ax.set_yticklabels(color_df.index, fontsize=9)
        ax.set_xticks(np.arange(len(color_df.columns)) + 0.5)
        ax.set_xticklabels(color_df.columns, rotation=90, ha='center', fontsize=9)
        
        ax.set_xlim(0, len(color_df.columns))
        ax.set_ylim(len(color_df.index), 0)
        
        self._setup_spines(ax)
        
        if self.grid_visible:
            ax.grid(True, color='gray', linewidth=0.5, alpha=0.3)
            ax.set_axisbelow(True)
        
        if self.title:
            ax.set_title(self.title, fontsize=12, weight='bold')
        
        return norm
    
    def _plot_size_legend(self, ax, horizontal=False, show_percent=True):
        diff = self._dot_max - self._dot_min
        
        if 0.3 < diff <= 0.6:
            step = 0.1
        elif diff <= 0.3:
            step = 0.05
        else:
            step = 0.2
        
        size_range = np.arange(self._dot_max, self._dot_min, -step)
        if len(size_range) == 0 or not np.isclose(size_range[-1], self._dot_min):
            size_range = np.append(size_range, self._dot_min)
        size_range = size_range[::-1]
        
        if self._dot_max != self._dot_min:
            frac_norm = (size_range - self._dot_min) / (self._dot_max - self._dot_min)
        else:
            frac_norm = np.zeros_like(size_range)
        
        sizes = frac_norm ** self.size_exponent
        sizes = sizes * (self.largest_dot - self.smallest_dot) + self.smallest_dot
        
        ax.clear()
        
        if horizontal:
            # 水平排列（top/bottom 使用）
            x = np.linspace(0.1, 0.9, len(sizes))
            y = np.repeat(0.5, len(sizes))
            ax.scatter(x, y, s=sizes, c='gray', edgecolors='black', 
                      linewidths=0.5, marker=self._get_marker(), zorder=10)
            ax.set_xticks(x)
            labels = [f"{int(x*100)}" for x in size_range]  # 去掉 %
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_yticks([])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(self.size_legend_title, fontsize=9, pad=5)
        else:
            # 垂直排列（left/right 使用）
            x = np.repeat(0.5, len(sizes))
            y = np.linspace(0.9, 0.1, len(sizes))
            ax.scatter(x, y, s=sizes, c='gray', edgecolors='black',
                      linewidths=0.5, marker=self._get_marker(), zorder=10)
            ax.set_yticks(y)
            labels = [f"{int(x*100)}%" for x in size_range]  # 显示 %
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xticks([])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(self.size_legend_title, fontsize=9, pad=10)
        
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_visible(True)
    
    def _plot_colorbar(self, ax, norm, horizontal=False):
        from matplotlib.colorbar import ColorbarBase
        
        ax.clear()
        orientation = 'horizontal' if horizontal else 'vertical'
        
        cb = ColorbarBase(
            ax, 
            cmap=colormaps.get_cmap(self.cmap), 
            norm=norm, 
            orientation=orientation,
            ticklocation='auto'
        )
        
        if horizontal:
            ax.set_title(self.colorbar_title, fontsize=9, pad=5)
        else:
            ax.set_ylabel(self.colorbar_title, fontsize=9)
        
        ax.set_visible(True)
    
    def _create_gridspec(self, n_rows, n_cols):
        """
        关键修改：确保 top 和 bottom 使用完全相同的 legend 排布逻辑
        """
        # 自动计算 figsize
        if self.figsize is None:
            base_width = max(6, n_cols * 0.5)
            base_height = max(4, n_rows * 0.4)
        else:
            base_width, base_height = self.figsize
        
        # ====== 无 legend ======
        if self.legend_loc == "none":
            fig = plt.figure(figsize=(base_width, base_height))
            main_ax = fig.add_subplot(111)
            return fig, main_ax, {}, "none"
        
        # ====== 垂直布局：left/right ======
        elif self.legend_loc in ["left", "right"]:
            legend_w = self._get_effective_legend_width(is_vertical=True)
            total_width = base_width + legend_w
            
            fig = plt.figure(figsize=(total_width, base_height))
            
            if self.legend_loc == "right":
                # [主图 | legend]
                gs = gridspec.GridSpec(1, 2, width_ratios=[base_width, legend_w])
                main_ax = fig.add_subplot(gs[0])
                legend_gs = gs[1].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.3)
            else:
                # [legend | 主图]
                gs = gridspec.GridSpec(1, 2, width_ratios=[legend_w, base_width])
                main_ax = fig.add_subplot(gs[1])
                legend_gs = gs[0].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.3)
            
            legend_axes = {}
            if self.show_size_legend:
                legend_axes['size'] = fig.add_subplot(legend_gs[0])
            if self.show_colorbar:
                legend_axes['color'] = fig.add_subplot(legend_gs[1])
            
            return fig, main_ax, legend_axes, "vertical"
        
        # ====== 水平布局：top/bottom（完全相同的逻辑）======
        else:  # "top" 或 "bottom"
            legend_w_ratio = self._get_effective_legend_width(is_vertical=False)
            legend_h = self.legend_height
            
            total_height = base_height + legend_h
            fig = plt.figure(figsize=(base_width, total_height))
            
            # 创建主 grid
            if self.legend_loc == "top":
                # [legend 区域 | 主图]
                gs = gridspec.GridSpec(2, 1, height_ratios=[legend_h, base_height])
                main_ax = fig.add_subplot(gs[1])
                legend_area = gs[0]
            else:  # bottom
                # [主图 | legend 区域]
                gs = gridspec.GridSpec(2, 1, height_ratios=[base_height, legend_h])
                main_ax = fig.add_subplot(gs[0])
                legend_area = gs[1]
            
            # ===== 关键：在 legend 区域内创建子 grid（top 和 bottom 完全相同）=====
            # 先创建一个占位 grid 来控制整体宽度和对齐
            if self.legend_align == "left":
                # 左对齐：[legend(30%) | 空白(70%)]
                outer_gs = legend_area.subgridspec(
                    1, 2, width_ratios=[legend_w_ratio, 1 - legend_w_ratio], wspace=0.02
                )
                legend_content_gs = outer_gs[0].subgridspec(
                    1, 2, width_ratios=[1, 1], wspace=0.15
                )
                
            elif self.legend_align == "right":
                # 右对齐：[空白(70%) | legend(30%)]
                outer_gs = legend_area.subgridspec(
                    1, 2, width_ratios=[1 - legend_w_ratio, legend_w_ratio], wspace=0.02
                )
                legend_content_gs = outer_gs[1].subgridspec(
                    1, 2, width_ratios=[1, 1], wspace=0.15
                )
                
            else:  # center
                # 居中：[空白(35%) | legend(30%) | 空白(35%)]
                outer_gs = legend_area.subgridspec(
                    1, 3, 
                    width_ratios=[(1 - legend_w_ratio) / 2, legend_w_ratio, (1 - legend_w_ratio) / 2],
                    wspace=0.02
                )
                legend_content_gs = outer_gs[1].subgridspec(
                    1, 2, width_ratios=[1, 1], wspace=0.15
                )
            
            # 创建 legend axes：左右排列 size 和 colorbar
            legend_axes = {}
            if self.show_size_legend:
                legend_axes['size'] = fig.add_subplot(legend_content_gs[0])
            if self.show_colorbar:
                legend_axes['color'] = fig.add_subplot(legend_content_gs[1])
            
            return fig, main_ax, legend_axes, "horizontal"
    
    def make_figure(self):
        n_rows, n_cols = self.dot_color_df.shape
        
        fig, main_ax, legend_axes, layout_type = self._create_gridspec(n_rows, n_cols)
        self.fig = fig
        
        # 绘制主图
        norm = self._plot_main(main_ax)
        
        # 绘制 legend
        is_horizontal = (layout_type == "horizontal")
        
        if 'size' in legend_axes and self.show_size_legend:
            self._plot_size_legend(
                legend_axes['size'], 
                horizontal=is_horizontal,
                show_percent=not is_horizontal
            )
        if 'color' in legend_axes and self.show_colorbar:
            self._plot_colorbar(legend_axes['color'], norm, horizontal=is_horizontal)
        
        plt.tight_layout()
        
        return {'mainplot_ax': main_ax, **legend_axes}
    
    def show(self):
        if not hasattr(self, 'fig') or self.fig is None:
            self.make_figure()
        plt.show()
        return self
    
    def savefig(self, filename, **kwargs):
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
    legend_align: str = "right",
    spines: str = "left_bottom",
    return_fig: bool = False,
    show: bool = True,
    **kwargs
):
    dp = StandaloneDotPlot(
        adata, var_names, groupby,
        legend_loc=legend_loc,
        legend_align=legend_align,
        spines=spines,
        **kwargs
    )
    
    if return_fig:
        return dp
    
    axes_dict = dp.make_figure()
    if show:
        plt.show()
    return axes_dict


# # ===== 对比测试：验证 top 和 bottom 完全一致 =====

# if __name__ == "__main__":
#     import scanpy as sc
    
#     adata = sc.datasets.pbmc68k_reduced()
#     sc.pp.normalize_total(adata, target_sum=1e4)
#     sc.pp.log1p(adata)
    
#     markers = {
#         "T-cell": ["CD3D", "CD3E"],
#         "B-cell": ["CD79A", "CD79B", "MS4A1"],
#         "Monocyte": ["LYZ", "CD14"],
#     }
    
#     print("=" * 60)
#     print("对比测试：top 和 bottom legend 排布")
#     print("=" * 60)
    
#     # 测试1: top
#     print("\n1. Legend TOP (右对齐)")
#     dp_top = StandaloneDotPlot(
#         adata, markers, groupby="bulk_labels",
#         legend_loc="top",
#         legend_align="right"
#     )
#     dp_top.make_figure()
#     plt.savefig("test_top_layout.png", dpi=150, bbox_inches="tight")
#     print("   - 排布: 水平，size + colorbar 左右排列")
#     print("   - 宽度: 占主图 30%")
#     print("   - 高度: 0.5 (减半)")
#     print("   - 对齐: 右对齐")
#     print("   - 已保存: test_top_layout.png")
#     plt.close()
    
#     # 测试2: bottom（应该和 top 完全一致，只是位置在底部）
#     print("\n2. Legend BOTTOM (右对齐) - 应与 TOP 完全一致")
#     dp_bottom = StandaloneDotPlot(
#         adata, markers, groupby="bulk_labels",
#         legend_loc="bottom",
#         legend_align="right"
#     )
#     dp_bottom.make_figure()
#     plt.savefig("test_bottom_layout.png", dpi=150, bbox_inches="tight")
#     print("   - 排布: 水平，size + colorbar 左右排列")
#     print("   - 宽度: 占主图 30%")
#     print("   - 高度: 0.5 (减半)")
#     print("   - 对齐: 右对齐")
#     print("   - 已保存: test_bottom_layout.png")
#     plt.close()
    
#     # 测试3: top left
#     print("\n3. Legend TOP (左对齐)")
#     dp_top_left = StandaloneDotPlot(
#         adata, markers, groupby="bulk_labels",
#         legend_loc="top",
#         legend_align="left"
#     )
#     dp_top_left.make_figure()
#     plt.savefig("test_top_left.png", dpi=150, bbox_inches="tight")
#     plt.close()
    
#     # 测试4: bottom left
#     print("\n4. Legend BOTTOM (左对齐)")
#     dp_bottom_left = StandaloneDotPlot(
#         adata, markers, groupby="bulk_labels",
#         legend_loc="bottom",
#         legend_align="left"
#     )
#     dp_bottom_left.make_figure()
#     plt.savefig("test_bottom_left.png", dpi=150, bbox_inches="tight")
#     plt.close()
    
#     # 测试5: top center
#     print("\n5. Legend TOP (居中)")
#     dp_top_center = StandaloneDotPlot(
#         adata, markers, groupby="bulk_labels",
#         legend_loc="top",
#         legend_align="center"
#     )
#     dp_top_center.make_figure()
#     plt.savefig("test_top_center.png", dpi=150, bbox_inches="tight")
#     plt.close()
    
#     # 测试6: bottom center
#     print("\n6. Legend BOTTOM (居中)")
#     dp_bottom_center = StandaloneDotPlot(
#         adata, markers, groupby="bulk_labels",
#         legend_loc="bottom",
#         legend_align="center"
#     )
#     dp_bottom_center.make_figure()
#     plt.savefig("test_bottom_center.png", dpi=150, bbox_inches="tight")
#     plt.close()
    
#     # 测试7: left（垂直，显示%）
#     print("\n7. Legend LEFT (垂直，显示 %)")
#     dp_left = StandaloneDotPlot(
#         adata, markers, groupby="bulk_labels",
#         legend_loc="left"
#     )
#     dp_left.make_figure()
#     plt.savefig("test_left_vertical.png", dpi=150, bbox_inches="tight")
#     plt.close()
    
#     # 测试8: right（垂直，显示%）
#     print("\n8. Legend RIGHT (垂直，显示 %)")
#     dp_right = StandaloneDotPlot(
#         adata, markers, groupby="bulk_labels",
#         legend_loc="right"
#     )
#     dp_right.make_figure()
#     plt.savefig("test_right_vertical.png", dpi=150, bbox_inches="tight")
#     plt.close()
    
#     print("\n" + "=" * 60)
#     print("所有测试完成！")
#     print("关键验证点：")
#     print("- test_top_layout.png 和 test_bottom_layout.png 应该看起来完全一样")
#     print("- 只是 legend 位置一个在顶部一个在底部")
#     print("- 都是水平排列，size + colorbar 左右排列")
#     print("- 都不显示 % 符号")
#     print("=" * 60)

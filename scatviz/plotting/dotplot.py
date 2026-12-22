from __future__ import annotations

from typing import TYPE_CHECKING
import warnings

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
import matplotlib.pyplot as plt
import matplotlib.colorbar

from scanpy import logging as logg
from scanpy._settings import settings
from scanpy._utils import _doc_params, _empty
from scanpy.plotting._baseplot_class import BasePlot, doc_common_groupby_plot_args
from scanpy.plotting._docs import doc_common_plot_args, doc_show_save_ax, doc_vboundnorm
from scanpy.plotting._utils import (
    _dk,
    check_colornorm,
    fix_kwds,
    make_grid_spec,
    savefig_or_show,
)


def _create_white_to_color_gradient(color: str) -> Colormap:
    """Create a colormap gradient from white to the specified color."""
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    
    r, g, b = to_rgb(color)
    cdict = {
        'red': [[0.0, 1.0, 1.0], [1.0, r, r]],
        'green': [[0.0, 1.0, 1.0], [1.0, g, g]],
        'blue': [[0.0, 1.0, 1.0], [1.0, b, b]],
    }
    return LinearSegmentedColormap(f'white_to_{color}', cdict)


def _set_xlabel_rotation(ax, xlabels_rotation: dict | None) -> None:
    """Apply the x-axis tick label rotation shared by the dot and matrix plots."""
    if xlabels_rotation is None:
        xlabels_rotation = {"rotation": 45, "ha": "right", "va": "top"}
    rotation = xlabels_rotation.get("rotation", 45)
    ha = xlabels_rotation.get("ha", "right")
    va = xlabels_rotation.get("va", "top")
    ax.set_xticks(ax.get_xticks())
    plt.sca(ax)
    plt.xticks(rotation=rotation, ha=ha, va=va, rotation_mode="anchor")


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Literal, Self

    import pandas as pd
    from anndata import AnnData
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap, Normalize

    from scanpy._utils import Empty
    from scanpy.plotting._baseplot_class import _VarNames
    from scanpy.plotting._utils import ColorLike, _AxesSubplot


@_doc_params(common_plot_args=doc_common_plot_args)
class DotPlot(BasePlot):
    DEFAULT_SAVE_PREFIX = "dotplot_"
    DEFAULT_COLORMAP = "Reds"
    DEFAULT_COLOR_ON = "dot"
    DEFAULT_DOT_MAX = None
    DEFAULT_DOT_MIN = None
    DEFAULT_SMALLEST_DOT = 0.0
    DEFAULT_LARGEST_DOT = 200.0
    DEFAULT_SHOW_DOT_EDGE = True
    DEFAULT_DOT_EDGECOLOR = "black"
    DEFAULT_DOT_EDGELW = 0.5
    DEFAULT_SIZE_EXPONENT = 1.5
    DEFAULT_DOT_SHAPE = "o"
    DEFAULT_MATRIX_MODE = False
    DEFAULT_MATRIX_EDGE_COLOR = "gray"
    DEFAULT_MATRIX_EDGE_LW = 0.1
    DEFAULT_XLABELS_ROTATION = {"rotation": 45, "ha": "right", "va": "top"}

    DEFAULT_SIZE_LEGEND_TITLE = "Fraction of cells\nin group (%)"
    DEFAULT_COLOR_LEGEND_TITLE = "Mean expression\nin group"
    DEFAULT_LEGENDS_WIDTH = 1.5
    DEFAULT_PLOT_X_PADDING = 0.8
    DEFAULT_PLOT_Y_PADDING = 1.0

    def __init__(  # noqa: PLR0913
        self,
        adata: AnnData,
        var_names: _VarNames | Mapping[str, _VarNames],
        groupby: str | Sequence[str],
        *,
        use_raw: bool | None = None,
        log: bool = False,
        num_categories: int = 7,
        categories_order: Sequence[str] | None = None,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        gene_symbols: str | None = None,
        var_group_positions: Sequence[tuple[int, int]] | None = None,
        var_group_labels: Sequence[str] | None = None,
        var_group_rotation: float | None = None,
        layer: str | None = None,
        expression_cutoff: float = 0.0,
        mean_only_expressed: bool = False,
        standard_scale: Literal["var", "group"] | None = None,
        dot_color_df: pd.DataFrame | None = None,
        dot_size_df: pd.DataFrame | None = None,
        ax: _AxesSubplot | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Normalize | None = None,
        group_colors: Mapping[str, ColorLike] | None = None,
        **kwds,
    ) -> None:
        BasePlot.__init__(
            self,
            adata,
            var_names,
            groupby,
            use_raw=use_raw,
            log=log,
            num_categories=num_categories,
            categories_order=categories_order,
            title=title,
            figsize=figsize,
            gene_symbols=gene_symbols,
            var_group_positions=var_group_positions,
            var_group_labels=var_group_labels,
            var_group_rotation=var_group_rotation,
            layer=layer,
            ax=ax,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            norm=norm,
            **kwds,
        )

        self.cmap = self.DEFAULT_COLORMAP
        self.dot_max = self.DEFAULT_DOT_MAX
        self.dot_min = self.DEFAULT_DOT_MIN
        self.smallest_dot = self.DEFAULT_SMALLEST_DOT
        self.largest_dot = self.DEFAULT_LARGEST_DOT
        self.color_on = self.DEFAULT_COLOR_ON
        self.size_exponent = self.DEFAULT_SIZE_EXPONENT
        self.grid = False
        self.plot_x_padding = self.DEFAULT_PLOT_X_PADDING
        self.plot_y_padding = self.DEFAULT_PLOT_Y_PADDING

        self.dot_edge_color = self.DEFAULT_DOT_EDGECOLOR
        self.dot_edge_lw = self.DEFAULT_DOT_EDGELW
        self.show_dot_edge = self.DEFAULT_SHOW_DOT_EDGE
        self.dot_shape = self.DEFAULT_DOT_SHAPE
        self.matrix_mode = self.DEFAULT_MATRIX_MODE
        self.xlabels_rotation = self.DEFAULT_XLABELS_ROTATION

        self.color_legend_title = self.DEFAULT_COLOR_LEGEND_TITLE
        self.size_title = self.DEFAULT_SIZE_LEGEND_TITLE
        self.legends_width = self.DEFAULT_LEGENDS_WIDTH
        self.show_size_legend = True
        self.show_colorbar = True

        self.standard_scale = standard_scale
        self.expression_cutoff = expression_cutoff
        self.mean_only_expressed = mean_only_expressed
        self.dot_color_df, self.dot_size_df = self._prepare_dot_data(
            dot_color_df, dot_size_df
        )
        self.group_cmaps = self._prepare_group_cmaps(group_colors)

    def _prepare_group_cmaps(
        self, group_colors: Mapping[str, ColorLike] | None
    ) -> dict[str, Colormap] | None:
        if group_colors is None:
            return None
        group_cmaps = {}
        missing_groups = []
        for group in self.dot_color_df.index:
            if group in group_colors:
                group_cmaps[group] = _create_white_to_color_gradient(
                    group_colors[group]
                )
            else:
                # Resolve the fallback at draw time so that style(cmap=...) still
                # affects the groups without a custom color
                group_cmaps[group] = None
                missing_groups.append(group)
        if missing_groups:
            warnings.warn(
                f"The following groups will use the default colormap as no "
                f"specific colors were assigned: {missing_groups}",
                UserWarning,
            )
        return group_cmaps

    def _prepare_dot_data(
        self, dot_color_df: pd.DataFrame | None, dot_size_df: pd.DataFrame | None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Calculate the dataframes for dot size and color.

        Refactored to helper to satisfy complexity checks.
        """
        obs_bool = self.obs_tidy > self.expression_cutoff

        if dot_size_df is None:
            dot_size_df = (
                obs_bool.groupby(level=0, observed=True).sum()
                / obs_bool.groupby(level=0, observed=True).count()
            )

        if dot_color_df is None:
            if self.mean_only_expressed:
                dot_color_df = (
                    self.obs_tidy
                    .mask(~obs_bool)
                    .groupby(level=0, observed=True)
                    .mean()
                    .fillna(0)
                )
            else:
                dot_color_df = self.obs_tidy.groupby(level=0, observed=True).mean()

            if self.standard_scale == "group":
                dot_color_df = dot_color_df.sub(dot_color_df.min(axis=1), axis=0)
                dot_color_df = dot_color_df.div(
                    dot_color_df.max(axis=1), axis=0
                ).fillna(0)
            elif self.standard_scale == "var":
                dot_color_df -= dot_color_df.min(axis=0)
                dot_color_df = (dot_color_df / dot_color_df.max(axis=0)).fillna(0)
            elif self.standard_scale is None:
                pass
            else:
                logg.warning("Unknown type for standard_scale, ignored")
        else:
            if dot_color_df.shape != dot_size_df.shape:
                logg.error(
                    "the given dot_color_df data frame has a different shape than "
                    "the data frame used for the dot size. Both data frames need "
                    "to have the same index and columns"
                )

            unique_var_names, unique_idx = np.unique(
                dot_color_df.columns, return_index=True
            )
            if len(unique_var_names) != len(self.var_names):
                dot_color_df = dot_color_df.iloc[:, unique_idx]

            dot_color_df = dot_color_df.loc[dot_size_df.index][dot_size_df.columns]

        order = (
            self.categories_order
            if self.categories_order is not None
            else self.categories
        )
        dot_color_df, dot_size_df = (
            df.loc[order] for df in (dot_color_df, dot_size_df)
        )

        return dot_color_df, dot_size_df

    def style(  # noqa: PLR0913
        self,
        *,
        cmap: Colormap | str | None | Empty = _empty,
        color_on: Literal["dot", "square"] | Empty = _empty,
        dot_max: float | None | Empty = _empty,
        dot_min: float | None | Empty = _empty,
        smallest_dot: float | Empty = _empty,
        largest_dot: float | Empty = _empty,
        show_dot_edge: bool | Empty = _empty,
        dot_edge_color: ColorLike | None | Empty = _empty,
        dot_edge_lw: float | None | Empty = _empty,
        size_exponent: float | Empty = _empty,
        grid: bool | Empty = _empty,
        x_padding: float | Empty = _empty,
        y_padding: float | Empty = _empty,
        dot_shape: str | Empty = _empty,
        matrix_mode: bool | Empty = _empty,
        xlabels_rotation: dict | Empty = _empty,
    ) -> Self:
        super().style(cmap=cmap)

        if dot_max is not _empty:
            self.dot_max = dot_max
        if dot_min is not _empty:
            self.dot_min = dot_min
        if smallest_dot is not _empty:
            self.smallest_dot = smallest_dot
        if largest_dot is not _empty:
            self.largest_dot = largest_dot
        if color_on is not _empty:
            self.color_on = color_on
        if size_exponent is not _empty:
            self.size_exponent = size_exponent
        if show_dot_edge is not _empty:
            self.show_dot_edge = show_dot_edge
        if dot_edge_color is not _empty:
            self.dot_edge_color = dot_edge_color
        if dot_edge_lw is not _empty:
            self.dot_edge_lw = dot_edge_lw
        if grid is not _empty:
            self.grid = grid
        if x_padding is not _empty:
            self.plot_x_padding = x_padding
        if y_padding is not _empty:
            self.plot_y_padding = y_padding
        if dot_shape is not _empty:
            self.dot_shape = dot_shape
        if matrix_mode is not _empty:
            self.matrix_mode = matrix_mode
        if xlabels_rotation is not _empty:
            self.xlabels_rotation = xlabels_rotation

        return self

    def legend(
        self,
        *,
        show: bool | None = True,
        show_size_legend: bool | None = True,
        show_colorbar: bool | None = True,
        size_title: str | None = DEFAULT_SIZE_LEGEND_TITLE,
        colorbar_title: str | None = DEFAULT_COLOR_LEGEND_TITLE,
        width: float | None = DEFAULT_LEGENDS_WIDTH,
    ) -> Self:
        if not show:
            self.legends_width = 0
        else:
            self.color_legend_title = colorbar_title
            self.size_title = size_title
            self.legends_width = width
            self.show_size_legend = show_size_legend
            self.show_colorbar = show_colorbar

        return self

    def _plot_size_legend(self, size_legend_ax: Axes):
        diff = self.dot_max - self.dot_min
        if 0.3 < diff <= 0.6:
            step = 0.1
        elif diff <= 0.3:
            step = 0.05
        else:
            step = 0.2
        size_range = np.arange(self.dot_max, self.dot_min, step * -1)[::-1]
        if self.dot_min != 0 or self.dot_max != 1:
            dot_range = self.dot_max - self.dot_min
            size_values = (size_range - self.dot_min) / dot_range
        else:
            size_values = size_range

        size = size_values**self.size_exponent
        size = size * (self.largest_dot - self.smallest_dot) + self.smallest_dot

        edge_color = self.dot_edge_color if self.show_dot_edge else "none"
        edge_lw = self.dot_edge_lw if self.show_dot_edge else 0.0

        size_legend_ax.scatter(
            np.arange(len(size)) + 0.5,
            np.repeat(0, len(size)),
            s=size,
            c="gray",
            edgecolors=edge_color,
            linewidths=edge_lw,
            marker=self.dot_shape,
            zorder=100,
        )
        size_legend_ax.set_xticks(np.arange(len(size)) + 0.5)
        labels = [f"{np.round((x * 100), decimals=0).astype(int)}" for x in size_range]
        size_legend_ax.set_xticklabels(labels, fontsize="small")

        size_legend_ax.tick_params(
            axis="y", left=False, labelleft=False, labelright=False
        )

        size_legend_ax.spines["right"].set_visible(False)
        size_legend_ax.spines["top"].set_visible(False)
        size_legend_ax.spines["left"].set_visible(False)
        size_legend_ax.spines["bottom"].set_visible(False)
        size_legend_ax.grid(visible=False)

        ymax = size_legend_ax.get_ylim()[1]
        size_legend_ax.set_ylim(-1.05 - self.largest_dot * 0.003, 4)
        size_legend_ax.set_title(self.size_title, y=ymax + 0.45, size="small")

        xmin, xmax = size_legend_ax.get_xlim()
        size_legend_ax.set_xlim(xmin - 0.15, xmax + 0.5)

    def _plot_legend(self, legend_ax, return_ax_dict, normalize):
        cbar_legend_height = self.min_figure_height * 0.08
        size_legend_height = self.min_figure_height * 0.27
        spacer_height = self.min_figure_height * 0.3

        if self.group_cmaps is not None:
            per_cbar_height = self.min_figure_height * 0.12
            n_cbars = len(self.dot_color_df.index)
            cbar_legend_height = per_cbar_height * n_cbars

        if self.matrix_mode:
            top_spacer_height = (
                self.height - cbar_legend_height - spacer_height
            )
            top_spacer_height = max(top_spacer_height, 0)

            height_ratios = [
                top_spacer_height,
                spacer_height,
                cbar_legend_height,
            ]
            fig, legend_gs = make_grid_spec(
                legend_ax, nrows=3, ncols=1, height_ratios=height_ratios
            )
        else:
            top_spacer_height = (
                self.height - size_legend_height - cbar_legend_height - spacer_height
            )
            top_spacer_height = max(top_spacer_height, 0)

            height_ratios = [
                top_spacer_height,
                size_legend_height,
                spacer_height,
                cbar_legend_height,
            ]
            fig, legend_gs = make_grid_spec(
                legend_ax, nrows=4, ncols=1, height_ratios=height_ratios
            )
        legend_ax.set_axis_off()

        if not self.matrix_mode and self.show_size_legend:
            size_legend_ax = fig.add_subplot(legend_gs[1])
            self._plot_size_legend(size_legend_ax)
            return_ax_dict["size_legend_ax"] = size_legend_ax

        if self.show_colorbar:
            if self.group_cmaps is None:
                color_legend_ax = fig.add_subplot(legend_gs[-1])
                self._plot_colorbar(color_legend_ax, normalize)
                return_ax_dict["color_legend_ax"] = color_legend_ax
            else:
                self._plot_stacked_colorbars(fig, legend_gs[-1], normalize)
                return_ax_dict["color_legend_ax"] = legend_ax

    def _plot_stacked_colorbars(self, fig, colorbar_area_spec, normalize):
        """Plot the stacked colorbars legend when using group_colors."""
        plotted_groups = self.dot_color_df.index
        groups_to_plot = list(plotted_groups)
        n_cbars = len(groups_to_plot)

        colorbar_gs = colorbar_area_spec.subgridspec(
            n_cbars, 2, hspace=0.6, width_ratios=[3, 1]
        )

        # Reuse the normalization used for the dots (vmin/vmax, vcenter or norm)
        legend_norm = normalize

        for i, group_name in enumerate(groups_to_plot):
            ax = fig.add_subplot(
                colorbar_gs[i, 0]
            )

            cmap = self.group_cmaps[group_name] or self.cmap
            if isinstance(cmap, str):
                cmap = colormaps.get_cmap(cmap)

            mappable = ScalarMappable(norm=legend_norm, cmap=cmap)

            cb = matplotlib.colorbar.Colorbar(
                ax, mappable=mappable, orientation="horizontal"
            )
            cb.ax.xaxis.set_tick_params(labelsize="small")

            ax.text(
                1.1,
                0.5,
                group_name,
                ha="left",
                va="center",
                transform=ax.transAxes,
                fontsize="small",
            )

            if i == 0:
                cb.ax.set_title(self.color_legend_title, fontsize="small")

            if i < n_cbars - 1:
                cb.ax.xaxis.set_ticklabels([])
                cb.ax.xaxis.set_ticks([])

    def _mainplot(self, ax: Axes):
        _color_df = self.dot_color_df.copy()
        _size_df = self.dot_size_df.copy()
        if self.var_names_idx_order is not None:
            _color_df = _color_df.iloc[:, self.var_names_idx_order]
            _size_df = _size_df.iloc[:, self.var_names_idx_order]

        if self.categories_order is not None:
            _color_df = _color_df.loc[self.categories_order, :]
            _size_df = _size_df.loc[self.categories_order, :]

        if self.are_axes_swapped:
            _size_df = _size_df.T
            _color_df = _color_df.T
        self.cmap = self.kwds.pop("cmap", self.cmap)

        if self.matrix_mode:
            normalize = self._matrixplot(
                _color_df,
                ax,
                cmap=self.cmap,
                vmin=self.vboundnorm.vmin,
                vmax=self.vboundnorm.vmax,
                vcenter=self.vboundnorm.vcenter,
                norm=self.vboundnorm.norm,
                are_axes_swapped=self.are_axes_swapped,
                edge_color=self.dot_edge_color,
                edge_lw=self.dot_edge_lw,
                xlabels_rotation=self.xlabels_rotation,
                kwds=self.kwds,
            )
            return normalize
        else:
            normalize, dot_min, dot_max = self._dotplot(
                _size_df,
                _color_df,
                ax,
                cmap=self.cmap,
                group_cmaps=self.group_cmaps,
                color_on=self.color_on,
                dot_max=self.dot_max,
                dot_min=self.dot_min,
                standard_scale=self.standard_scale,
                show_dot_edge=self.show_dot_edge,
                edge_color=self.dot_edge_color,
                edge_lw=self.dot_edge_lw,
                smallest_dot=self.smallest_dot,
                largest_dot=self.largest_dot,
                size_exponent=self.size_exponent,
                grid=self.grid,
                x_padding=self.plot_x_padding,
                y_padding=self.plot_y_padding,
                vmin=self.vboundnorm.vmin,
                vmax=self.vboundnorm.vmax,
                vcenter=self.vboundnorm.vcenter,
                norm=self.vboundnorm.norm,
                are_axes_swapped=self.are_axes_swapped,
                dot_shape=self.dot_shape,
                xlabels_rotation=self.xlabels_rotation,
                **self.kwds,
            )

            self.dot_min, self.dot_max = dot_min, dot_max
            return normalize

    @staticmethod
    def _dotplot(
        dot_size: pd.DataFrame,
        dot_color: pd.DataFrame,
        dot_ax: Axes,
        *,
        cmap: Colormap | str | None,
        group_cmaps: Mapping[str, Colormap] | None,
        color_on: Literal["dot", "square"],
        dot_max: float | None,
        dot_min: float | None,
        standard_scale: Literal["var", "group"] | None,
        smallest_dot: float,
        largest_dot: float,
        size_exponent: float,
        show_dot_edge: bool = True,
        edge_color: ColorLike | None = "black",
        edge_lw: float | None = 0.5,
        grid: bool,
        x_padding: float,
        y_padding: float,
        vmin: float | None,
        vmax: float | None,
        vcenter: float | None,
        norm: Normalize | None,
        are_axes_swapped: bool | None,
        dot_shape: str = "o",
        xlabels_rotation: dict | None = None,
        **kwds,
    ):

        assert dot_size.shape == dot_color.shape, (
            "please check that dot_size and dot_color dataframes have the same shape"
        )

        assert list(dot_size.index) == list(dot_color.index), (
            "please check that dot_size and dot_color dataframes have the same index"
        )

        assert list(dot_size.columns) == list(dot_color.columns), (
            "please check that the dot_size "
            "and dot_color dataframes have the same columns"
        )
        match are_axes_swapped, standard_scale:
            case True, "group":
                group_axis = 1
            case True, "var":
                group_axis = 0
            case _, "group":
                group_axis = 0
            case _, "var":
                group_axis = 1
        if standard_scale is not None:
            dot_color = dot_color.sub(
                dot_color.min(axis=1 - group_axis), axis=group_axis
            )
            dot_color = dot_color.div(
                dot_color.max(axis=1 - group_axis), axis=group_axis
            ).fillna(0)

        y, x = np.indices(dot_color.shape)
        y = y.flatten() + 0.5
        x = x.flatten() + 0.5
        frac = dot_size.values.flatten()
        mean_flat = dot_color.values.flatten()
        cmap = colormaps.get_cmap(cmap)
        if dot_max is None:
            dot_max = np.ceil(max(frac) * 10) / 10
        elif dot_max < 0 or dot_max > 1:
            msg = "`dot_max` value has to be between 0 and 1"
            raise ValueError(msg)
        if dot_min is None:
            dot_min = 0
        elif dot_min < 0 or dot_min > 1:
            msg = "`dot_min` value has to be between 0 and 1"
            raise ValueError(msg)

        if dot_min != 0 or dot_max != 1:
            frac = np.clip(frac, dot_min, dot_max)
            old_range = dot_max - dot_min
            frac = (frac - dot_min) / old_range

        size = frac**size_exponent
        size = size * (largest_dot - smallest_dot) + smallest_dot
        normalize = check_colornorm(vmin, vmax, vcenter, norm)

        if group_cmaps is not None:
            groups_iter = dot_color.columns if are_axes_swapped else dot_color.index
            n_vars = dot_color.shape[0] if are_axes_swapped else dot_color.shape[1]
            n_groups = len(groups_iter)

            for group_idx, group_name in enumerate(groups_iter):
                group_cmap = group_cmaps[group_name] or cmap
                if isinstance(group_cmap, str):
                    group_cmap = colormaps.get_cmap(group_cmap)

                if not are_axes_swapped:
                    indices = slice(group_idx * n_vars, (group_idx + 1) * n_vars)
                else:
                    indices = slice(group_idx, None, n_groups)

                x_group = x[indices]
                y_group = y[indices]
                size_group = size[indices]
                mean_group = mean_flat[indices]

                color = group_cmap(normalize(mean_group))
                actual_edge_color = edge_color if show_dot_edge else "none"
                actual_edge_lw = edge_lw if show_dot_edge else 0.0
                kwds_scatter = fix_kwds(
                    kwds,
                    s=size_group,
                    color=color,
                    linewidth=actual_edge_lw,
                    edgecolor=actual_edge_color,
                    marker=dot_shape,
                )
                dot_ax.scatter(x_group, y_group, **kwds_scatter)
        elif color_on == "square":
            if show_dot_edge:
                if edge_color is None:
                    from seaborn.utils import relative_luminance

                    edge_color = []
                    for color_value in cmap(normalize(mean_flat)):
                        lum = relative_luminance(color_value)
                        edge_color.append(".15" if lum > 0.408 else "w")

                edge_lw = 1.5 if edge_lw is None else edge_lw
            else:
                edge_color = "none"
                edge_lw = 0.0

            dot_ax.pcolor(dot_color.values, cmap=cmap, norm=normalize)
            for axis in ["top", "bottom", "left", "right"]:
                dot_ax.spines[axis].set_linewidth(1.5)
            kwds_scatter = fix_kwds(
                kwds,
                s=size,
                linewidth=edge_lw,
                facecolor="none",
                edgecolor=edge_color,
                marker=dot_shape,
            )
            dot_ax.scatter(x, y, **kwds_scatter)
        else:
            if show_dot_edge:
                actual_edge_color = edge_color if edge_color is not None else "black"
                actual_edge_lw = edge_lw if edge_lw is not None else 0.5
            else:
                actual_edge_color = "none"
                actual_edge_lw = 0.0
            color = cmap(normalize(mean_flat))
            kwds_scatter = fix_kwds(
                kwds,
                s=size,
                color=color,
                linewidth=actual_edge_lw,
                edgecolor=actual_edge_color,
                marker=dot_shape,
            )
            dot_ax.scatter(x, y, **kwds_scatter)

        y_ticks = np.arange(dot_color.shape[0]) + 0.5
        dot_ax.set_yticks(y_ticks)
        dot_ax.set_yticklabels(
            [dot_color.index[idx] for idx, _ in enumerate(y_ticks)], minor=False
        )

        x_ticks = np.arange(dot_color.shape[1]) + 0.5
        dot_ax.set_xticks(x_ticks)
        dot_ax.set_xticklabels(
            [dot_color.columns[idx] for idx, _ in enumerate(x_ticks)],
            minor=False,
        )
        _set_xlabel_rotation(dot_ax, xlabels_rotation)
        dot_ax.tick_params(axis="both", labelsize="small")
        dot_ax.grid(visible=False)

        dot_ax.set_ylim(dot_color.shape[0], 0)
        dot_ax.set_xlim(0, dot_color.shape[1])

        if color_on == "dot":
            x_padding = x_padding - 0.5
            y_padding = y_padding - 0.5
            dot_ax.set_ylim(dot_color.shape[0] + y_padding, -y_padding)

            dot_ax.set_xlim(-x_padding, dot_color.shape[1] + x_padding)

        if grid:
            dot_ax.grid(visible=True, color="gray", linewidth=0.1)
            dot_ax.set_axisbelow(True)

        return normalize, dot_min, dot_max

    @staticmethod
    def _matrixplot(
        dot_color: pd.DataFrame,
        matrix_ax: Axes,
        *,
        cmap: Colormap | str | None,
        vmin: float | None,
        vmax: float | None,
        vcenter: float | None,
        norm: Normalize | None,
        are_axes_swapped: bool | None,
        edge_color: ColorLike | None = "gray",
        edge_lw: float | None = 0.1,
        xlabels_rotation: dict | None = None,
        kwds: dict | None = None,
    ):
        if kwds is None:
            kwds = {}
        
        normalize = check_colornorm(vmin, vmax, vcenter, norm)
        cmap = colormaps.get_cmap(cmap)

        for axis in ["top", "bottom", "left", "right"]:
            matrix_ax.spines[axis].set_linewidth(1.5)

        pcolor_kwds = fix_kwds(
            kwds,
            cmap=cmap,
            edgecolor=edge_color,
            linewidth=edge_lw,
            norm=normalize,
        )
        _ = matrix_ax.pcolor(dot_color, **pcolor_kwds)

        y_labels = dot_color.index
        x_labels = dot_color.columns

        y_ticks = np.arange(len(y_labels)) + 0.5
        matrix_ax.set_yticks(y_ticks)
        matrix_ax.set_yticklabels(y_labels)

        x_ticks = np.arange(len(x_labels)) + 0.5
        matrix_ax.set_xticks(x_ticks)
        matrix_ax.set_xticklabels(x_labels, minor=False)
        _set_xlabel_rotation(matrix_ax, xlabels_rotation)

        matrix_ax.tick_params(axis="both", labelsize="small")
        matrix_ax.grid(visible=False)

        matrix_ax.set_ylim(len(y_labels), 0)
        matrix_ax.set_xlim(0, len(x_labels))

        return normalize


@_doc_params(
    show_save_ax=doc_show_save_ax,
    common_plot_args=doc_common_plot_args,
    groupby_plots_args=doc_common_groupby_plot_args,
    vminmax=doc_vboundnorm,
)
def dotplot(
    adata: AnnData,
    var_names: _VarNames | Mapping[str, _VarNames],
    groupby: str | Sequence[str],
    *,
    use_raw: bool | None = None,
    log: bool = False,
    num_categories: int = 7,
    categories_order: Sequence[str] | None = None,
    expression_cutoff: float = 0.0,
    mean_only_expressed: bool = False,
    standard_scale: Literal["var", "group"] | None = None,
    title: str | None = None,
    colorbar_title: str | None = DotPlot.DEFAULT_COLOR_LEGEND_TITLE,
    size_title: str | None = DotPlot.DEFAULT_SIZE_LEGEND_TITLE,
    figsize: tuple[float, float] | None = None,
    dendrogram: bool | str = False,
    gene_symbols: str | None = None,
    var_group_positions: Sequence[tuple[int, int]] | None = None,
    var_group_labels: Sequence[str] | None = None,
    var_group_rotation: float | None = None,
    layer: str | None = None,
    swap_axes: bool | None = False,
    dot_color_df: pd.DataFrame | None = None,
    show: bool | None = None,
    save: str | bool | None = None,
    ax: _AxesSubplot | None = None,
    return_fig: bool | None = False,
    vmin: float | None = None,
    vmax: float | None = None,
    vcenter: float | None = None,
    norm: Normalize | None = None,
    cmap: Colormap | str | None = DotPlot.DEFAULT_COLORMAP,
    group_colors: Mapping[str, ColorLike] | None = None,
    dot_max: float | None = DotPlot.DEFAULT_DOT_MAX,
    dot_min: float | None = DotPlot.DEFAULT_DOT_MIN,
    smallest_dot: float = DotPlot.DEFAULT_SMALLEST_DOT,
    show_dot_edge: bool = DotPlot.DEFAULT_SHOW_DOT_EDGE,
    dot_edge_color: ColorLike | None = DotPlot.DEFAULT_DOT_EDGECOLOR,
    dot_edge_lw: float | None = DotPlot.DEFAULT_DOT_EDGELW,
    dot_shape: str = DotPlot.DEFAULT_DOT_SHAPE,
    matrix_mode: bool = DotPlot.DEFAULT_MATRIX_MODE,
    xlabels_rotation: dict = DotPlot.DEFAULT_XLABELS_ROTATION,
    **kwds,
) -> DotPlot | dict | None:
    cmap = kwds.pop("color_map", cmap)

    if group_colors is not None and cmap != DotPlot.DEFAULT_COLORMAP:
        warnings.warn(
            "Both `cmap` and `group_colors` are specified. "
            "`group_colors` takes precedence for the specified groups.",
            UserWarning,
        )

    dp = DotPlot(
        adata,
        var_names,
        groupby,
        use_raw=use_raw,
        log=log,
        num_categories=num_categories,
        categories_order=categories_order,
        expression_cutoff=expression_cutoff,
        mean_only_expressed=mean_only_expressed,
        standard_scale=standard_scale,
        title=title,
        figsize=figsize,
        gene_symbols=gene_symbols,
        var_group_positions=var_group_positions,
        var_group_labels=var_group_labels,
        var_group_rotation=var_group_rotation,
        layer=layer,
        dot_color_df=dot_color_df,
        group_colors=group_colors,
        ax=ax,
        vmin=vmin,
        vmax=vmax,
        vcenter=vcenter,
        norm=norm,
        **kwds,
    )

    if dendrogram:
        dp.add_dendrogram(dendrogram_key=_dk(dendrogram))
    if swap_axes:
        dp.swap_axes()

    dp = dp.style(
        cmap=cmap,
        dot_max=dot_max,
        dot_min=dot_min,
        smallest_dot=smallest_dot,
        show_dot_edge=show_dot_edge,
        dot_edge_color=dot_edge_color,
        dot_edge_lw=dot_edge_lw if dot_edge_lw is not None else kwds.pop("linewidth", _empty),
        dot_shape=dot_shape,
        matrix_mode=matrix_mode,
        xlabels_rotation=xlabels_rotation,
    ).legend(
        colorbar_title=colorbar_title, size_title=size_title, width=2.0
    )

    if return_fig:
        return dp
    else:
        dp.make_figure()
        savefig_or_show(DotPlot.DEFAULT_SAVE_PREFIX, show=show, save=save)
        show = settings.autoshow if show is None else show
        if not show:
            return dp.get_axes()

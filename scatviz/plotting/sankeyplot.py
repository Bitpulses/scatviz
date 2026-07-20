"""Sankey plot for visualizing cell transitions between categories."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.patches as patches

from scanpy import logging as logg
from scanpy._utils import _empty
from scanpy.plotting._utils import savefig_or_show

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Literal, Self

    from anndata import AnnData
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap

    from scanpy._utils import Empty
    from scanpy.plotting._utils import ColorLike


class SankeyPlot:
    """Sankey plot for visualizing cell transitions between two categorical variables.

    This plot shows the flow of cells between categories in two columns of
    `adata.obs`. The width of the flows is proportional to the number of cells
    transitioning between categories.

    Parameters
    ----------
    adata
        Annotated data matrix.
    left_col
        Column name in `adata.obs` for the left side of the Sankey plot.
    right_col
        Column name in `adata.obs` for the right side of the Sankey plot.
    title
        Title for the plot.
    figsize
        Figure size as (width, height). Default is (12, 8).
    ax
        Matplotlib axes object to plot on. If None, a new figure is created.
    left_colors
        Dictionary mapping left categories to colors. If None, colors are
        taken from `adata.uns[f"{left_col}_colors"]` or generated automatically.
    right_colors
        Dictionary mapping right categories to colors. If None, colors are
        taken from `adata.uns[f"{right_col}_colors"]` or generated automatically.
    cmap
        Colormap to use for generating colors if not provided.
    bar_width
        Width of the category bars. Default is 0.4.
    gap_ratio
        Ratio of gap between bars relative to total cells. Default is 0.02.
    flow_alpha
        Transparency of the flow lines. Default is 0.3.
    bar_alpha
        Transparency of the category bars. Default is 0.9.
    show_flow_edge
        Whether to draw edges around flow lines. Default is False.
    flow_edge_color
        Color of flow line edges. Default is "black".
    flow_edge_lw
        Line width of flow edges. Default is 0.5.
    bar_edge_color
        Color of bar edges. Default is "black".
    bar_edge_lw
        Line width of bar edges. Default is 1.0.
    label_fontsize
        Font size for category labels. Default is 10.
    label_offset
        Offset of labels from bars. Default is 0.1.
    show_counts
        Whether to show cell counts on bars. Default is False.
    count_fontsize
        Font size for count labels. Default is 8.
    sort_left
        How to sort left categories: "size" (by count), "name" (alphabetically),
        or None (original order). Default is None.
    sort_right
        How to sort right categories: "size" (by count), "name" (alphabetically),
        or None (original order). Default is None.
    left_order
        Explicit order for left categories. Overrides sort_left.
    right_order
        Explicit order for right categories. Overrides sort_right.
    min_flow_size
        Minimum number of cells to draw a flow. Default is 0.

    Examples
    --------
    >>> import scanpy as sc
    >>> adata = sc.datasets.pbmc68k_reduced()
    >>> sc.pl.SankeyPlot(adata, 'bulk_labels', 'phase').show()

    Customize colors and style

    >>> sc.pl.SankeyPlot(adata, 'bulk_labels', 'phase',
    ...     flow_alpha=0.5, bar_width=0.5).show()

    """

    DEFAULT_FIGSIZE = (12, 8)
    DEFAULT_BAR_WIDTH = 0.4
    DEFAULT_GAP_RATIO = 0.02
    DEFAULT_FLOW_ALPHA = 0.3
    DEFAULT_BAR_ALPHA = 0.9
    DEFAULT_SHOW_FLOW_EDGE = False
    DEFAULT_FLOW_EDGE_COLOR = "black"
    DEFAULT_FLOW_EDGE_LW = 0.5
    DEFAULT_BAR_EDGE_COLOR = "black"
    DEFAULT_BAR_EDGE_LW = 1.0
    DEFAULT_LABEL_FONTSIZE = 10
    DEFAULT_LABEL_OFFSET = 0.1
    DEFAULT_SHOW_COUNTS = False
    DEFAULT_COUNT_FONTSIZE = 8
    DEFAULT_COLORMAP = "tab20"
    DEFAULT_MIN_FLOW_SIZE = 0
    DEFAULT_SAVE_PREFIX = "sankeyplot_"

    def __init__(
        self,
        adata: AnnData,
        left_col: str,
        right_col: str,
        *,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        ax: Axes | None = None,
        left_colors: Mapping[str, ColorLike] | None = None,
        right_colors: Mapping[str, ColorLike] | None = None,
        cmap: str | Colormap | None = None,
        bar_width: float = DEFAULT_BAR_WIDTH,
        gap_ratio: float = DEFAULT_GAP_RATIO,
        flow_alpha: float = DEFAULT_FLOW_ALPHA,
        bar_alpha: float = DEFAULT_BAR_ALPHA,
        show_flow_edge: bool = DEFAULT_SHOW_FLOW_EDGE,
        flow_edge_color: ColorLike = DEFAULT_FLOW_EDGE_COLOR,
        flow_edge_lw: float = DEFAULT_FLOW_EDGE_LW,
        bar_edge_color: ColorLike = DEFAULT_BAR_EDGE_COLOR,
        bar_edge_lw: float = DEFAULT_BAR_EDGE_LW,
        label_fontsize: int = DEFAULT_LABEL_FONTSIZE,
        label_offset: float = DEFAULT_LABEL_OFFSET,
        show_counts: bool = DEFAULT_SHOW_COUNTS,
        count_fontsize: int = DEFAULT_COUNT_FONTSIZE,
        sort_left: Literal["size", "name"] | None = None,
        sort_right: Literal["size", "name"] | None = None,
        left_order: Sequence[str] | None = None,
        right_order: Sequence[str] | None = None,
        min_flow_size: int = DEFAULT_MIN_FLOW_SIZE,
        **kwds,
    ):
        self.adata = adata
        self.left_col = left_col
        self.right_col = right_col
        self.title = title
        self.figsize = figsize if figsize is not None else self.DEFAULT_FIGSIZE
        self.ax = ax
        self.bar_width = bar_width
        self.gap_ratio = gap_ratio
        self.flow_alpha = flow_alpha
        self.bar_alpha = bar_alpha
        self.show_flow_edge = show_flow_edge
        self.flow_edge_color = flow_edge_color
        self.flow_edge_lw = flow_edge_lw
        self.bar_edge_color = bar_edge_color
        self.bar_edge_lw = bar_edge_lw
        self.label_fontsize = label_fontsize
        self.label_offset = label_offset
        self.show_counts = show_counts
        self.count_fontsize = count_fontsize
        self.sort_left = sort_left
        self.sort_right = sort_right
        self.left_order = left_order
        self.right_order = right_order
        self.min_flow_size = min_flow_size
        self.cmap = cmap if cmap is not None else self.DEFAULT_COLORMAP

        self._left_colors_input = left_colors
        self._right_colors_input = right_colors

        self.fig = None

        self._prepare_data()

    def _prepare_data(self):
        df = self.adata.obs[[self.left_col, self.right_col]].copy()

        for col in [self.left_col, self.right_col]:
            if not pd.api.types.is_categorical_dtype(df[col]):
                df[col] = df[col].astype("category")

        self._counts = df.groupby([self.left_col, self.right_col], observed=True).size().reset_index(name="count")
        self._total_cells = self._counts["count"].sum()

        left_labels = list(df[self.left_col].cat.categories)
        right_labels = list(df[self.right_col].cat.categories)

        if self.left_order is not None:
            left_labels = list(self.left_order)
        elif self.sort_left == "size":
            left_sizes = self._counts.groupby(self.left_col)["count"].sum()
            left_labels = left_sizes.sort_values(ascending=False).index.tolist()
        elif self.sort_left == "name":
            left_labels = sorted(left_labels)

        if self.right_order is not None:
            right_labels = list(self.right_order)
        elif self.sort_right == "size":
            right_sizes = self._counts.groupby(self.right_col)["count"].sum()
            right_labels = right_sizes.sort_values(ascending=False).index.tolist()
        elif self.sort_right == "name":
            right_labels = sorted(right_labels)

        self.left_labels = left_labels
        self.right_labels = right_labels

        self.left_colors = self._get_colors(self.left_col, left_labels, self._left_colors_input)
        self.right_colors = self._get_colors(self.right_col, right_labels, self._right_colors_input)

    def _get_colors(self, col_name: str, labels: list, colors_input: Mapping[str, ColorLike] | None):
        if colors_input is not None:
            return {label: colors_input.get(label, plt.cm.get_cmap(self.cmap)(i)) for i, label in enumerate(labels)}

        uns_key = f"{col_name}_colors"
        if uns_key in self.adata.uns:
            stored_colors = self.adata.uns[uns_key]
            return {label: stored_colors[i] if i < len(stored_colors) else plt.cm.get_cmap(self.cmap)(i)
                    for i, label in enumerate(labels)}

        cmap = plt.cm.get_cmap(self.cmap, len(labels))
        return {label: cmap(i) for i, label in enumerate(labels)}

    def style(
        self,
        *,
        bar_width: float | Empty = _empty,
        gap_ratio: float | Empty = _empty,
        flow_alpha: float | Empty = _empty,
        bar_alpha: float | Empty = _empty,
        show_flow_edge: bool | Empty = _empty,
        flow_edge_color: ColorLike | Empty = _empty,
        flow_edge_lw: float | Empty = _empty,
        bar_edge_color: ColorLike | Empty = _empty,
        bar_edge_lw: float | Empty = _empty,
        label_fontsize: int | Empty = _empty,
        label_offset: float | Empty = _empty,
        show_counts: bool | Empty = _empty,
        count_fontsize: int | Empty = _empty,
    ) -> Self:
        """Modify plot visual parameters.

        Parameters
        ----------
        bar_width
            Width of the category bars.
        gap_ratio
            Ratio of gap between bars relative to total cells.
        flow_alpha
            Transparency of the flow lines.
        bar_alpha
            Transparency of the category bars.
        show_flow_edge
            Whether to draw edges around flow lines.
        flow_edge_color
            Color of flow line edges.
        flow_edge_lw
            Line width of flow edges.
        bar_edge_color
            Color of bar edges.
        bar_edge_lw
            Line width of bar edges.
        label_fontsize
            Font size for category labels.
        label_offset
            Offset of labels from bars.
        show_counts
            Whether to show cell counts on bars.
        count_fontsize
            Font size for count labels.

        Returns
        -------
        :class:`~scanpy.pl.SankeyPlot`

        """
        if bar_width is not _empty:
            self.bar_width = bar_width
        if gap_ratio is not _empty:
            self.gap_ratio = gap_ratio
        if flow_alpha is not _empty:
            self.flow_alpha = flow_alpha
        if bar_alpha is not _empty:
            self.bar_alpha = bar_alpha
        if show_flow_edge is not _empty:
            self.show_flow_edge = show_flow_edge
        if flow_edge_color is not _empty:
            self.flow_edge_color = flow_edge_color
        if flow_edge_lw is not _empty:
            self.flow_edge_lw = flow_edge_lw
        if bar_edge_color is not _empty:
            self.bar_edge_color = bar_edge_color
        if bar_edge_lw is not _empty:
            self.bar_edge_lw = bar_edge_lw
        if label_fontsize is not _empty:
            self.label_fontsize = label_fontsize
        if label_offset is not _empty:
            self.label_offset = label_offset
        if show_counts is not _empty:
            self.show_counts = show_counts
        if count_fontsize is not _empty:
            self.count_fontsize = count_fontsize

        return self

    def colors(
        self,
        *,
        left_colors: Mapping[str, ColorLike] | None = None,
        right_colors: Mapping[str, ColorLike] | None = None,
        cmap: str | Colormap | None = None,
    ) -> Self:
        """Set colors for categories.

        Parameters
        ----------
        left_colors
            Dictionary mapping left categories to colors.
        right_colors
            Dictionary mapping right categories to colors.
        cmap
            Colormap to use for generating colors.

        Returns
        -------
        :class:`~scanpy.pl.SankeyPlot`

        """
        if cmap is not None:
            self.cmap = cmap

        if left_colors is not None:
            self.left_colors = {label: left_colors.get(label, self.left_colors.get(label))
                               for label in self.left_labels}

        if right_colors is not None:
            self.right_colors = {label: right_colors.get(label, self.right_colors.get(label))
                                for label in self.right_labels}

        return self

    def _make_figure(self):
        import matplotlib.pyplot as plt

        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=self.figsize)

        gap = self.gap_ratio * self._total_cells
        width = self.bar_width

        left_pos = {}
        curr_y = 0
        for label in self.left_labels:
            sub_total = self._counts[self._counts[self.left_col] == label]["count"].sum()
            if sub_total == 0:
                continue
            left_pos[label] = (curr_y, curr_y + sub_total)
            self.ax.add_patch(
                plt.Rectangle(
                    (0, curr_y), width, sub_total,
                    facecolor=self.left_colors[label],
                    edgecolor=self.bar_edge_color,
                    linewidth=self.bar_edge_lw,
                    alpha=self.bar_alpha,
                    zorder=3
                )
            )
            self.ax.text(
                -self.label_offset, curr_y + sub_total / 2, label,
                ha="right", va="center", fontsize=self.label_fontsize
            )
            if self.show_counts:
                self.ax.text(
                    width / 2, curr_y + sub_total / 2, f"n={sub_total}",
                    ha="center", va="center", fontsize=self.count_fontsize, color="white"
                )
            curr_y += sub_total + gap
        max_y_left = curr_y - gap

        right_pos = {}
        curr_y = 0
        for label in self.right_labels:
            sub_total = self._counts[self._counts[self.right_col] == label]["count"].sum()
            if sub_total == 0:
                continue
            right_pos[label] = (curr_y, curr_y + sub_total)
            self.ax.add_patch(
                plt.Rectangle(
                    (2, curr_y), width, sub_total,
                    facecolor=self.right_colors[label],
                    edgecolor=self.bar_edge_color,
                    linewidth=self.bar_edge_lw,
                    alpha=self.bar_alpha,
                    zorder=3
                )
            )
            self.ax.text(
                2 + width + self.label_offset, curr_y + sub_total / 2, label,
                ha="left", va="center", fontsize=self.label_fontsize
            )
            if self.show_counts:
                self.ax.text(
                    2 + width / 2, curr_y + sub_total / 2, f"n={sub_total}",
                    ha="center", va="center", fontsize=self.count_fontsize, color="white"
                )
            curr_y += sub_total + gap
        max_y_right = curr_y - gap

        left_used = {l: 0 for l in self.left_labels}
        right_used = {r: 0 for r in self.right_labels}

        flow_edge_color = self.flow_edge_color if self.show_flow_edge else "none"
        flow_line_width = self.flow_edge_lw if self.show_flow_edge else 0

        for _, row in self._counts.iterrows():
            l, r, c = row[self.left_col], row[self.right_col], row["count"]
            if c <= self.min_flow_size:
                continue

            if l not in left_pos or r not in right_pos:
                continue

            y_l_start = left_pos[l][0] + left_used[l]
            y_l_end = y_l_start + c
            y_r_start = right_pos[r][0] + right_used[r]
            y_r_end = y_r_start + c

            verts = [
                (width, y_l_start), (1.0, y_l_start), (1.0, y_r_start), (2, y_r_start),
                (2, y_r_end), (1.0, y_r_end), (1.0, y_l_end), (width, y_l_end),
                (width, y_l_start)
            ]
            codes = [
                Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY
            ]

            path = Path(verts, codes)
            self.ax.add_patch(
                patches.PathPatch(
                    path,
                    facecolor=self.left_colors[l],
                    alpha=self.flow_alpha,
                    edgecolor=flow_edge_color,
                    linewidth=flow_line_width,
                    zorder=2
                )
            )

            left_used[l] += c
            right_used[r] += c

        self.ax.set_xlim(-1, 3 + width)
        self.ax.set_ylim(-gap, max(max_y_left, max_y_right) + gap)
        self.ax.axis("off")

        if self.title is not None:
            self.ax.set_title(self.title, fontsize=14)

    def make_figure(self):
        """Make the Sankey plot figure."""
        self._make_figure()
        return self.ax


def sankeyplot(
    adata: AnnData,
    left_col: str,
    right_col: str,
    *,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    left_colors: Mapping[str, ColorLike] | None = None,
    right_colors: Mapping[str, ColorLike] | None = None,
    cmap: str | Colormap | None = None,
    bar_width: float = SankeyPlot.DEFAULT_BAR_WIDTH,
    gap_ratio: float = SankeyPlot.DEFAULT_GAP_RATIO,
    flow_alpha: float = SankeyPlot.DEFAULT_FLOW_ALPHA,
    bar_alpha: float = SankeyPlot.DEFAULT_BAR_ALPHA,
    show_flow_edge: bool = SankeyPlot.DEFAULT_SHOW_FLOW_EDGE,
    flow_edge_color: ColorLike = SankeyPlot.DEFAULT_FLOW_EDGE_COLOR,
    flow_edge_lw: float = SankeyPlot.DEFAULT_FLOW_EDGE_LW,
    bar_edge_color: ColorLike = SankeyPlot.DEFAULT_BAR_EDGE_COLOR,
    bar_edge_lw: float = SankeyPlot.DEFAULT_BAR_EDGE_LW,
    label_fontsize: int = SankeyPlot.DEFAULT_LABEL_FONTSIZE,
    label_offset: float = SankeyPlot.DEFAULT_LABEL_OFFSET,
    show_counts: bool = SankeyPlot.DEFAULT_SHOW_COUNTS,
    count_fontsize: int = SankeyPlot.DEFAULT_COUNT_FONTSIZE,
    sort_left: Literal["size", "name"] | None = None,
    sort_right: Literal["size", "name"] | None = None,
    left_order: Sequence[str] | None = None,
    right_order: Sequence[str] | None = None,
    min_flow_size: int = SankeyPlot.DEFAULT_MIN_FLOW_SIZE,
    show: bool | None = None,
    save: str | bool | None = None,
    return_fig: bool = False,
    **kwds,
) -> SankeyPlot | dict | None:
    """Make a Sankey plot showing cell transitions between two categorical variables.

    The Sankey plot visualizes the flow of cells between categories in two columns
    of `adata.obs`. The width of the flows is proportional to the number of cells
    transitioning between categories.

    Parameters
    ----------
    adata
        Annotated data matrix.
    left_col
        Column name in `adata.obs` for the left side of the Sankey plot.
    right_col
        Column name in `adata.obs` for the right side of the Sankey plot.
    title
        Title for the plot.
    figsize
        Figure size as (width, height). Default is (12, 8).
    ax
        Matplotlib axes object to plot on.
    left_colors
        Dictionary mapping left categories to colors.
    right_colors
        Dictionary mapping right categories to colors.
    cmap
        Colormap to use for generating colors if not provided.
    bar_width
        Width of the category bars. Default is 0.4.
    gap_ratio
        Ratio of gap between bars relative to total cells. Default is 0.02.
    flow_alpha
        Transparency of the flow lines. Default is 0.3.
    bar_alpha
        Transparency of the category bars. Default is 0.9.
    show_flow_edge
        Whether to draw edges around flow lines. Default is False.
    flow_edge_color
        Color of flow line edges. Default is "black".
    flow_edge_lw
        Line width of flow edges. Default is 0.5.
    bar_edge_color
        Color of bar edges. Default is "black".
    bar_edge_lw
        Line width of bar edges. Default is 1.0.
    label_fontsize
        Font size for category labels. Default is 10.
    label_offset
        Offset of labels from bars. Default is 0.1.
    show_counts
        Whether to show cell counts on bars. Default is False.
    count_fontsize
        Font size for count labels. Default is 8.
    sort_left
        How to sort left categories: "size" (by count), "name" (alphabetically),
        or None (original order). Default is None.
    sort_right
        How to sort right categories: "size" (by count), "name" (alphabetically),
        or None (original order). Default is None.
    left_order
        Explicit order for left categories. Overrides sort_left.
    right_order
        Explicit order for right categories. Overrides sort_right.
    min_flow_size
        Minimum number of cells to draw a flow. Default is 0.
    show
        Whether to show the plot.
    save
        If True or a string, save the figure.
    return_fig
        If True, returns the SankeyPlot object.

    Returns
    -------
    If `return_fig` is True, returns a :class:`~scanpy.pl.SankeyPlot` object,
    else if `show` is False, return axes dict.

    Examples
    --------
    >>> import scanpy as sc
    >>> adata = sc.datasets.pbmc68k_reduced()
    >>> sc.pl.sankeyplot(adata, 'bulk_labels', 'phase')

    With custom styling

    >>> sc.pl.sankeyplot(adata, 'bulk_labels', 'phase',
    ...     flow_alpha=0.5, show_flow_edge=True, show_counts=True)

    Sort categories by size

    >>> sc.pl.sankeyplot(adata, 'bulk_labels', 'phase',
    ...     sort_left='size', sort_right='size')

    """
    sp = SankeyPlot(
        adata,
        left_col,
        right_col,
        title=title,
        figsize=figsize,
        ax=ax,
        left_colors=left_colors,
        right_colors=right_colors,
        cmap=cmap,
        bar_width=bar_width,
        gap_ratio=gap_ratio,
        flow_alpha=flow_alpha,
        bar_alpha=bar_alpha,
        show_flow_edge=show_flow_edge,
        flow_edge_color=flow_edge_color,
        flow_edge_lw=flow_edge_lw,
        bar_edge_color=bar_edge_color,
        bar_edge_lw=bar_edge_lw,
        label_fontsize=label_fontsize,
        label_offset=label_offset,
        show_counts=show_counts,
        count_fontsize=count_fontsize,
        sort_left=sort_left,
        sort_right=sort_right,
        left_order=left_order,
        right_order=right_order,
        min_flow_size=min_flow_size,
        **kwds,
    )

    if return_fig:
        return sp
    else:
        sp.make_figure()
        savefig_or_show(SankeyPlot.DEFAULT_SAVE_PREFIX, show=show, save=save)
        if not show:
            return {"ax": sp.ax}

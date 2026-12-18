"""DEG differential percentage plot for visualizing marker genes."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import FixedLocator

if TYPE_CHECKING:
    from typing import Self

    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap, Normalize


def _check_colornorm(
    vmin: float | None = None,
    vmax: float | None = None,
    vcenter: float | None = None,
    norm: Normalize | None = None,
    *,
    default_vmin: float | None = -3,
    default_vmax: float | None = 3,
) -> Normalize:
    """Create a Normalize object from vmin/vmax/vcenter/norm, following scanpy pattern."""
    if norm is not None:
        if vmin is not None or vmax is not None or vcenter is not None:
            msg = "Passing both norm and vmin/vmax/vcenter is not allowed."
            raise ValueError(msg)
        return norm
    if vmin is None:
        vmin = default_vmin
    if vmax is None:
        vmax = default_vmax
    if vcenter is not None:
        return mcolors.TwoSlopeNorm(vmin=vmin, vmax=vmax, vcenter=vcenter)
    return mcolors.Normalize(vmin=vmin, vmax=vmax)


def _plot_single_panel(
    ax: Axes,
    df_sub: pd.DataFrame,
    *,
    colornorm: Normalize,
    cmap: str | Colormap,
    dot_size: float,
    dot_lw: float,
    dot_edgecolor: str,
    n_top: int,
    min_diff_pct: float,
    label_fontsize: int,
    title_fontsize: int,
    annotate_fontsize: int,
    title: str | None = None,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    add_colorbar: bool = False,
    colorbar_shrink: float = 0.4,
    colorbar_aspect: int = 10,
) -> Axes:
    """Plot a single diff_pct panel on the given axes."""
    scatter = ax.scatter(
        df_sub["diff_pct"],
        df_sub["log10_padj"],
        s=dot_size,
        c=df_sub["logfoldchanges"],
        cmap=cmap,
        norm=colornorm,
        edgecolors=dot_edgecolor,
        linewidths=dot_lw,
        zorder=3,
    )

    if add_colorbar:
        cbar = ax.get_figure().colorbar(
            scatter, ax=ax, shrink=colorbar_shrink, aspect=colorbar_aspect,
        )
        cbar.set_label("log2FoldChange", fontsize=label_fontsize)
        cbar.ax.tick_params(labelsize=label_fontsize - 1)

    # Annotation
    mask_up = (df_sub["logfoldchanges"] > 0) & (df_sub["diff_pct"] > min_diff_pct)
    mask_dn = (df_sub["logfoldchanges"] < 0) & (df_sub["diff_pct"] < -min_diff_pct)

    up_anno = df_sub[mask_up].nlargest(n_top, "rank_score")
    dn_anno = df_sub[mask_dn].nlargest(n_top, "rank_score")
    anno_df = pd.concat([up_anno, dn_anno])

    texts = []
    for _, row in anno_df.iterrows():
        texts.append(
            ax.text(
                row["diff_pct"], row["log10_padj"], row["names"],
                fontsize=annotate_fontsize, color="black",
                ha="center", va="bottom",
            )
        )

    if len(texts) > 0:
        try:
            from adjustText import adjust_text
            adjust_text(
                texts, ax=ax,
                arrowprops=dict(arrowstyle="-", color="grey", lw=0.5),
                expand_points=(1.5, 1.5), force_text=(0.8, 0.8),
            )
        except ImportError:
            pass

    # Reference lines
    ax.axhline(0, color="black", lw=1, linestyle="--", alpha=0.7, zorder=2)
    ax.axvline(0, color="black", lw=1, linestyle="--", alpha=0.7, zorder=2)

    # Labels
    if show_xlabel:
        ax.set_xlabel("diff_pct", fontsize=label_fontsize)
    if show_ylabel:
        ax.set_ylabel("-log10(padj)", fontsize=label_fontsize)

    # Title
    if title is not None:
        ax.set_title(title, fontsize=title_fontsize)

    # Format Y-axis ticks: show absolute values
    ticks = ax.get_yticks()
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.set_yticklabels([f"{abs(tick):g}" for tick in ticks])

    # Quadrant labels
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.text(
        xlim[1] * 0.85, ylim[1] * 0.85, "UP",
        fontsize=label_fontsize, color="grey",
        ha="center", va="center", alpha=0.5,
    )
    ax.text(
        xlim[0] * 0.85, ylim[0] * 0.85, "DOWN",
        fontsize=label_fontsize, color="grey",
        ha="center", va="center", alpha=0.5,
    )

    return ax


class DegDiffPctPlot:
    """DEG differential percentage plot for visualizing marker genes.

    This plot shows the relationship between differential percentage (diff_pct)
    and adjusted p-value for marker genes, with color representing log fold change.
    The diff_pct is calculated as pct_nz_group - pct_nz_reference.

    When ``group_col`` exists in the DataFrame, the plot automatically creates
    subplots for each category, with titles derived from the group names.

    Parameters
    ----------
    df
        DataFrame from sc.get.rank_genes_groups_df(adata, None).
        Must contain columns: names, pvals_adj, logfoldchanges, pct_nz_group, pct_nz_reference.
        If a ``group_col`` column exists (default 'group'), subplots are created per category.
    group_col
        Column name for grouping/comparison. Default is 'group'.
        Titles are automatically set to each category value.
        If the column does not exist in df, a single plot is created.
    title
        Title for the plot. If None, auto-generated from group_col categories.
        For multi-panel plots, this sets a global suptitle.
    figsize
        Figure size as (width, height). Default is (6, 5) for single panel,
        auto-calculated for multi-panel.
    ncols
        Number of columns for multi-panel layout. Default is None (auto-calculated).
    cmap
        Colormap for log fold change. Default is 'RdBu_r'.
    vmin
        Minimum value for color mapping. Default is -3.
    vmax
        Maximum value for color mapping. Default is 3.
    vcenter
        Center value for diverging color normalization. Default is None (linear scale).
    norm
        Matplotlib Normalize object. Mutually exclusive with vmin/vmax/vcenter.
    dot_size
        Size of scatter dots. Default is 25.
    dot_lw
        Line width of dot edges. Default is 0.3.
    dot_edgecolor
        Edge color of scatter dots. Default is 'black'.
    n_top
        Number of top genes to annotate per direction. Default is 15.
    min_diff_pct
        Minimum absolute diff_pct for annotation. Default is 0.4.
    colorbar_shrink
        Shrink factor for colorbar. Default is 0.4.
    colorbar_aspect
        Aspect ratio for colorbar. Default is 10.
    label_fontsize
        Font size for axis labels. Default is 10.
    title_fontsize
        Font size for title. Default is 12.
    annotate_fontsize
        Font size for gene annotations. Default is 8.
    ax
        Matplotlib axes object. Only works for single-panel plots.

    Examples
    --------
    >>> import scanpy as sc
    >>> adata = sc.read("data.h5ad")
    >>> sc.pp.normalize_total(adata, target_sum=1e4)
    >>> sc.pp.log1p(adata)
    >>> sc.tl.rank_genes_groups(adata, "clusters", method="wilcoxon", pts=True)
    >>> df_raw = sc.get.rank_genes_groups_df(adata, None)
    >>> # Auto multi-panel from 'group' column
    >>> DegDiffPctPlot(df_raw).make_figure()
    >>> plt.show()

    """

    DEFAULT_FIGSIZE = (6, 5)
    DEFAULT_CMAP = "RdBu_r"
    DEFAULT_VMIN = -3
    DEFAULT_VMAX = 3
    DEFAULT_VCENTER = 0
    DEFAULT_DOT_SIZE = 25
    DEFAULT_DOT_LW = 0.3
    DEFAULT_DOT_EDGECOLOR = "black"
    DEFAULT_N_TOP = 15
    DEFAULT_MIN_DIFF_PCT = 0.4
    DEFAULT_COLORBAR_SHRINK = 0.4
    DEFAULT_COLORBAR_ASPECT = 10
    DEFAULT_LABEL_FONTSIZE = 10
    DEFAULT_TITLE_FONTSIZE = 12
    DEFAULT_ANNOTATE_FONTSIZE = 8
    DEFAULT_GROUP_COL = "group"

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        group_col: str = DEFAULT_GROUP_COL,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        ncols: int | None = None,
        cmap: str | Colormap = DEFAULT_CMAP,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Normalize | None = None,
        dot_size: float = DEFAULT_DOT_SIZE,
        dot_lw: float = DEFAULT_DOT_LW,
        dot_edgecolor: str = DEFAULT_DOT_EDGECOLOR,
        n_top: int = DEFAULT_N_TOP,
        min_diff_pct: float = DEFAULT_MIN_DIFF_PCT,
        colorbar_shrink: float = DEFAULT_COLORBAR_SHRINK,
        colorbar_aspect: int = DEFAULT_COLORBAR_ASPECT,
        label_fontsize: int = DEFAULT_LABEL_FONTSIZE,
        title_fontsize: int = DEFAULT_TITLE_FONTSIZE,
        annotate_fontsize: int = DEFAULT_ANNOTATE_FONTSIZE,
        ax: Axes | None = None,
    ):
        self.df = df.copy()
        self.group_col = group_col
        self.title = title
        self.figsize = figsize
        self.ncols = ncols
        self.cmap = cmap
        self.vmin = vmin
        self.vmax = vmax
        self.vcenter = vcenter
        self.norm = norm
        self.dot_size = dot_size
        self.dot_lw = dot_lw
        self.dot_edgecolor = dot_edgecolor
        self.n_top = n_top
        self.min_diff_pct = min_diff_pct
        self.colorbar_shrink = colorbar_shrink
        self.colorbar_aspect = colorbar_aspect
        self.label_fontsize = label_fontsize
        self.title_fontsize = title_fontsize
        self.annotate_fontsize = annotate_fontsize
        self._ax_input = ax

        self.fig = None
        self.ax = None  # Axes or array of Axes

        self._validate_columns()
        self._detect_groups()
        self._prepare_data()

    def _validate_columns(self):
        required_cols = [
            "names", "pvals_adj", "logfoldchanges",
            "pct_nz_group", "pct_nz_reference",
        ]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required columns: {missing_cols}. "
                f"Available columns: {self.df.columns.tolist()}"
            )

    def _detect_groups(self):
        if self.group_col in self.df.columns:
            if isinstance(self.df[self.group_col].dtype, pd.CategoricalDtype):
                self._groups = list(self.df[self.group_col].cat.categories)
            else:
                self._groups = list(self.df[self.group_col].unique())
            self._n_groups = len(self._groups)
        else:
            self._groups = None
            self._n_groups = 1

    def _prepare_data(self):
        self._df_raw = self.df.copy()

        self._df_raw["diff_pct"] = (
            self._df_raw["pct_nz_group"] - self._df_raw["pct_nz_reference"]
        )

        min_pos_pval = self._df_raw.loc[
            self._df_raw["pvals_adj"] > 0, "pvals_adj"
        ].min() * 1e-2
        neg_log10_padj = -np.log10(
            np.maximum(self._df_raw["pvals_adj"], min_pos_pval)
        )
        self._df_raw["log10_padj"] = np.where(
            self._df_raw["logfoldchanges"] >= 0,
            neg_log10_padj,
            -neg_log10_padj,
        )

        self._df_raw["rank_score"] = neg_log10_padj * np.abs(self._df_raw["diff_pct"])

    def style(
        self,
        *,
        cmap: str | Colormap | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Normalize | None = None,
        dot_size: float | None = None,
        dot_lw: float | None = None,
        dot_edgecolor: str | None = None,
    ) -> Self:
        """Modify plot visual parameters."""
        if cmap is not None:
            self.cmap = cmap
        if vmin is not None:
            self.vmin = vmin
        if vmax is not None:
            self.vmax = vmax
        if vcenter is not None:
            self.vcenter = vcenter
        if norm is not None:
            self.norm = norm
        if dot_size is not None:
            self.dot_size = dot_size
        if dot_lw is not None:
            self.dot_lw = dot_lw
        if dot_edgecolor is not None:
            self.dot_edgecolor = dot_edgecolor
        return self

    def annotate(
        self,
        *,
        n_top: int | None = None,
        min_diff_pct: float | None = None,
        fontsize: int | None = None,
    ) -> Self:
        """Configure gene annotation parameters."""
        if n_top is not None:
            self.n_top = n_top
        if min_diff_pct is not None:
            self.min_diff_pct = min_diff_pct
        if fontsize is not None:
            self.annotate_fontsize = fontsize
        return self

    def cutoffs(
        self,
        *,
        min_diff_pct: float | None = None,
        n_top: int | None = None,
    ) -> Self:
        """Configure significance cutoffs for annotation."""
        if min_diff_pct is not None:
            self.min_diff_pct = min_diff_pct
        if n_top is not None:
            self.n_top = n_top
        return self

    def make_figure(self) -> Axes | np.ndarray:
        """Make the DEG diff_pct plot figure.

        Returns
        -------
        Axes or ndarray of Axes
            Single Axes for one group, or array of Axes for multiple groups.

        """
        colornorm = _check_colornorm(
            vmin=self.vmin, vmax=self.vmax,
            vcenter=self.vcenter, norm=self.norm,
        )

        plot_kw = dict(
            colornorm=colornorm,
            cmap=self.cmap,
            dot_size=self.dot_size,
            dot_lw=self.dot_lw,
            dot_edgecolor=self.dot_edgecolor,
            n_top=self.n_top,
            min_diff_pct=self.min_diff_pct,
            label_fontsize=self.label_fontsize,
            title_fontsize=self.title_fontsize,
            annotate_fontsize=self.annotate_fontsize,
            colorbar_shrink=self.colorbar_shrink,
            colorbar_aspect=self.colorbar_aspect,
        )

        if self._n_groups <= 1:
            return self._make_single(plot_kw)
        else:
            return self._make_multi(plot_kw)

    def _make_single(self, plot_kw: dict) -> Axes:
        """Single panel plot."""
        if self._ax_input is not None:
            self.ax = self._ax_input
            self.fig = self.ax.get_figure()
        else:
            figsize = self.figsize if self.figsize is not None else self.DEFAULT_FIGSIZE
            self.fig, self.ax = plt.subplots(figsize=figsize)

        # Determine title
        if self.title is not None:
            panel_title = self.title
        elif self._groups is not None and len(self._groups) == 1:
            panel_title = f"{self._groups[0]} vs rest"
        else:
            panel_title = "Differential Percentage Marker Plot"

        _plot_single_panel(
            self.ax, self._df_raw,
            title=panel_title,
            add_colorbar=True,
            **plot_kw,
        )

        if self._ax_input is None:
            self.fig.tight_layout()

        return self.ax

    def _make_multi(self, plot_kw: dict) -> np.ndarray:
        """Multi-panel plot with one subplot per group."""
        ncols = self.ncols if self.ncols is not None else min(self._n_groups, 4)
        nrows = math.ceil(self._n_groups / ncols)

        # Auto figure size
        if self.figsize is not None:
            figsize = self.figsize
        else:
            panel_w, panel_h = 5, 4.5
            figsize = (ncols * panel_w, nrows * panel_h)

        self.fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        self.ax = axes

        for i, group in enumerate(self._groups):
            row, col = divmod(i, ncols)
            ax = axes[row, col]
            df_sub = self._df_raw[self._df_raw[self.group_col] == group]

            is_last_row = (row == nrows - 1) or (i + ncols >= self._n_groups)
            is_first_col = (col == 0)

            _plot_single_panel(
                ax, df_sub,
                title=f"{group} vs rest",
                show_xlabel=is_last_row,
                show_ylabel=is_first_col,
                add_colorbar=True,
                **plot_kw,
            )

        # Hide unused axes
        for idx in range(self._n_groups, nrows * ncols):
            row, col = divmod(idx, ncols)
            axes[row, col].set_visible(False)

        # Global title (suptitle)
        if self.title is not None:
            self.fig.suptitle(self.title, fontsize=self.title_fontsize + 2, y=1.02)

        self.fig.tight_layout()
        return self.ax

    def get_data(self) -> pd.DataFrame:
        """Get the processed data frame."""
        return self._df_raw.copy()


def deg_diffpct_plot(
    df: pd.DataFrame,
    *,
    group_col: str = DegDiffPctPlot.DEFAULT_GROUP_COL,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    ncols: int | None = None,
    cmap: str | Colormap = DegDiffPctPlot.DEFAULT_CMAP,
    vmin: float | None = None,
    vmax: float | None = None,
    vcenter: float | None = None,
    norm: Normalize | None = None,
    dot_size: float = DegDiffPctPlot.DEFAULT_DOT_SIZE,
    dot_lw: float = DegDiffPctPlot.DEFAULT_DOT_LW,
    dot_edgecolor: str = DegDiffPctPlot.DEFAULT_DOT_EDGECOLOR,
    n_top: int = DegDiffPctPlot.DEFAULT_N_TOP,
    min_diff_pct: float = DegDiffPctPlot.DEFAULT_MIN_DIFF_PCT,
    colorbar_shrink: float = DegDiffPctPlot.DEFAULT_COLORBAR_SHRINK,
    colorbar_aspect: int = DegDiffPctPlot.DEFAULT_COLORBAR_ASPECT,
    label_fontsize: int = DegDiffPctPlot.DEFAULT_LABEL_FONTSIZE,
    title_fontsize: int = DegDiffPctPlot.DEFAULT_TITLE_FONTSIZE,
    annotate_fontsize: int = DegDiffPctPlot.DEFAULT_ANNOTATE_FONTSIZE,
    ax: Axes | None = None,
    show: bool = True,
    save: str | bool | None = None,
    return_fig: bool = False,
    **kwds,
) -> DegDiffPctPlot | None:
    """Make a DEG differential percentage plot for marker genes.

    This plot shows the relationship between differential percentage (diff_pct)
    and adjusted p-value for marker genes, with color representing log fold change.
    The diff_pct is calculated as pct_nz_group - pct_nz_reference.

    When ``group_col`` exists in df, subplots are automatically created for each
    category with titles derived from the group names.

    Parameters
    ----------
    df
        DataFrame from sc.get.rank_genes_groups_df(adata, None).
        Must contain columns: names, pvals_adj, logfoldchanges, pct_nz_group, pct_nz_reference.
    group_col
        Column name for grouping/comparison. Default is 'group'.
        Titles are automatically set to each category value.
        If the column does not exist in df, a single plot is created.
    title
        Title for the plot. If None, auto-generated from group_col categories.
        For multi-panel plots, this sets a global suptitle.
    figsize
        Figure size as (width, height). Default is (6, 5) for single panel,
        auto-calculated for multi-panel.
    ncols
        Number of columns for multi-panel layout. Default is None (auto-calculated, max 4).
    cmap
        Colormap for log fold change. Default is 'RdBu_r'.
    vmin
        Minimum value for color mapping. Default is -3.
    vmax
        Maximum value for color mapping. Default is 3.
    vcenter
        Center value for diverging color normalization. Default is None (linear scale).
    norm
        Matplotlib Normalize object. Mutually exclusive with vmin/vmax/vcenter.
    dot_size
        Size of scatter dots. Default is 25.
    dot_lw
        Line width of dot edges. Default is 0.3.
    dot_edgecolor
        Edge color of scatter dots. Default is 'black'.
    n_top
        Number of top genes to annotate per direction. Default is 15.
    min_diff_pct
        Minimum absolute diff_pct for annotation. Default is 0.4.
    colorbar_shrink
        Shrink factor for colorbar. Default is 0.4.
    colorbar_aspect
        Aspect ratio for colorbar. Default is 10.
    label_fontsize
        Font size for axis labels. Default is 10.
    title_fontsize
        Font size for title. Default is 12.
    annotate_fontsize
        Font size for gene annotations. Default is 8.
    ax
        Matplotlib axes object. Only works for single-panel plots.
    show
        Whether to show the plot. Default is True.
    save
        If True or a string, save the figure.
    return_fig
        If True, returns the DegDiffPctPlot object.

    Returns
    -------
    If `return_fig` is True, returns a :class:`~scatviz.plotting.DegDiffPctPlot` object.

    Examples
    --------
    >>> import scanpy as sc
    >>> adata = sc.read("data.h5ad")
    >>> sc.pp.normalize_total(adata, target_sum=1e4)
    >>> sc.pp.log1p(adata)
    >>> sc.tl.rank_genes_groups(adata, "clusters", method="wilcoxon", pts=True)
    >>> df_raw = sc.get.rank_genes_groups_df(adata, None)
    >>> # Auto multi-panel from 'group' column
    >>> deg_diffpct_plot(df_raw)
    >>> # Single group
    >>> df = df_raw[df_raw['group'] == 'Ductal'].copy()
    >>> deg_diffpct_plot(df)

    """
    dp = DegDiffPctPlot(
        df,
        group_col=group_col,
        title=title,
        figsize=figsize,
        ncols=ncols,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        vcenter=vcenter,
        norm=norm,
        dot_size=dot_size,
        dot_lw=dot_lw,
        dot_edgecolor=dot_edgecolor,
        n_top=n_top,
        min_diff_pct=min_diff_pct,
        colorbar_shrink=colorbar_shrink,
        colorbar_aspect=colorbar_aspect,
        label_fontsize=label_fontsize,
        title_fontsize=title_fontsize,
        annotate_fontsize=annotate_fontsize,
        ax=ax,
        **kwds,
    )

    if return_fig:
        return dp

    dp.make_figure()

    if save is not None:
        if isinstance(save, str):
            dp.fig.savefig(save, dpi=150, bbox_inches="tight")
        else:
            dp.fig.savefig("deg_diffpct_plot.png", dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    elif ax is None:
        # only close a figure this function created itself
        plt.close(dp.fig)

    return None

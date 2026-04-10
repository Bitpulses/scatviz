"""DEG differential percentage plot for visualizing marker genes."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

if TYPE_CHECKING:
    from typing import Self

    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap


class DegDiffPctPlot:
    """DEG differential percentage plot for visualizing marker genes.

    This plot shows the relationship between differential percentage (diff_pct)
    and adjusted p-value for marker genes, with color representing log fold change.
    The diff_pct is calculated as pct_nz_group - pct_nz_reference.

    Parameters
    ----------
    df
        DataFrame from sc.get.rank_genes_groups_df(adata, None).
        Must contain columns: names, pvals_adj, logfoldchanges, pct_nz_group, pct_nz_reference.
    group_name
        Name of the group being analyzed (for title). Default is None.
    title
        Title for the plot. If None, auto-generated from group_name.
    figsize
        Figure size as (width, height). Default is (6, 5).
    cmap
        Colormap for log fold change. Default is 'RdBu_r'.
    vmin
        Minimum value for color mapping. Default is -3.
    vmax
        Maximum value for color mapping. Default is 3.
    dot_size
        Size of scatter dots. Default is 25.
    dot_lw
        Line width of dot edges. Default is 0.3.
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

    Examples
    --------
    >>> import scanpy as sc
    >>> adata = sc.read("data.h5ad")
    >>> sc.pp.normalize_total(adata, target_sum=1e4)
    >>> sc.pp.log1p(adata)
    >>> sc.tl.rank_genes_groups(adata, "clusters", method="wilcoxon", pts=True)
    >>> df_raw = sc.get.rank_genes_groups_df(adata, None)
    >>> df = df_raw[df_raw['group'] == 'Ductal'].copy()
    >>> DegDiffPctPlot(df, group_name='Ductal').make_figure()
    >>> plt.show()

    """

    DEFAULT_FIGSIZE = (6, 5)
    DEFAULT_CMAP = "RdBu_r"
    DEFAULT_VMIN = -3
    DEFAULT_VMAX = 3
    DEFAULT_DOT_SIZE = 25
    DEFAULT_DOT_LW = 0.3
    DEFAULT_N_TOP = 15
    DEFAULT_MIN_DIFF_PCT = 0.4
    DEFAULT_COLORBAR_SHRINK = 0.4
    DEFAULT_COLORBAR_ASPECT = 10
    DEFAULT_LABEL_FONTSIZE = 10
    DEFAULT_TITLE_FONTSIZE = 12
    DEFAULT_ANNOTATE_FONTSIZE = 8

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        group_name: str | None = None,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        cmap: str | Colormap = DEFAULT_CMAP,
        vmin: float = DEFAULT_VMIN,
        vmax: float = DEFAULT_VMAX,
        dot_size: float = DEFAULT_DOT_SIZE,
        dot_lw: float = DEFAULT_DOT_LW,
        n_top: int = DEFAULT_N_TOP,
        min_diff_pct: float = DEFAULT_MIN_DIFF_PCT,
        colorbar_shrink: float = DEFAULT_COLORBAR_SHRINK,
        colorbar_aspect: int = DEFAULT_COLORBAR_ASPECT,
        label_fontsize: int = DEFAULT_LABEL_FONTSIZE,
        title_fontsize: int = DEFAULT_TITLE_FONTSIZE,
        annotate_fontsize: int = DEFAULT_ANNOTATE_FONTSIZE,
        **kwds,
    ):
        self.df = df.copy()
        self.group_name = group_name
        self.title = title
        self.figsize = figsize if figsize is not None else self.DEFAULT_FIGSIZE
        self.cmap = cmap
        self.vmin = vmin
        self.vmax = vmax
        self.dot_size = dot_size
        self.dot_lw = dot_lw
        self.n_top = n_top
        self.min_diff_pct = min_diff_pct
        self.colorbar_shrink = colorbar_shrink
        self.colorbar_aspect = colorbar_aspect
        self.label_fontsize = label_fontsize
        self.title_fontsize = title_fontsize
        self.annotate_fontsize = annotate_fontsize

        self.fig = None
        self.ax = None

        self._prepare_data()

    def _prepare_data(self):
        required_cols = ["names", "pvals_adj", "logfoldchanges", "pct_nz_group", "pct_nz_reference"]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}. Available columns: {self.df.columns.tolist()}")

        self._df_raw = self.df.copy()

        self._df_raw["diff_pct"] = self._df_raw["pct_nz_group"] - self._df_raw["pct_nz_reference"]

        min_pos_pval = self._df_raw.loc[self._df_raw["pvals_adj"] > 0, "pvals_adj"].min() * 1e-2
        self._df_raw["log10_padj"] = np.where(
            self._df_raw["logfoldchanges"] >= 0,
            -np.log10(np.maximum(self._df_raw["pvals_adj"], min_pos_pval)),
            np.log10(np.maximum(self._df_raw["pvals_adj"], min_pos_pval))
        )

        self._df_raw["rank_score"] = -np.log10(self._df_raw["pvals_adj"]) * np.abs(self._df_raw["diff_pct"])

    def style(
        self,
        *,
        cmap: str | Colormap | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        dot_size: float | None = None,
        dot_lw: float | None = None,
    ) -> Self:
        """Modify plot visual parameters.

        Parameters
        ----------
        cmap
            Colormap for log fold change.
        vmin
            Minimum value for color mapping.
        vmax
            Maximum value for color mapping.
        dot_size
            Size of scatter dots.
        dot_lw
            Line width of dot edges.

        Returns
        -------
        :class:`~pysckit.plotting.DegDiffPctPlot`

        """
        if cmap is not None:
            self.cmap = cmap
        if vmin is not None:
            self.vmin = vmin
        if vmax is not None:
            self.vmax = vmax
        if dot_size is not None:
            self.dot_size = dot_size
        if dot_lw is not None:
            self.dot_lw = dot_lw

        return self

    def annotate(
        self,
        *,
        n_top: int | None = None,
        min_diff_pct: float | None = None,
        fontsize: int | None = None,
    ) -> Self:
        """Configure gene annotation parameters.

        Parameters
        ----------
        n_top
            Number of top genes to annotate per direction.
        min_diff_pct
            Minimum absolute diff_pct for annotation.
        fontsize
            Font size for gene annotations.

        Returns
        -------
        :class:`~pysckit.plotting.DegDiffPctPlot`

        """
        if n_top is not None:
            self.n_top = n_top
        if min_diff_pct is not None:
            self.min_diff_pct = min_diff_pct
        if fontsize is not None:
            self.annotate_fontsize = fontsize

        return self

    def make_figure(self):
        """Make the DEG diff_pct plot figure."""
        self.fig, self.ax = plt.subplots(figsize=self.figsize)

        scatter = self.ax.scatter(
            self._df_raw["diff_pct"],
            self._df_raw["log10_padj"],
            s=self.dot_size,
            c=self._df_raw["logfoldchanges"],
            cmap=self.cmap,
            vmin=self.vmin,
            vmax=self.vmax,
            lw=self.dot_lw,
            zorder=3
        )

        cbar = self.fig.colorbar(scatter, ax=self.ax, shrink=self.colorbar_shrink, aspect=self.colorbar_aspect)
        cbar.set_label("log2FoldChange", fontsize=self.label_fontsize)
        cbar.ax.tick_params(labelsize=self.label_fontsize - 1)

        mask_up = (self._df_raw["logfoldchanges"] > 0) & (self._df_raw["diff_pct"] > self.min_diff_pct)
        mask_dn = (self._df_raw["logfoldchanges"] < 0) & (self._df_raw["diff_pct"] < -self.min_diff_pct)

        up_anno = self._df_raw[mask_up].nlargest(self.n_top, "rank_score")
        dn_anno = self._df_raw[mask_dn].nlargest(self.n_top, "rank_score")

        anno_df = pd.concat([up_anno, dn_anno])

        texts = []
        for _, row in anno_df.iterrows():
            texts.append(
                self.ax.text(
                    row["diff_pct"],
                    row["log10_padj"],
                    row["names"],
                    fontsize=self.annotate_fontsize,
                    color="black",
                    ha="center",
                    va="bottom"
                )
            )

        if len(texts) > 0:
            try:
                from adjustText import adjust_text
                adjust_text(
                    texts,
                    ax=self.ax,
                    arrowprops=dict(arrowstyle="-", color="grey", lw=0.5),
                    expand_points=(1.5, 1.5),
                    force_text=(0.8, 0.8)
                )
            except ImportError:
                pass

        self.ax.axhline(0, color="black", lw=1, linestyle="--", alpha=0.7)
        self.ax.axvline(0, color="black", lw=1, linestyle="--", alpha=0.7)

        self.ax.set_xlabel("diff_pct", fontsize=self.label_fontsize)
        self.ax.set_ylabel("-log10(padj)", fontsize=self.label_fontsize)

        if self.title is not None:
            title = self.title
        elif self.group_name is not None:
            title = f"{self.group_name} vs Reference: {self.group_name} Markers"
        else:
            title = "Differential Percentage Marker Plot"
        self.ax.set_title(title, fontsize=self.title_fontsize)

        ticks = self.ax.get_yticks()
        self.ax.yaxis.set_major_locator(FixedLocator(ticks))
        self.ax.set_yticklabels([str(int(abs(tick))) for tick in ticks])

        plt.tight_layout()

        return self.ax

    def get_data(self) -> pd.DataFrame:
        """Get the processed data frame.

        Returns
        -------
        DataFrame with columns: names, diff_pct, log10_padj, logfoldchanges, pvals_adj, rank_score

        """
        return self._df_raw.copy()


def deg_diffpct_plot(
    df: pd.DataFrame,
    *,
    group_name: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    cmap: str | Colormap = DegDiffPctPlot.DEFAULT_CMAP,
    vmin: float = DegDiffPctPlot.DEFAULT_VMIN,
    vmax: float = DegDiffPctPlot.DEFAULT_VMAX,
    dot_size: float = DegDiffPctPlot.DEFAULT_DOT_SIZE,
    dot_lw: float = DegDiffPctPlot.DEFAULT_DOT_LW,
    n_top: int = DegDiffPctPlot.DEFAULT_N_TOP,
    min_diff_pct: float = DegDiffPctPlot.DEFAULT_MIN_DIFF_PCT,
    colorbar_shrink: float = DegDiffPctPlot.DEFAULT_COLORBAR_SHRINK,
    colorbar_aspect: int = DegDiffPctPlot.DEFAULT_COLORBAR_ASPECT,
    label_fontsize: int = DegDiffPctPlot.DEFAULT_LABEL_FONTSIZE,
    title_fontsize: int = DegDiffPctPlot.DEFAULT_TITLE_FONTSIZE,
    annotate_fontsize: int = DegDiffPctPlot.DEFAULT_ANNOTATE_FONTSIZE,
    show: bool = True,
    save: str | bool | None = None,
    return_fig: bool = False,
    **kwds,
) -> DegDiffPctPlot | None:
    """Make a DEG differential percentage plot for marker genes.

    This plot shows the relationship between differential percentage (diff_pct)
    and adjusted p-value for marker genes, with color representing log fold change.
    The diff_pct is calculated as pct_nz_group - pct_nz_reference.

    Parameters
    ----------
    df
        DataFrame from sc.get.rank_genes_groups_df(adata, None).
        Must contain columns: names, pvals_adj, logfoldchanges, pct_nz_group, pct_nz_reference.
    group_name
        Name of the group being analyzed (for title).
    title
        Title for the plot. If None, auto-generated from group_name.
    figsize
        Figure size as (width, height). Default is (6, 5).
    cmap
        Colormap for log fold change. Default is 'RdBu_r'.
    vmin
        Minimum value for color mapping. Default is -3.
    vmax
        Maximum value for color mapping. Default is 3.
    dot_size
        Size of scatter dots. Default is 25.
    dot_lw
        Line width of dot edges. Default is 0.3.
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
    show
        Whether to show the plot. Default is True.
    save
        If True or a string, save the figure.
    return_fig
        If True, returns the DegDiffPctPlot object.

    Returns
    -------
    If `return_fig` is True, returns a :class:`~pysckit.plotting.DegDiffPctPlot` object.

    Examples
    --------
    >>> import scanpy as sc
    >>> adata = sc.read("data.h5ad")
    >>> sc.pp.normalize_total(adata, target_sum=1e4)
    >>> sc.pp.log1p(adata)
    >>> sc.tl.rank_genes_groups(adata, "clusters", method="wilcoxon", pts=True)
    >>> df_raw = sc.get.rank_genes_groups_df(adata, None)
    >>> df = df_raw[df_raw['group'] == 'Ductal'].copy()
    >>> deg_diffpct_plot(df, group_name='Ductal')

    """
    dp = DegDiffPctPlot(
        df,
        group_name=group_name,
        title=title,
        figsize=figsize,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        dot_size=dot_size,
        dot_lw=dot_lw,
        n_top=n_top,
        min_diff_pct=min_diff_pct,
        colorbar_shrink=colorbar_shrink,
        colorbar_aspect=colorbar_aspect,
        label_fontsize=label_fontsize,
        title_fontsize=title_fontsize,
        annotate_fontsize=annotate_fontsize,
        **kwds,
    )

    if return_fig:
        return dp

    dp.make_figure()

    if save is not None:
        if isinstance(save, str):
            plt.savefig(save, dpi=100, bbox_inches="tight")
        else:
            plt.savefig("deg_diffpct_plot.png", dpi=100, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()

    return None

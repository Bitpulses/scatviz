"""Volcano plot for visualizing differential expression results."""
from __future__ import annotations

from typing import TYPE_CHECKING
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from typing import Self

    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap


class BaseVolcanoPlot(ABC):
    """Base class for volcano plot visualizations.

    This abstract base class provides common functionality for volcano plot variants,
    including data validation, styling, and annotation configuration.

    Parameters
    ----------
    df
        DataFrame containing DEG results.
    gene_col
        Column name for gene names. Default is 'names'.
    lfc_col
        Column name for log2 fold change. Default is 'logfoldchanges'.
    figsize
        Figure size as (width, height). Default is (6, 5).
    dot_size
        Size of scatter dots. Default is 25.
    dot_edgecolor
        Edge color of dots. Default is 'black'.
    dot_alpha
        Alpha transparency of dots. Default is 0.8.
    n_top
        Number of top genes to annotate. Default is 20.
    annotate_fontsize
        Font size for gene annotations. Default is 8.
    label_fontsize
        Font size for axis labels. Default is 10.

    """

    DEFAULT_GENE_COL = "names"
    DEFAULT_LFC_COL = "logfoldchanges"
    DEFAULT_FIGSIZE = (6, 5)
    DEFAULT_DOT_SIZE = 25
    DEFAULT_DOT_EDGECOLOR = "black"
    DEFAULT_DOT_ALPHA = 0.8
    DEFAULT_N_TOP = 20
    DEFAULT_ANNOTATE_FONTSIZE = 8
    DEFAULT_LABEL_FONTSIZE = 10

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        gene_col: str = DEFAULT_GENE_COL,
        lfc_col: str = DEFAULT_LFC_COL,
        figsize: tuple[float, float] | None = None,
        dot_size: float = DEFAULT_DOT_SIZE,
        dot_edgecolor: str = DEFAULT_DOT_EDGECOLOR,
        dot_alpha: float = DEFAULT_DOT_ALPHA,
        n_top: int = DEFAULT_N_TOP,
        annotate_fontsize: int = DEFAULT_ANNOTATE_FONTSIZE,
        label_fontsize: int = DEFAULT_LABEL_FONTSIZE,
        **kwds,
    ):
        self.df = df.copy()
        self.gene_col = gene_col
        self.lfc_col = lfc_col
        self.figsize = figsize if figsize is not None else self.DEFAULT_FIGSIZE
        self.dot_size = dot_size
        self.dot_edgecolor = dot_edgecolor
        self.dot_alpha = dot_alpha
        self.n_top = n_top
        self.annotate_fontsize = annotate_fontsize
        self.label_fontsize = label_fontsize

        self.fig = None
        self.ax = None
        self._df_raw = None

        self._validate_columns()
        self._prepare_data()

    @abstractmethod
    def _validate_columns(self):
        """Validate required columns in the DataFrame."""
        pass

    @abstractmethod
    def _prepare_data(self):
        """Prepare data for plotting."""
        pass

    @abstractmethod
    def make_figure(self):
        """Make the volcano plot figure."""
        pass

    def style(
        self,
        *,
        dot_size: float | None = None,
        dot_edgecolor: str | None = None,
        dot_alpha: float | None = None,
    ) -> Self:
        """Modify plot visual parameters.

        Parameters
        ----------
        dot_size
            Size of scatter dots.
        dot_edgecolor
            Edge color of dots.
        dot_alpha
            Alpha transparency of dots.

        Returns
        -------
        :class:`~pysckit.plotting.BaseVolcanoPlot`

        """
        if dot_size is not None:
            self.dot_size = dot_size
        if dot_edgecolor is not None:
            self.dot_edgecolor = dot_edgecolor
        if dot_alpha is not None:
            self.dot_alpha = dot_alpha

        return self

    def annotate(
        self,
        *,
        n_top: int | None = None,
        fontsize: int | None = None,
    ) -> Self:
        """Configure gene annotation parameters.

        Parameters
        ----------
        n_top
            Number of top genes to annotate.
        fontsize
            Font size for gene annotations.

        Returns
        -------
        :class:`~pysckit.plotting.BaseVolcanoPlot`

        """
        if n_top is not None:
            self.n_top = n_top
        if fontsize is not None:
            self.annotate_fontsize = fontsize

        return self

    def get_data(self) -> pd.DataFrame:
        """Get the processed data frame.

        Returns
        -------
        DataFrame with processed columns.

        """
        return self._df_raw.copy() if self._df_raw is not None else self.df.copy()

    def _adjust_texts(self, texts: list):
        """Adjust text positions to avoid overlap.

        Parameters
        ----------
        texts
            List of text objects to adjust.

        """
        if len(texts) > 0:
            try:
                from adjustText import adjust_text
                adjust_text(
                    texts,
                    ax=self.ax,
                    arrowprops=dict(arrowstyle="-", color="grey", lw=0.5),
                    expand_points=(1.5, 1.5),
                    force_text=(0.8, 0.8),
                )
            except ImportError:
                pass


class VolcanoPlot(BaseVolcanoPlot):
    """Volcano plot for visualizing differential expression results.

    This plot shows the relationship between log2 fold change and adjusted p-value,
    highlighting significantly up-regulated and down-regulated genes.

    Parameters
    ----------
    df
        DataFrame containing DEG results. Must have columns for gene names,
        log2 fold change, and adjusted p-values.
    gene_col
        Column name for gene names. Default is 'names'.
    lfc_col
        Column name for log2 fold change. Default is 'logfoldchanges'.
    padj_col
        Column name for adjusted p-values. Default is 'pvals_adj'.
    comparison_pair
        Comparison pair name for title. Default is 'Group vs Reference'.
    padj_cutoff
        Adjusted p-value cutoff for significance. Default is 0.05.
    lfc_cutoff
        Log2 fold change cutoff for significance. Default is 1.
    figsize
        Figure size as (width, height). Default is (6, 5).
    up_color
        Color for up-regulated genes. Default is 'firebrick'.
    dn_color
        Color for down-regulated genes. Default is 'steelblue'.
    ns_color
        Color for non-significant genes. Default is 'grey'.
    dot_size
        Size of scatter dots. Default is 25.
    dot_edgecolor
        Edge color of dots. Default is 'black'.
    dot_alpha
        Alpha transparency of dots. Default is 0.8.
    n_top
        Number of top genes to annotate per direction. Default is 20.
    min_y
        Minimum -log10(padj) for annotation. Default is 2.
    label_fontsize
        Font size for axis labels. Default is 10.
    title_fontsize
        Font size for title. Default is 12.
    annotate_fontsize
        Font size for gene annotations. Default is 8.
    show_legend
        Whether to show legend. Default is True.
    show_cutoff_lines
        Whether to show cutoff lines. Default is True.

    Examples
    --------
    >>> import scanpy as sc
    >>> adata = sc.read("data.h5ad")
    >>> sc.tl.rank_genes_groups(adata, "clusters", method="wilcoxon")
    >>> df = sc.get.rank_genes_groups_df(adata, group='CD14+ Monocyte')
    >>> VolcanoPlot(df, lfc_col='logfoldchanges', padj_col='pvals_adj').make_figure()
    >>> plt.show()

    """

    DEFAULT_PADJ_COL = "pvals_adj"
    DEFAULT_COMPARISON_PAIR = "Group vs Reference"
    DEFAULT_PADJ_CUTOFF = 0.05
    DEFAULT_LFC_CUTOFF = 1
    DEFAULT_UP_COLOR = "firebrick"
    DEFAULT_DN_COLOR = "steelblue"
    DEFAULT_NS_COLOR = "grey"
    DEFAULT_MIN_Y = 2
    DEFAULT_TITLE_FONTSIZE = 12
    DEFAULT_SHOW_LEGEND = True
    DEFAULT_SHOW_CUTOFF_LINES = True

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        gene_col: str = BaseVolcanoPlot.DEFAULT_GENE_COL,
        lfc_col: str = BaseVolcanoPlot.DEFAULT_LFC_COL,
        padj_col: str = DEFAULT_PADJ_COL,
        comparison_pair: str = DEFAULT_COMPARISON_PAIR,
        padj_cutoff: float = DEFAULT_PADJ_CUTOFF,
        lfc_cutoff: float = DEFAULT_LFC_CUTOFF,
        figsize: tuple[float, float] | None = None,
        up_color: str = DEFAULT_UP_COLOR,
        dn_color: str = DEFAULT_DN_COLOR,
        ns_color: str = DEFAULT_NS_COLOR,
        dot_size: float = BaseVolcanoPlot.DEFAULT_DOT_SIZE,
        dot_edgecolor: str = BaseVolcanoPlot.DEFAULT_DOT_EDGECOLOR,
        dot_alpha: float = BaseVolcanoPlot.DEFAULT_DOT_ALPHA,
        n_top: int = BaseVolcanoPlot.DEFAULT_N_TOP,
        min_y: float = DEFAULT_MIN_Y,
        label_fontsize: int = BaseVolcanoPlot.DEFAULT_LABEL_FONTSIZE,
        title_fontsize: int = DEFAULT_TITLE_FONTSIZE,
        annotate_fontsize: int = BaseVolcanoPlot.DEFAULT_ANNOTATE_FONTSIZE,
        show_legend: bool = DEFAULT_SHOW_LEGEND,
        show_cutoff_lines: bool = DEFAULT_SHOW_CUTOFF_LINES,
        **kwds,
    ):
        self.padj_col = padj_col
        self.comparison_pair = comparison_pair
        self.padj_cutoff = padj_cutoff
        self.lfc_cutoff = lfc_cutoff
        self.up_color = up_color
        self.dn_color = dn_color
        self.ns_color = ns_color
        self.min_y = min_y
        self.title_fontsize = title_fontsize
        self.show_legend = show_legend
        self.show_cutoff_lines = show_cutoff_lines

        super().__init__(
            df,
            gene_col=gene_col,
            lfc_col=lfc_col,
            figsize=figsize,
            dot_size=dot_size,
            dot_edgecolor=dot_edgecolor,
            dot_alpha=dot_alpha,
            n_top=n_top,
            annotate_fontsize=annotate_fontsize,
            label_fontsize=label_fontsize,
            **kwds,
        )

    def _validate_columns(self):
        missing_cols = []
        for col, default_name in [
            (self.gene_col, "gene names"),
            (self.lfc_col, "log fold change"),
            (self.padj_col, "adjusted p-value"),
        ]:
            if col not in self.df.columns:
                missing_cols.append(f"'{col}' ({default_name})")

        if missing_cols:
            raise ValueError(
                f"Missing required columns: {missing_cols}.\n"
                f"Available columns: {self.df.columns.tolist()}\n"
                f"Please specify the correct column names using gene_col, lfc_col, padj_col parameters."
            )

    def _prepare_data(self):
        self._df_raw = self.df.copy()

        self._df_raw["neg_log10_padj"] = -np.log10(self._df_raw[self.padj_col])

        sig = self._df_raw[self.padj_col] <= self.padj_cutoff
        up = sig & (self._df_raw[self.lfc_col] >= self.lfc_cutoff)
        dn = sig & (self._df_raw[self.lfc_col] <= -self.lfc_cutoff)

        self._df_raw["_sig"] = sig
        self._df_raw["_up"] = up
        self._df_raw["_dn"] = dn

        self._df_raw["rank_score"] = self._df_raw["neg_log10_padj"] * np.abs(self._df_raw[self.lfc_col])

    def style(
        self,
        *,
        up_color: str | None = None,
        dn_color: str | None = None,
        ns_color: str | None = None,
        dot_size: float | None = None,
        dot_edgecolor: str | None = None,
        dot_alpha: float | None = None,
        show_cutoff_lines: bool | None = None,
    ) -> Self:
        """Modify plot visual parameters.

        Parameters
        ----------
        up_color
            Color for up-regulated genes.
        dn_color
            Color for down-regulated genes.
        ns_color
            Color for non-significant genes.
        dot_size
            Size of scatter dots.
        dot_edgecolor
            Edge color of dots.
        dot_alpha
            Alpha transparency of dots.
        show_cutoff_lines
            Whether to show cutoff lines.

        Returns
        -------
        :class:`~pysckit.plotting.VolcanoPlot`

        """
        super().style(
            dot_size=dot_size,
            dot_edgecolor=dot_edgecolor,
            dot_alpha=dot_alpha,
        )
        if up_color is not None:
            self.up_color = up_color
        if dn_color is not None:
            self.dn_color = dn_color
        if ns_color is not None:
            self.ns_color = ns_color
        if show_cutoff_lines is not None:
            self.show_cutoff_lines = show_cutoff_lines

        return self

    def annotate(
        self,
        *,
        n_top: int | None = None,
        min_y: float | None = None,
        fontsize: int | None = None,
    ) -> Self:
        """Configure gene annotation parameters.

        Parameters
        ----------
        n_top
            Number of top genes to annotate per direction.
        min_y
            Minimum -log10(padj) for annotation.
        fontsize
            Font size for gene annotations.

        Returns
        -------
        :class:`~pysckit.plotting.VolcanoPlot`

        """
        super().annotate(n_top=n_top, fontsize=fontsize)
        if min_y is not None:
            self.min_y = min_y

        return self

    def cutoffs(
        self,
        *,
        padj_cutoff: float | None = None,
        lfc_cutoff: float | None = None,
    ) -> Self:
        """Configure significance cutoffs.

        Parameters
        ----------
        padj_cutoff
            Adjusted p-value cutoff for significance.
        lfc_cutoff
            Log2 fold change cutoff for significance.

        Returns
        -------
        :class:`~pysckit.plotting.VolcanoPlot`

        """
        if padj_cutoff is not None:
            self.padj_cutoff = padj_cutoff
        if lfc_cutoff is not None:
            self.lfc_cutoff = lfc_cutoff

        self._prepare_data()
        return self

    def make_figure(self):
        """Make the volcano plot figure."""
        self.fig, self.ax = plt.subplots(figsize=self.figsize)

        df = self._df_raw
        up = df["_up"]
        dn = df["_dn"]
        sig = df["_sig"]

        self.ax.scatter(
            df[self.lfc_col][up],
            df["neg_log10_padj"][up],
            s=self.dot_size,
            c=self.up_color,
            edgecolors=self.dot_edgecolor,
            alpha=self.dot_alpha,
            label="UP",
        )
        self.ax.scatter(
            df[self.lfc_col][~sig],
            df["neg_log10_padj"][~sig],
            s=self.dot_size,
            c=self.ns_color,
            edgecolors=self.dot_edgecolor,
            alpha=self.dot_alpha,
            label="NS",
        )
        self.ax.scatter(
            df[self.lfc_col][dn],
            df["neg_log10_padj"][dn],
            s=self.dot_size,
            c=self.dn_color,
            edgecolors=self.dot_edgecolor,
            alpha=self.dot_alpha,
            label="DN",
        )

        if self.show_cutoff_lines:
            self.ax.axhline(-np.log10(self.padj_cutoff), ls="--", lw=0.8, c="k")
            self.ax.axvline(self.lfc_cutoff, ls="--", lw=0.8, c="k")
            self.ax.axvline(-self.lfc_cutoff, ls="--", lw=0.8, c="k")

        lim = np.abs(self.ax.get_xlim()).max()
        self.ax.set_xlim(-lim, lim)

        self.ax.set_xlabel("log2FoldChange", fontsize=self.label_fontsize)
        self.ax.set_ylabel("-log10(padj)", fontsize=self.label_fontsize)
        self.ax.set_title(
            f"{self.comparison_pair}\npadj < {self.padj_cutoff} and |log2FC| >= {self.lfc_cutoff}",
            fontsize=self.title_fontsize,
        )
        self.ax.grid(False)

        up_anno = df[up & (df["neg_log10_padj"] > self.min_y)].nlargest(self.n_top, "rank_score")
        dn_anno = df[dn & (df["neg_log10_padj"] > self.min_y)].nlargest(self.n_top, "rank_score")
        anno_df = pd.concat([up_anno, dn_anno])

        texts = []
        for _, row in anno_df.iterrows():
            texts.append(
                self.ax.text(
                    row[self.lfc_col],
                    row["neg_log10_padj"],
                    row[self.gene_col],
                    fontsize=self.annotate_fontsize,
                    color="black",
                    ha="center",
                    va="bottom",
                )
            )

        self._adjust_texts(texts)

        if self.show_legend:
            self.ax.legend(
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                frameon=False,
                markerscale=2.5,
                labelspacing=1.2,
                handletextpad=1.0,
            )

        plt.tight_layout()
        return self.ax


def volcanoplot(
    df: pd.DataFrame,
    *,
    gene_col: str = VolcanoPlot.DEFAULT_GENE_COL,
    lfc_col: str = VolcanoPlot.DEFAULT_LFC_COL,
    padj_col: str = VolcanoPlot.DEFAULT_PADJ_COL,
    comparison_pair: str = VolcanoPlot.DEFAULT_COMPARISON_PAIR,
    padj_cutoff: float = VolcanoPlot.DEFAULT_PADJ_CUTOFF,
    lfc_cutoff: float = VolcanoPlot.DEFAULT_LFC_CUTOFF,
    figsize: tuple[float, float] | None = None,
    up_color: str = VolcanoPlot.DEFAULT_UP_COLOR,
    dn_color: str = VolcanoPlot.DEFAULT_DN_COLOR,
    ns_color: str = VolcanoPlot.DEFAULT_NS_COLOR,
    dot_size: float = BaseVolcanoPlot.DEFAULT_DOT_SIZE,
    dot_edgecolor: str = BaseVolcanoPlot.DEFAULT_DOT_EDGECOLOR,
    dot_alpha: float = BaseVolcanoPlot.DEFAULT_DOT_ALPHA,
    n_top: int = BaseVolcanoPlot.DEFAULT_N_TOP,
    min_y: float = VolcanoPlot.DEFAULT_MIN_Y,
    label_fontsize: int = BaseVolcanoPlot.DEFAULT_LABEL_FONTSIZE,
    title_fontsize: int = VolcanoPlot.DEFAULT_TITLE_FONTSIZE,
    annotate_fontsize: int = BaseVolcanoPlot.DEFAULT_ANNOTATE_FONTSIZE,
    show_legend: bool = VolcanoPlot.DEFAULT_SHOW_LEGEND,
    show_cutoff_lines: bool = VolcanoPlot.DEFAULT_SHOW_CUTOFF_LINES,
    show: bool = True,
    save: str | bool | None = None,
    return_fig: bool = False,
    **kwds,
) -> VolcanoPlot | None:
    """Make a volcano plot for differential expression results.

    This plot shows the relationship between log2 fold change and adjusted p-value,
    highlighting significantly up-regulated and down-regulated genes.

    Parameters
    ----------
    df
        DataFrame containing DEG results. Must have columns for gene names,
        log2 fold change, and adjusted p-values.
    gene_col
        Column name for gene names. Default is 'names'.
        For scanpy output, use 'names'. For DESeq2 output, use 'gene' or 'gene_name'.
    lfc_col
        Column name for log2 fold change. Default is 'logfoldchanges'.
        For scanpy output, use 'logfoldchanges'. For DESeq2 output, use 'log2FoldChange'.
    padj_col
        Column name for adjusted p-values. Default is 'pvals_adj'.
        For scanpy output, use 'pvals_adj'. For DESeq2 output, use 'padj'.
    comparison_pair
        Comparison pair name for title.
    padj_cutoff
        Adjusted p-value cutoff for significance. Default is 0.05.
    lfc_cutoff
        Log2 fold change cutoff for significance. Default is 1.
    figsize
        Figure size as (width, height). Default is (6, 5).
    up_color
        Color for up-regulated genes. Default is 'firebrick'.
    dn_color
        Color for down-regulated genes. Default is 'steelblue'.
    ns_color
        Color for non-significant genes. Default is 'grey'.
    dot_size
        Size of scatter dots. Default is 25.
    dot_edgecolor
        Edge color of dots. Default is 'black'.
    dot_alpha
        Alpha transparency of dots. Default is 0.8.
    n_top
        Number of top genes to annotate per direction. Default is 20.
    min_y
        Minimum -log10(padj) for annotation. Default is 2.
    label_fontsize
        Font size for axis labels. Default is 10.
    title_fontsize
        Font size for title. Default is 12.
    annotate_fontsize
        Font size for gene annotations. Default is 8.
    show_legend
        Whether to show legend. Default is True.
    show_cutoff_lines
        Whether to show cutoff lines. Default is True.
    show
        Whether to show the plot. Default is True.
    save
        If True or a string, save the figure.
    return_fig
        If True, returns the VolcanoPlot object.

    Returns
    -------
    If `return_fig` is True, returns a :class:`~pysckit.plotting.VolcanoPlot` object.

    Examples
    --------
    Using scanpy output:

    >>> import scanpy as sc
    >>> adata = sc.read("data.h5ad")
    >>> sc.tl.rank_genes_groups(adata, "clusters", method="wilcoxon")
    >>> df = sc.get.rank_genes_groups_df(adata, group='CD14+ Monocyte')
    >>> volcanoplot(df, comparison_pair='CD14+ Monocyte vs Others')

    Using DESeq2 output:

    >>> df = pd.read_csv("deseq2_results.csv")
    >>> volcanoplot(df, gene_col='gene', lfc_col='log2FoldChange', padj_col='padj')

    """
    vp = VolcanoPlot(
        df,
        gene_col=gene_col,
        lfc_col=lfc_col,
        padj_col=padj_col,
        comparison_pair=comparison_pair,
        padj_cutoff=padj_cutoff,
        lfc_cutoff=lfc_cutoff,
        figsize=figsize,
        up_color=up_color,
        dn_color=dn_color,
        ns_color=ns_color,
        dot_size=dot_size,
        dot_edgecolor=dot_edgecolor,
        dot_alpha=dot_alpha,
        n_top=n_top,
        min_y=min_y,
        label_fontsize=label_fontsize,
        title_fontsize=title_fontsize,
        annotate_fontsize=annotate_fontsize,
        show_legend=show_legend,
        show_cutoff_lines=show_cutoff_lines,
        **kwds,
    )

    if return_fig:
        return vp

    vp.make_figure()

    if save is not None:
        if isinstance(save, str):
            plt.savefig(save, dpi=100, bbox_inches="tight")
        else:
            plt.savefig("volcanoplot.png", dpi=100, bbox_inches="tight")

    if show:
        plt.show()

    return None


class GroupVolcanoPlot(BaseVolcanoPlot):
    """Group volcano plot for visualizing DEG results across multiple groups.

    This plot shows log2 fold changes across multiple cell types/groups in a single view,
    with jittered points, colored backgrounds, and gene annotations.

    Parameters
    ----------
    df
        DataFrame from sc.get.rank_genes_groups_df(adata, None).
        Must contain columns: names, logfoldchanges, group.
    gene_col
        Column name for gene names. Default is 'names'.
    lfc_col
        Column name for log2 fold change. Default is 'logfoldchanges'.
    group_col
        Column name for group/cell type. Default is 'group'.
    figsize
        Figure size as (width, height). Default is (12, 6).
    dot_size
        Size of scatter dots. Default is 12.
    dot_edgecolor
        Edge color of dots. Default is 'black'.
    dot_edgelw
        Line width of dot edges. Default is 0.5.
    dot_alpha
        Alpha transparency of dots. Default is 0.75.
    jitter_width
        Width of jitter for x-axis. Default is 0.45.
    jitter_seed
        Random seed for reproducible jitter. Default is 42.
    lfc_noise_std
        Standard deviation of noise added to logfoldchanges. Default is 0.2.
    n_top
        Number of top/bottom genes to annotate per group. Default is 10.
    annotate_fontsize
        Font size for gene annotations. Default is 8.
    label_fontsize
        Font size for axis labels. Default is 10.
    group_label_fontsize
        Font size for group labels at bottom. Default is 10.
    show_background
        Whether to show gradient background. Default is True.
    background_alpha
        Alpha for gradient background. Default is 0.15.
    max_lfc
        Maximum absolute logfoldchange to display. Points beyond this are filtered. Default is 10.
    show_spines
        Whether to show all spines. If False, only show left spine. Default is True.
    palette
        Color palette for groups. If None, uses tab10 colormap.

    Examples
    --------
    >>> import scanpy as sc
    >>> adata = sc.read("data.h5ad")
    >>> sc.tl.rank_genes_groups(adata, "clusters", method="wilcoxon")
    >>> df = sc.get.rank_genes_groups_df(adata, None)
    >>> GroupVolcanoPlot(df).make_figure()
    >>> plt.show()

    """

    DEFAULT_GROUP_COL = "group"
    DEFAULT_DOT_EDGELW = 0.5
    DEFAULT_JITTER_WIDTH = 0.45
    DEFAULT_JITTER_SEED = 42
    DEFAULT_LFC_NOISE_STD = 0.2
    DEFAULT_GROUP_LABEL_FONTSIZE = 10
    DEFAULT_SHOW_BACKGROUND = True
    DEFAULT_BACKGROUND_ALPHA = 0.15
    DEFAULT_MAX_LFC = 10
    DEFAULT_SHOW_SPINES = True

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        gene_col: str = BaseVolcanoPlot.DEFAULT_GENE_COL,
        lfc_col: str = BaseVolcanoPlot.DEFAULT_LFC_COL,
        group_col: str = DEFAULT_GROUP_COL,
        figsize: tuple[float, float] | None = None,
        dot_size: float = 12,
        dot_edgecolor: str = BaseVolcanoPlot.DEFAULT_DOT_EDGECOLOR,
        dot_edgelw: float = DEFAULT_DOT_EDGELW,
        dot_alpha: float = 0.75,
        jitter_width: float = DEFAULT_JITTER_WIDTH,
        jitter_seed: int = DEFAULT_JITTER_SEED,
        lfc_noise_std: float = DEFAULT_LFC_NOISE_STD,
        n_top: int = 10,
        annotate_fontsize: int = BaseVolcanoPlot.DEFAULT_ANNOTATE_FONTSIZE,
        label_fontsize: int = BaseVolcanoPlot.DEFAULT_LABEL_FONTSIZE,
        group_label_fontsize: int = DEFAULT_GROUP_LABEL_FONTSIZE,
        show_background: bool = DEFAULT_SHOW_BACKGROUND,
        background_alpha: float = DEFAULT_BACKGROUND_ALPHA,
        max_lfc: float = DEFAULT_MAX_LFC,
        show_spines: bool = DEFAULT_SHOW_SPINES,
        palette: str | None = None,
        **kwds,
    ):
        self.group_col = group_col
        self.dot_edgelw = dot_edgelw
        self.jitter_width = jitter_width
        self.jitter_seed = jitter_seed
        self.lfc_noise_std = lfc_noise_std
        self.group_label_fontsize = group_label_fontsize
        self.show_background = show_background
        self.background_alpha = background_alpha
        self.max_lfc = max_lfc
        self.show_spines = show_spines
        self.palette = palette

        self._rng = None
        self._groups = None
        self._n_groups = None
        self._uniq_groups = None
        self._palette = None

        super().__init__(
            df,
            gene_col=gene_col,
            lfc_col=lfc_col,
            figsize=figsize if figsize is not None else (12, 6),
            dot_size=dot_size,
            dot_edgecolor=dot_edgecolor,
            dot_alpha=dot_alpha,
            n_top=n_top,
            annotate_fontsize=annotate_fontsize,
            label_fontsize=label_fontsize,
            **kwds,
        )

    def _validate_columns(self):
        required_cols = [self.gene_col, self.lfc_col, self.group_col]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required columns: {missing_cols}.\n"
                f"Available columns: {self.df.columns.tolist()}"
            )

    def _prepare_data(self):
        self._df_raw = self.df.copy()

        mask = self._df_raw[self.lfc_col].abs() < self.max_lfc
        self._df_raw = self._df_raw[mask].copy()

        self._groups = self._df_raw[self.group_col].unique()
        self._n_groups = len(self._groups)

        codes, self._uniq_groups = pd.factorize(self._df_raw[self.group_col])
        self._df_raw["_group_code"] = codes

        self._rng = np.random.default_rng(self.jitter_seed)
        self._df_raw["_group_jitter"] = codes + self._rng.uniform(
            -self.jitter_width, self.jitter_width, len(self._df_raw)
        )

        self._df_raw[f"_{self.lfc_col}_jittered"] = (
            self._df_raw[self.lfc_col] + self._rng.normal(0, self.lfc_noise_std, len(self._df_raw))
        )

        if self.palette is None:
            self._palette = plt.cm.tab10(np.linspace(0, 1, self._n_groups))
        else:
            cmap = plt.get_cmap(self.palette)
            self._palette = cmap(np.linspace(0, 1, self._n_groups))

    def style(
        self,
        *,
        dot_size: float | None = None,
        dot_edgecolor: str | None = None,
        dot_edgelw: float | None = None,
        dot_alpha: float | None = None,
        show_background: bool | None = None,
        background_alpha: float | None = None,
        show_spines: bool | None = None,
    ) -> Self:
        """Modify plot visual parameters.

        Parameters
        ----------
        dot_size
            Size of scatter dots.
        dot_edgecolor
            Edge color of dots.
        dot_edgelw
            Line width of dot edges.
        dot_alpha
            Alpha transparency of dots.
        show_background
            Whether to show gradient background.
        background_alpha
            Alpha for gradient background.
        show_spines
            Whether to show all spines. If False, only show left spine.

        Returns
        -------
        :class:`~pysckit.plotting.GroupVolcanoPlot`

        """
        super().style(
            dot_size=dot_size,
            dot_edgecolor=dot_edgecolor,
            dot_alpha=dot_alpha,
        )
        if dot_edgelw is not None:
            self.dot_edgelw = dot_edgelw
        if show_background is not None:
            self.show_background = show_background
        if background_alpha is not None:
            self.background_alpha = background_alpha
        if show_spines is not None:
            self.show_spines = show_spines

        return self

    def make_figure(self):
        """Make the group volcano plot figure."""
        from matplotlib.collections import PolyCollection

        self.fig, self.ax = plt.subplots(figsize=self.figsize)

        df = self._df_raw
        codes = df["_group_code"].values

        self.ax.scatter(
            df["_group_jitter"],
            df[f"_{self.lfc_col}_jittered"],
            s=self.dot_size,
            c=self._palette[codes],
            edgecolors=self.dot_edgecolor,
            lw=self.dot_edgelw,
            alpha=self.dot_alpha,
        )

        n = self._n_groups
        pad = 0.06 * np.diff(self.ax.get_ylim())[0]
        for idx, (lab, color) in enumerate(zip(self._uniq_groups, self._palette)):
            self.ax.add_patch(
                plt.Rectangle(
                    (idx - 0.5, -pad / 2),
                    1,
                    pad,
                    facecolor=color,
                    edgecolor="k",
                    lw=1,
                    transform=self.ax.transData,
                    clip_on=False,
                )
            )
            self.ax.text(
                idx,
                0,
                lab,
                ha="center",
                va="center",
                color="w",
                weight="bold",
                fontsize=self.group_label_fontsize,
            )

        anno_df = (
            df.groupby(self.group_col, group_keys=False)
            .apply(
                lambda x: pd.concat(
                    [x.nlargest(self.n_top, self.lfc_col), x.nsmallest(self.n_top, self.lfc_col)]
                ),
                include_groups=False,
            )
            .reset_index(drop=True)
        )

        texts = []
        for _, r in anno_df.iterrows():
            texts.append(
                self.ax.text(
                    r["_group_jitter"],
                    r[f"_{self.lfc_col}_jittered"],
                    r[self.gene_col],
                    fontsize=self.annotate_fontsize,
                    ha="center",
                    va="bottom",
                )
            )

        if len(texts) > 0:
            try:
                from adjustText import adjust_text
                adjust_text(
                    texts,
                    ax=self.ax,
                    ensure_inside_axes=True,
                    expand_axes=False,
                    arrowprops=dict(arrowstyle="-", color="grey", lw=0.5),
                    force_text=(1, 2),
                    force_points=(0.8, 0.8),
                    lim=150,
                )
            except ImportError:
                pass

        self.ax.grid(False)
        self.ax.set_xlim(-0.5, n - 0.5)
        self.ax.margins(x=0, y=0.1)
        self.ax.set_xticks([])
        self.ax.set_xlabel("Celltype", fontsize=self.label_fontsize)
        self.ax.set_ylabel("Log2FoldChange", fontsize=self.label_fontsize)

        if self.show_spines:
            for spine in self.ax.spines.values():
                spine.set_color("black")
                spine.set_linewidth(1.5)
        else:
            self.ax.spines["top"].set_visible(False)
            self.ax.spines["right"].set_visible(False)
            self.ax.spines["bottom"].set_visible(False)
            self.ax.spines["left"].set_color("black")
            self.ax.spines["left"].set_linewidth(1.5)

        self.ax.tick_params(
            axis="both",
            which="major",
            direction="out",
            length=3,
            top=False,
            right=False,
            left=True,
            bottom=False if not self.show_spines else True,
            width=1.5,
        )

        if self.show_background:
            y_min, y_max = self.ax.get_ylim()
            grad = PolyCollection(
                [
                    [(x - 0.5, y_min), (x + 0.5, y_min), (x + 0.5, y_max), (x - 0.5, y_max)]
                    for x in range(n)
                ],
                facecolors=self._palette,
                alpha=self.background_alpha,
                lw=0,
                zorder=0,
            )
            self.ax.add_collection(grad)

        plt.tight_layout()
        return self.ax


def group_volcano_plot(
    df: pd.DataFrame,
    *,
    gene_col: str = GroupVolcanoPlot.DEFAULT_GENE_COL,
    lfc_col: str = GroupVolcanoPlot.DEFAULT_LFC_COL,
    group_col: str = GroupVolcanoPlot.DEFAULT_GROUP_COL,
    figsize: tuple[float, float] | None = None,
    dot_size: float = 12,
    dot_edgecolor: str = BaseVolcanoPlot.DEFAULT_DOT_EDGECOLOR,
    dot_edgelw: float = GroupVolcanoPlot.DEFAULT_DOT_EDGELW,
    dot_alpha: float = 0.75,
    jitter_width: float = GroupVolcanoPlot.DEFAULT_JITTER_WIDTH,
    jitter_seed: int = GroupVolcanoPlot.DEFAULT_JITTER_SEED,
    lfc_noise_std: float = GroupVolcanoPlot.DEFAULT_LFC_NOISE_STD,
    n_top: int = 10,
    annotate_fontsize: int = BaseVolcanoPlot.DEFAULT_ANNOTATE_FONTSIZE,
    label_fontsize: int = BaseVolcanoPlot.DEFAULT_LABEL_FONTSIZE,
    group_label_fontsize: int = GroupVolcanoPlot.DEFAULT_GROUP_LABEL_FONTSIZE,
    show_background: bool = GroupVolcanoPlot.DEFAULT_SHOW_BACKGROUND,
    background_alpha: float = GroupVolcanoPlot.DEFAULT_BACKGROUND_ALPHA,
    max_lfc: float = GroupVolcanoPlot.DEFAULT_MAX_LFC,
    show_spines: bool = GroupVolcanoPlot.DEFAULT_SHOW_SPINES,
    palette: str | None = None,
    show: bool = True,
    save: str | bool | None = None,
    return_fig: bool = False,
    **kwds,
) -> GroupVolcanoPlot | None:
    """Make a group volcano plot for DEG results across multiple groups.

    This plot shows log2 fold changes across multiple cell types/groups in a single view,
    with jittered points, colored backgrounds, and gene annotations.

    Parameters
    ----------
    df
        DataFrame from sc.get.rank_genes_groups_df(adata, None).
        Must contain columns: names, logfoldchanges, group.
    gene_col
        Column name for gene names. Default is 'names'.
    lfc_col
        Column name for log2 fold change. Default is 'logfoldchanges'.
    group_col
        Column name for group/cell type. Default is 'group'.
    figsize
        Figure size as (width, height). Default is (12, 6).
    dot_size
        Size of scatter dots. Default is 12.
    dot_edgecolor
        Edge color of dots. Default is 'black'.
    dot_edgelw
        Line width of dot edges. Default is 0.5.
    dot_alpha
        Alpha transparency of dots. Default is 0.75.
    jitter_width
        Width of jitter for x-axis. Default is 0.45.
    jitter_seed
        Random seed for reproducible jitter. Default is 42.
    lfc_noise_std
        Standard deviation of noise added to logfoldchanges. Default is 0.2.
    n_top
        Number of top/bottom genes to annotate per group. Default is 10.
    annotate_fontsize
        Font size for gene annotations. Default is 8.
    label_fontsize
        Font size for axis labels. Default is 10.
    group_label_fontsize
        Font size for group labels at bottom. Default is 10.
    show_background
        Whether to show gradient background. Default is True.
    background_alpha
        Alpha for gradient background. Default is 0.15.
    max_lfc
        Maximum absolute logfoldchange to display. Default is 10.
    show_spines
        Whether to show all spines. If False, only show left spine. Default is True.
    palette
        Color palette for groups. If None, uses tab10 colormap.
    show
        Whether to show the plot. Default is True.
    save
        If True or a string, save the figure.
    return_fig
        If True, returns the GroupVolcanoPlot object.

    Returns
    -------
    If `return_fig` is True, returns a :class:`~pysckit.plotting.GroupVolcanoPlot` object.

    Examples
    --------
    >>> import scanpy as sc
    >>> adata = sc.read("data.h5ad")
    >>> sc.tl.rank_genes_groups(adata, "clusters", method="wilcoxon")
    >>> df = sc.get.rank_genes_groups_df(adata, None)
    >>> group_volcano_plot(df)

    """
    gvp = GroupVolcanoPlot(
        df,
        gene_col=gene_col,
        lfc_col=lfc_col,
        group_col=group_col,
        figsize=figsize,
        dot_size=dot_size,
        dot_edgecolor=dot_edgecolor,
        dot_edgelw=dot_edgelw,
        dot_alpha=dot_alpha,
        jitter_width=jitter_width,
        jitter_seed=jitter_seed,
        lfc_noise_std=lfc_noise_std,
        n_top=n_top,
        annotate_fontsize=annotate_fontsize,
        label_fontsize=label_fontsize,
        group_label_fontsize=group_label_fontsize,
        show_background=show_background,
        background_alpha=background_alpha,
        max_lfc=max_lfc,
        show_spines=show_spines,
        palette=palette,
        **kwds,
    )

    if return_fig:
        return gvp

    gvp.make_figure()

    if save is not None:
        if isinstance(save, str):
            plt.savefig(save, dpi=100, bbox_inches="tight")
        else:
            plt.savefig("group_volcano_plot.png", dpi=100, bbox_inches="tight")

    if show:
        plt.show()

    return None

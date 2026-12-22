"""Volcano plot for visualizing differential expression results."""
from __future__ import annotations

from typing import TYPE_CHECKING
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from typing import Self


class BaseVolcanoPlot(ABC):
    DEFAULT_GENE_COL = "names"
    DEFAULT_LFC_COL = "logfoldchanges"
    DEFAULT_FIGSIZE = (6, 5)
    DEFAULT_DOT_SIZE = 25
    DEFAULT_DOT_EDGECOLOR = "black"
    DEFAULT_DOT_ALPHA = 0.8
    DEFAULT_N_TOP = 20
    DEFAULT_ANNOTATE_FONTSIZE = 8
    DEFAULT_LABEL_FONTSIZE = 10
    #: (attribute holding the column name, description) of every column the DataFrame must have
    REQUIRED_COLS: tuple[tuple[str, str], ...] = ()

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

    def _validate_columns(self):
        """Validate that every column listed in ``REQUIRED_COLS`` exists in the DataFrame."""
        missing_cols = [
            f"'{getattr(self, attr)}' ({description})"
            for attr, description in self.REQUIRED_COLS
            if getattr(self, attr) not in self.df.columns
        ]
        if missing_cols:
            raise ValueError(
                f"Missing required columns: {missing_cols}.\n"
                f"Available columns: {self.df.columns.tolist()}\n"
                f"Please specify the correct column names using the *_col parameters."
            )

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
        :class:`~scatviz.plotting.BaseVolcanoPlot`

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
        if n_top is not None:
            self.n_top = n_top
        if fontsize is not None:
            self.annotate_fontsize = fontsize

        return self

    def get_data(self) -> pd.DataFrame:
        return self._df_raw.copy() if self._df_raw is not None else self.df.copy()

    #: keyword arguments for adjustText.adjust_text; entries set to None by a caller are dropped
    ADJUST_TEXT_KWDS: dict = {
        "arrowprops": dict(arrowstyle="-", color="grey", lw=0.5),
        "expand_points": (1.5, 1.5),
        "force_text": (0.8, 0.8),
    }

    def _adjust_texts(self, texts: list, **kwds):
        if len(texts) > 0:
            try:
                from adjustText import adjust_text

                params = {k: v for k, v in {**self.ADJUST_TEXT_KWDS, **kwds}.items() if v is not None}
                adjust_text(texts, ax=self.ax, **params)
            except ImportError:
                pass


def _finish_plot(plot: BaseVolcanoPlot, show: bool, save: str | bool | None, default_filename: str) -> None:
    """Shared tail of the ``volcanoplot`` / ``group_volcano_plot`` functions."""
    plot.make_figure()

    if save is not None:
        filename = save if isinstance(save, str) else f"{default_filename}.png"
        plot.fig.savefig(filename, dpi=100, bbox_inches="tight")

    if show:
        plt.show()


class VolcanoPlot(BaseVolcanoPlot):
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
    REQUIRED_COLS = (
        ("gene_col", "gene names"),
        ("lfc_col", "log fold change"),
        ("padj_col", "adjusted p-value"),
    )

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
        )

    def _prepare_data(self):
        self._df_raw = self.df.copy()

        # padj == 0 would give -log10(padj) = inf; floor it at the smallest positive float
        padj = self._df_raw[self.padj_col].clip(lower=np.finfo(float).tiny)
        self._df_raw["neg_log10_padj"] = -np.log10(padj)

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
    show: bool = True,
    save: str | bool | None = None,
    return_fig: bool = False,
    **kwargs,
) -> VolcanoPlot | None:
    vp = VolcanoPlot(df, **kwargs)

    if return_fig:
        return vp

    _finish_plot(vp, show, save, "volcanoplot")
    return None


class GroupVolcanoPlot(BaseVolcanoPlot):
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
    REQUIRED_COLS = (
        ("gene_col", "gene names"),
        ("lfc_col", "log fold change"),
        ("group_col", "group/cell type"),
    )

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        gene_col: str = BaseVolcanoPlot.DEFAULT_GENE_COL,
        lfc_col: str = BaseVolcanoPlot.DEFAULT_LFC_COL,
        group_col: str = DEFAULT_GROUP_COL,
        groups: list[str] | None = None,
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
    ):
        if groups is not None:
            df = df[df[group_col].isin(groups)].copy()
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

        self._adjust_texts(
            texts,
            ensure_inside_axes=True,
            expand_axes=False,
            expand_points=None,  # use adjustText's own default
            force_text=(1, 2),
            force_points=(0.8, 0.8),
            lim=150,
        )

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
    show: bool = True,
    save: str | bool | None = None,
    return_fig: bool = False,
    **kwargs,
) -> GroupVolcanoPlot | None:
    gvp = GroupVolcanoPlot(df, **kwargs)

    if return_fig:
        return gvp

    _finish_plot(gvp, show, save, "group_volcano_plot")
    return None

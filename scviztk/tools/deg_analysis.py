"""Differential gene expression analysis.

Provides a wrapper around Scanpy's ``rank_genes_groups`` and
``rank_genes_groups_df`` for identifying marker genes across cell groups.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from scanpy.get import rank_genes_groups_df
from scanpy.tools import rank_genes_groups

MethodType = Literal["logreg", "t-test", "wilcoxon", "t-test_overestim_var"]
CorrMethodType = Literal["benjamini-hochberg", "bonferroni"]


def _validate_inputs(
    adata: AnnData,
    groupby: str,
    layer: str | None,
    pval_cutoff: float | None,
    log2fc_min: float | None,
    log2fc_max: float | None,
) -> None:
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("`adata` must contain at least one observation and one variable.")
    if groupby not in adata.obs.columns:
        raise KeyError(f"`groupby` column {groupby!r} not found in `adata.obs`.")
    if layer is not None and layer not in adata.layers:
        raise KeyError(f"`layer` {layer!r} not found in `adata.layers`.")
    if pval_cutoff is not None and not (0.0 <= pval_cutoff <= 1.0):
        raise ValueError(f"`pval_cutoff` must be between 0 and 1, got {pval_cutoff}.")
    if (
        log2fc_min is not None
        and log2fc_max is not None
        and log2fc_min > log2fc_max
    ):
        raise ValueError(
            f"`log2fc_min` ({log2fc_min}) cannot be greater than `log2fc_max` ({log2fc_max})."
        )


def _normalize_groups(groups: Literal["all"] | str | Iterable[str]) -> Literal["all"] | list[str]:
    if groups == "all":
        return "all"
    if isinstance(groups, str):
        return [groups]
    return list(groups)


def find_markers(
    adata: AnnData,
    groupby: str,
    *,
    mask_var: np.ndarray | str | None = None,
    use_raw: bool | None = None,
    layer: str | None = None,
    groups: Literal["all"] | str | Iterable[str] = "all",
    reference: str = "rest",
    n_genes: int | None = None,
    method: MethodType | None = None,
    corr_method: CorrMethodType = "benjamini-hochberg",
    tie_correct: bool = False,
    rankby_abs: bool = False,
    pts: bool = True,
    key_added: str | None = None,
    copy: bool = False,
    pval_cutoff: float | None = None,
    log2fc_min: float | None = None,
    log2fc_max: float | None = None,
    gene_symbols: str | None = None,
    **kwds,
) -> pd.DataFrame:
    _validate_inputs(
        adata=adata,
        groupby=groupby,
        layer=layer,
        pval_cutoff=pval_cutoff,
        log2fc_min=log2fc_min,
        log2fc_max=log2fc_max,
    )

    target_adata = adata.copy() if copy else adata
    normalized_groups = _normalize_groups(groups)
    res_key = key_added if key_added is not None else "rank_genes_groups"

    # When copy=False, rank_genes_groups writes results into target_adata.uns[res_key];
    # when copy=True, only target_adata is mutated so the caller's adata stays clean.
    rank_genes_groups(
        target_adata,
        groupby=groupby,
        mask_var=mask_var,
        use_raw=use_raw,
        layer=layer,
        groups=normalized_groups,
        reference=reference,
        n_genes=n_genes,
        method=method,
        corr_method=corr_method,
        tie_correct=tie_correct,
        rankby_abs=rankby_abs,
        pts=pts,
        key_added=key_added,
        **kwds,
    )

    return rank_genes_groups_df(
        target_adata,
        group=None,
        key=res_key,
        pval_cutoff=pval_cutoff,
        log2fc_min=log2fc_min,
        log2fc_max=log2fc_max,
        gene_symbols=gene_symbols,
    )


def top_markers_per_group(
    markers_df: pd.DataFrame,
    top_n: int = 10,
    group_col: str = "group",
    sort_by: str = "logfoldchanges",
    ascending: bool = False,
) -> pd.DataFrame:
    """Extract top N marker genes per group from ``find_markers`` output."""
    if top_n < 1:
        raise ValueError(f"`top_n` must be >= 1, got {top_n}.")
    if markers_df.empty:
        return markers_df.copy()
    if group_col not in markers_df.columns:
        raise KeyError(f"`group_col` {group_col!r} not found in markers DataFrame.")
    if sort_by not in markers_df.columns:
        raise KeyError(f"`sort_by` {sort_by!r} not found in markers DataFrame.")

    return (
        markers_df.sort_values(sort_by, ascending=ascending)
        .groupby(group_col, observed=True, sort=False)
        .head(top_n)
        .reset_index(drop=True)
    )

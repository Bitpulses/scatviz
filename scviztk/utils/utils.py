"""Common utility functions.

Provides common utility functions for data I/O, manipulation,
and preprocessing on ``AnnData`` objects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scanpy as sc
from anndata import AnnData
from scipy.sparse import diags, issparse


def read_10x_mtx(
    path: str | Path,
    var_names: str = "gene_symbols",
    cache: bool = True,
    **kwargs: Any,
) -> AnnData:
    return sc.read_10x_mtx(path, var_names=var_names, cache=cache, **kwargs)


def read_h5ad(
    filename: str | Path,
    backed: str | bool | None = None,
) -> AnnData:
    return sc.read_h5ad(filename, backed=backed)


def write_h5ad(
    adata: AnnData,
    filename: str | Path,
    compression: str | None = None,
) -> None:
    adata.write_h5ad(filename, compression=compression)


def merge_adata(
    adatas: list[AnnData],
    join: str = "inner",
    batch_key: str = "batch",
    batch_categories: list[str] | None = None,
    index_unique: str = "-",
) -> AnnData:
    if not adatas:
        raise ValueError("`adatas` must not be empty.")
    return sc.concat(
        adatas,
        join=join,
        label=batch_key,
        keys=batch_categories,
        index_unique=index_unique,
    )


def subsample_adata(
    adata: AnnData,
    n_obs: int | None = None,
    fraction: float | None = None,
    random_state: int = 0,
    copy: bool = False,
) -> AnnData | None:
    if n_obs is not None and fraction is not None:
        raise ValueError("Specify either `n_obs` or `fraction`, not both.")

    if n_obs is not None:
        if n_obs < 0:
            raise ValueError(f"`n_obs` must be >= 0, got {n_obs}.")
        target_n = min(n_obs, adata.n_obs)
    elif fraction is not None:
        if not (0.0 <= fraction <= 1.0):
            raise ValueError(f"`fraction` must be between 0.0 and 1.0, got {fraction}.")
        target_n = int(adata.n_obs * fraction)
    else:
        raise ValueError("Must specify either `n_obs` or `fraction`.")

    target_adata = adata.copy() if copy else adata
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(target_adata.n_obs, size=target_n, replace=False))
    target_adata._inplace_subset_obs(indices)
    return target_adata if copy else None

from typing import Any

import scanpy as sc
from anndata import AnnData


def log_normalization(
    adata: AnnData,
    target_sum: float | None = 1e4,
    base: float | None = None,
    layer: str | None = None,
    inplace: bool = True,
) -> Any:
    """Normalize counts per cell and apply log1p transformation via Scanpy.

    Parameters
    ----------
    adata
        Annotated data matrix.
    target_sum
        Target library size per cell before log1p. Pass ``None`` to skip
        library-size normalization and only apply ``log1p``.
    base
        Optional logarithm base. When ``None``, natural log is used.
    layer
        Layer name in ``adata.layers`` to process instead of ``adata.X``.
    inplace
        If ``True``, update ``adata.X`` or ``adata.layers[layer]`` in place
        and return ``None``; otherwise return the transformed matrix.
    """
    if base is not None and (base <= 0 or base == 1):
        raise ValueError(f"`base` must be positive and not equal to 1, got {base}.")
    if target_sum is not None and target_sum <= 0:
        raise ValueError(f"`target_sum` must be positive, got {target_sum}.")
    if layer is not None and layer not in adata.layers:
        raise KeyError(f"`layer` {layer!r} not found in `adata.layers`.")

    work_adata = adata if inplace else adata.copy()

    if target_sum is not None:
        sc.pp.normalize_total(
            work_adata,
            target_sum=target_sum,
            layer=layer,
            inplace=True,
        )

    sc.pp.log1p(
        work_adata,
        base=base,
        layer=layer,
        copy=False,
    )

    if inplace:
        return None
    return work_adata.X if layer is None else work_adata.layers[layer]

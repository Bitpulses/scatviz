"""
Stacked violin plots for gene expression

The violins of several genes are stacked vertically (or horizontally when
``swap_axes`` is used), sharing one categorical axis, which makes the
expression of many genes across groups easy to compare.
"""
import matplotlib.pyplot as plt
from scanpy.get import obs_df as sc_get_obs_df
from anndata import AnnData
import seaborn as sns
from typing import Union,Optional, List, Dict

def stacked_violin(adata: AnnData,
                   keys: Union[str, List[str]],
                   groupby: str,
                   use_raw: bool=False,
                   layer: Optional[str] = None,
                   only_boxplot: bool=False, 
                   show_box: bool=True,                 
                   swap_axes: bool=False, 
                   violin_color_by: str = "row",
                   palette: Union[str, List[str], Dict[str, str]] = "Set2",
                   bg_mode: Optional[str] = "row",      # "row", "column",  None
                   bg_alpha: Union[int, float] = 0.5,       
                   aspect: Union[int, float] = 3.0,
                   height: Union[int, float] = 1.5,
                   figsize: Optional[tuple] = None,
                   fs: Union[int, float] = 11,
                   lw: Union[int, float] = 0.8,
                   pad: Union[int, float] = 5, 
                   hspace: Union[int, float] = 0,
                   show_internal_spines: bool = True
                   ) -> sns.FacetGrid:
    """
    Plot a stacked violin plot for gene expression across different groups.

    Parameters
    ----------
    adata
        Annotated data matrix (AnnData object).
    keys
        Variables to plot (e.g., gene names or obs columns). Can be a single string or a list.
    groupby
        The key of the observation grouping to consider (e.g., 'cell_type' or 'cluster').    use_raw
        Use `adata.raw` for plotting. Default is False.
    layer
        Name of the AnnData object layer that wants to be plotted. If None, uses `adata.X`.
    only_boxplot
        If True, plot only boxplots instead of violins.
    show_box
        Whether to draw a narrow boxplot inside the violins.
    swap_axes
        If True, swap the x and y axes (genes on x-axis, groups on y-axis).
    violin_color_by
        Basis for coloring the violins. Options: 'row' or 'column'.
    palette
        Colors to use for plotting. Can be a seaborn palette name, a list of colors, or a dict mapping.
    bg_mode
        Background coloring mode. 'row' colors the entire row, 'column' colors individual columns. 
        Set to None to disable background coloring.
    bg_alpha
        Transparency level for the background colors (0 to 1).
    aspect
        Aspect ratio of each facet (width / height).
    height
        Height of each facet in inches.
    figsize
        Overall figure size as (width, height) in inches. If provided, overrides
        `aspect` and `height`. Default is None (use aspect/height).
    fs
        Base font size for labels and ticks.
    lw
        Line width for spines, boxplots, and violin outlines.
    pad
        Padding between labels and axes.
    hspace
        Vertical spacing between stacked subplots. Set to 0 for a "tight" stacked look.
    show_internal_spines
        Whether to show the top/bottom spines between adjacent facets.

    Returns
    -------
    sns.FacetGrid
        The Seaborn FacetGrid object containing the plot.
    
    Example
    -------
    >>> stacked_violin(adata=adata, keys=keys,layer="log1p",groupby='clusters',violin_color_by = "column")
    """

    # Handle potential None for keys to avoid TypeError during concatenation
    keys_list = [keys] if isinstance(keys, str) else (keys if keys is not None else [])
    
    col_var = groupby
    row_var = 'gene'
    value_var = 'expression'

    # Preparing data
    df_expr = sc_get_obs_df(
        adata=adata, 
        keys= keys_list + [groupby], 
        use_raw=use_raw,
        layer=layer
    )
    df_melted = df_expr.melt(id_vars=groupby, var_name=row_var, value_name=value_var)

    # 1. Determine variable mapping
    actual_row = col_var if swap_axes else row_var
    actual_x = row_var if swap_axes else col_var

    # 2. Prepare colors and categories
    unique_rows = df_melted[actual_row].unique()
    unique_x = df_melted[actual_x].unique()
    num_rows = len(unique_rows)
    num_cols = len(unique_x)
    
    row_colors = sns.color_palette(palette, n_colors=num_rows)
    x_colors = sns.color_palette(palette, n_colors=num_cols)

    # 3. Initialize FacetGrid
    hue_col = actual_row if violin_color_by == "row" else actual_x
    # The palette must hold one color per hue level; with violin_color_by="column"
    # those are the x categories (columns), not the rows
    if isinstance(palette, dict):
        grid_palette = palette
    else:
        grid_palette = sns.color_palette(palette, n_colors=len(df_melted[hue_col].unique()))
    g = sns.FacetGrid(df_melted, row=actual_row, hue=hue_col, 
                    palette=grid_palette, aspect=aspect, height=height, sharey=False)
    if figsize is not None:
        g.figure.set_size_inches(figsize)
    x_order = list(unique_x)

    # 4. Plotting layers
    if only_boxplot:
        g.map(sns.boxplot, actual_x, value_var, order=x_order, width=0.6, showfliers=False, linewidth=lw, zorder=3)
    else:
        g.map(sns.violinplot, actual_x, value_var, order=x_order, cut=0, inner=None, width=0.8,
              edgecolor='black', linewidth=lw, zorder=2)
        if show_box:
            g.map(sns.boxplot, actual_x, value_var, order=x_order,
                  width=0.15, showfliers=False, color="white",
                  boxprops={'edgecolor': 'black', 'facecolor': 'white', 'linewidth': lw, 'zorder': 3},
                  whiskerprops={'color': 'black', 'linewidth': lw, 'zorder': 3},
                  capprops={'color': 'black', 'linewidth': lw, 'zorder': 3},
                  medianprops={'color': 'black', 'linewidth': lw, 'zorder': 3})

    g.set_titles("")
    g.set_axis_labels("", "")

    fixed_x_min = -0.5
    fixed_x_max = num_cols - 0.5

    # 5. Iterative customization
    for i, ax in enumerate(g.axes.flat):
        # 强制统一 X 轴范围，确保背景色块对齐
        ax.set_xlim(fixed_x_min, fixed_x_max)

        # Background logic
        if bg_mode == "row":
            ax.patch.set_facecolor(row_colors[i % len(row_colors)])
            ax.patch.set_alpha(bg_alpha)
        elif bg_mode == "column":
            for j, x_color in enumerate(x_colors):
                # 每个色块占据 1.0 个单位宽度，从 j-0.5 到 j+0.5
                ax.axvspan(j - 0.5, j + 0.5, facecolor=x_color, alpha=bg_alpha, zorder=0, lw=0)

        # Spine settings
        ax.spines['left'].set_visible(True)
        ax.spines['right'].set_visible(True)
        if not show_internal_spines:
            ax.spines['top'].set_visible(True if i == 0 else False)
            ax.spines['bottom'].set_visible(True if i == num_rows - 1 else False)
        else:
            ax.spines['top'].set_visible(True)
            ax.spines['bottom'].set_visible(True)
        
        for spine in ax.spines.values():
            if spine.get_visible():
                spine.set_linewidth(lw)
                spine.set_edgecolor('black')

        # --- Y轴范围校准 ---
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max) 
        
        # --- 刻度与标签 ---
        ax.yaxis.tick_right()
        ax.tick_params(axis='y', which='major', labelright=True, labelleft=False, right=True, width=lw, length=4, labelsize=fs-2)
        ax.set_ylabel(unique_rows[i], rotation=0, ha='right', va='center', fontweight='normal', fontsize=fs, labelpad=pad)
        
        # 左侧指示刻度
        ax.set_yticks([y_max / 2], minor=True)
        ax.tick_params(axis='y', which='minor', left=True, right=False, width=lw, length=4)

        if i == num_rows - 1:
            ax.tick_params(axis='x', labelbottom=True, bottom=True, width=lw, length=4, labelsize=fs, pad=pad)
            plt.setp(ax.get_xticklabels(), rotation=90, ha='center', va='top')
        else:
            ax.tick_params(axis='x', labelbottom=False, bottom=False)

    plt.subplots_adjust(left=0.25, right=0.85, hspace=hspace, bottom=0.2, top=0.95)
    return g

# stacked_violin(
#     adata=adata, 
#     keys=keys,
#     layer="log1p",
#     groupby='clusters',
#     violin_color_by = "column",
#     only_boxplot=False,
#     show_box=True,
#     swap_axes=False,
#     bg_mode="row")
# plt.show()
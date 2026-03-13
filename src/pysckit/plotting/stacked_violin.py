"""Test script for stacked_violin with pancreas data (show=True)"""
import seaborn as sns
import matplotlib.pyplot as plt
from scanpy.get import obs_df as sc_get_obs_df
from scanpy import read as sc_read
from anndata import AnnData


print("="*60)
print("Loading pancreas_day15.h5ad data...")
print("="*60)

adata = sc_read(r'D:\plotting\pancreas_day15_sub.h5ad')
keys = ['Gcg', 'Malat1', 'Pyy', "Iapp", "Bex2", "Krt7", "Cryba2"]

groupby = "clusters"
layer = "log1p"
use_raw= False

def stacked_violin(adata: AnnData,
                   keys: list[str] = None, 
                   groupby: str | None = None,
                   use_raw: bool=False,
                   only_boxplot: bool=False, 
                   show_box: bool=True,      
                   swap_axes: bool=False, 
                   violin_color_by: str = "row",
                   palette: str = "Set2",
                   bg_mode: str = "row",      # "row", "column",  None
                   bg_alpha: float = 0.5,       
                   aspect: float = 3.0,
                   height: float = 1.5,
                   fs: int = 11,
                   lw: float = 0.8,
                   pad: int = 5, 
                   hspace: int = 0,
                   show_internal_spines: bool = True
                   ):
    
    col_var = groupby
    row_var = 'gene'
    value_var = 'expression'

    # Preparing data
    df_expr = sc_get_obs_df(
        adata=adata, 
        keys= keys + [groupby], 
        use_raw=use_raw,
        layer=layer
    )
    df_melted = df_expr.melt(id_vars=groupby, var_name=row_var, value_name=value_var)

    print(df_melted.head())

    # 1. 确定变量映射
    actual_row = col_var if swap_axes else row_var
    actual_x = row_var if swap_axes else col_var

    # 2. 准备颜色和类别
    unique_rows = df_melted[actual_row].unique()
    unique_x = df_melted[actual_x].unique()
    num_rows = len(unique_rows)
    num_cols = len(unique_x)
    
    row_colors = sns.color_palette(palette, n_colors=num_rows)
    x_colors = sns.color_palette(palette, n_colors=num_cols)

    # 3. 初始化 FacetGrid
    hue_col = actual_row if violin_color_by == "row" else actual_x
    g = sns.FacetGrid(df_melted, row=actual_row, hue=hue_col, 
                    palette=palette, aspect=aspect, height=height, sharey=False)
    x_order = list(unique_x)

    # 4. 绘图层
    if only_boxplot:
        g.map(sns.boxplot, actual_x, value_var, order=x_order, width=0.6, showfliers=False, linewidth=lw)
    else:
        g.map(sns.violinplot, actual_x, value_var, order=x_order, cut=0, inner=None, width=0.8)
        if show_box:
            g.map(sns.boxplot, actual_x, value_var, order=x_order,
                  width=0.15, showfliers=False, color="white",
                  boxprops={'edgecolor': 'black', 'facecolor': 'white', 'linewidth': lw},
                  whiskerprops={'color': 'black', 'linewidth': lw},
                  capprops={'color': 'black', 'linewidth': lw},
                  medianprops={'color': 'black', 'linewidth': lw})

    g.set_titles("")
    g.set_axis_labels("", "")

    # --- 核心修复：统一 X 轴范围，消除“金字塔”错位 ---
    # 分类轴的标准范围是 [-0.5, num_cols - 0.5]
    fixed_x_min = -0.5
    fixed_x_max = num_cols - 0.5

    # 5. 定制化循环
    for i, ax in enumerate(g.axes.flat):
        # 强制统一 X 轴范围，确保背景色块对齐
        ax.set_xlim(fixed_x_min, fixed_x_max)

        # --- 背景色填充逻辑 ---
        if bg_mode == "row":
            ax.patch.set_facecolor(row_colors[i % len(row_colors)])
            ax.patch.set_alpha(bg_alpha)
        elif bg_mode == "column":
            for j, x_color in enumerate(x_colors):
                # 每个色块占据 1.0 个单位宽度，从 j-0.5 到 j+0.5
                ax.axvspan(j - 0.5, j + 0.5, facecolor=x_color, alpha=bg_alpha, zorder=0, lw=0)

        # --- 边框设置 ---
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

stacked_violin(
    adata=adata, 
    keys=keys,
    groupby='clusters',
    violin_color_by = "column",
    only_boxplot=False,
    show_box=True,
    swap_axes=False,
    bg_mode="row")
plt.show()

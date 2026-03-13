"""Test script for stacked_violin with pancreas data (show=True)"""
import sys
sys.path.insert(0, './src')

import scanpy as sc
import matplotlib.pyplot as plt
import pandas as pd
from scanpy.get import obs_df as sc_get_obs_df
from scanpy import read as sc_read
print("="*60)
print("Loading pancreas_day15.h5ad data...")
print("="*60)

adata = sc_read(r'.\datasets\pancreas_day15_sub.h5ad')
keys = ['Gcg', 'Malat1', 'Pyy', "Iapp", "Bex2", "Krt7", "Cryba2"]

groupby = "clusters"
layer = "log1p"
use_raw= False
df_expr = sc_get_obs_df(
    adata=adata, 
    keys= keys + [groupby], 
    use_raw=use_raw, 
    layer=layer
    )
df_melted = df_expr.melt(id_vars=groupby, var_name='gene', value_name='expression')

print(df_melted.head())


import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def stacked_violin(df, row_var, col_var, value_var, 
                   only_boxplot=False, 
                   show_box=True,      
                   swap_axes=False, 
                   violin_color_by= "row",
                   palette="Set2",
                   bg_mode="row",      # "row", "column", 或 None
                   bg_alpha=0.5,       
                   aspect=3, height=1.5, fs=11, lw=0.8, pad=5, hspace=0,
                   show_internal_spines=True):
    
    # 1. 确定变量映射
    actual_row = col_var if swap_axes else row_var
    actual_x = row_var if swap_axes else col_var

    # 2. 准备颜色和类别
    unique_rows = df[actual_row].unique()
    unique_x = df[actual_x].unique()
    num_rows = len(unique_rows)
    num_cols = len(unique_x)
    
    row_colors = sns.color_palette(palette, n_colors=num_rows)
    x_colors = sns.color_palette(palette, n_colors=num_cols)

    # 3. 初始化 FacetGrid
    hue_col = actual_row if violin_color_by == "row" else actual_x
    g = sns.FacetGrid(df, row=actual_row, hue=hue_col, 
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


# --- Usage Examples ---
# 1. Show only Boxplots:
# stacked_violin(df_melted, 'gene', 'clusters', 'expression', only_boxplot=True)
# plt.show()

# # 2. Show Violins with internal boxes:
# stacked_violin(df_melted, 'gene', 'clusters', 'expression', only_boxplot=False, show_box=True)
# plt.show()
# # 3. Show pure Violins (no boxes):
# stacked_violin(df_melted, 'gene', 'clusters', 'expression', only_boxplot=False, show_box=False)
# plt.show()

stacked_violin(df_melted, 'gene', 'clusters', 'expression',
    violin_color_by = "column", only_boxplot=True, show_box=False,swap_axes=False,bg_mode="column")
plt.show()

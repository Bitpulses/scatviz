"""Test script for stacked_violin with pancreas data (show=True)"""
import sys
sys.path.insert(0, './src')

import scanpy as sc
import matplotlib.pyplot as plt
import pandas as pd

print("="*60)
print("Loading pancreas_day15.h5ad data...")
print("="*60)
# adata = sc.read_h5ad(r'pancreas_day15.h5ad')
# print(adata.obs.head())


# # 定义感兴趣的基因
# keys = ['Gcg', 'Malat1', 'Pyy', "Iapp", "Bex2", "Krt7", "Cryba2"] # 删除了重复的基因名
# adata = adata[:, keys].copy()

# # 数据预处理
# sc.pp.normalize_total(adata, target_sum=1e4)
# sc.pp.log1p(adata)
# adata.layers["log1p"] = adata.X.copy()

# adata.write(r'D:\MyCode\Python\pysckit\PyScKit\src\pysckit\datasets\pancreas_day15_sub.h5ad')

adata = sc.read(r'D:\MyCode\Python\pysckit\PyScKit\src\pysckit\datasets\pancreas_day15_sub.h5ad')

# --- 修改核心部分：构建符合 stacked_violin 输入的 DataFrame ---

# 1. 将稀疏矩阵转换为密集数组
matrix_data = adata.layers['log1p']
if hasattr(matrix_data, 'toarray'):
    matrix_data = matrix_data.toarray()

# 2. 创建基因表达矩阵的 DataFrame
df_expr = pd.DataFrame(
    matrix_data, 
    index=adata.obs_names, 
    columns=adata.var_names
)

# 3. 将细胞的分类信息（例如 'clusters' 或 'cell_type'）加入到 DataFrame 中
# 请确保 adata.obs 中确实存在 'clusters' 这个键，如果不是请替换为正确的列名
group_key = 'clusters' 
df_expr[group_key] = adata.obs[group_key].values

# 4. 将宽表转换为长表 (Melt)，以匹配之前定义的函数输入
df_melted = df_expr.melt(
    id_vars=group_key, 
    var_name='gene', 
    value_name='expression'
)

print(df_melted.head())

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# def stacked_violin(df, row_var, col_var, value_var, 
#                    only_boxplot=False, # New boolean parameter
#                    show_box=True,      # Only active if only_boxplot is False
#                    swap_axes=False, 
#                    aspect=3, height=1.5, fs=11, lw=0.8, pad=5, hspace=0,
#                    show_internal_spines=True):
#     """
#     Stacked Matrix Plot:
#     - only_boxplot=True: Plots a full boxplot matrix.
#     - only_boxplot=False: Plots violins (optionally with internal boxes).
#     """
    
#     # 1. Determine Row and Column variables
#     actual_row = col_var if swap_axes else row_var
#     actual_x = row_var if swap_axes else col_var

#     # 2. Initialize FacetGrid
#     g = sns.FacetGrid(df, row=actual_row, hue=actual_x, aspect=aspect, height=height, sharey=False)
#     x_order = df[actual_x].unique()

#     # 3. Core Plotting Logic
#     if only_boxplot:
#         # MODE 1: Full Boxplot Matrix (Colored by hue)
#         g.map(sns.boxplot, actual_x, value_var, order=x_order, 
#               width=0.6, showfliers=False, linewidth=lw)
#     else:
#         # MODE 2: Violin Plot Matrix
#         g.map(sns.violinplot, actual_x, value_var, order=x_order, cut=0, inner=None, width=0.8)
        
#         # Optional: Overlay the mini black-and-white box
#         if show_box:
#             g.map(sns.boxplot, actual_x, value_var, order=x_order,
#                   width=0.15, showfliers=False, color="white",
#                   boxprops={'edgecolor': 'black', 'facecolor': 'white', 'linewidth': lw},
#                   whiskerprops={'color': 'black', 'linewidth': lw},
#                   capprops={'color': 'black', 'linewidth': lw},
#                   medianprops={'color': 'black', 'linewidth': lw})

#     # 4. Styling and Spine Customization
#     g.set_titles("")
#     g.set_axis_labels("", "")
#     row_names = df[actual_row].unique()
#     num_rows = len(row_names)

#     for i, ax in enumerate(g.axes.flat):
#         # --- Borders (Spines) ---
#         ax.spines['left'].set_visible(True)
#         ax.spines['right'].set_visible(True)
#         if not show_internal_spines:
#             ax.spines['top'].set_visible(True if i == 0 else False)
#             ax.spines['bottom'].set_visible(True if i == num_rows - 1 else False)
#         else:
#             ax.spines['top'].set_visible(True)
#             ax.spines['bottom'].set_visible(True)
        
#         for spine in ax.spines.values():
#             if spine.get_visible():
#                 spine.set_linewidth(lw)
#                 spine.set_edgecolor('black')

#         # --- Y-Axis Align to 0 ---
#         y_min, y_max = ax.get_ylim()
#         ax.set_ylim(y_min, y_max) 
        
#         # --- Right Side Numerical Ticks ---
#         ax.yaxis.tick_right()
#         ax.tick_params(axis='y', which='major', labelright=True, labelleft=False, 
#                        right=True, width=lw, length=4, labelsize=fs-2)

#         # --- Left Side Measurement Titles ---
#         ax.set_ylabel(row_names[i], rotation=0, ha='right', va='center', 
#                       fontweight='normal', fontsize=fs, labelpad=pad)
        
#         # Left indicator tick
#         y_mid = y_max / 2
#         ax.set_yticks([y_mid], minor=True)
#         ax.tick_params(axis='y', which='minor', left=True, right=False, width=lw, length=4)

#         # --- Bottom X-Axis Labels (Rotated) ---
#         if i == num_rows - 1:
#             ax.tick_params(axis='x', labelbottom=True, bottom=True, width=lw, length=4, labelsize=fs, pad=pad)
#             plt.setp(ax.get_xticklabels(), rotation=90, ha='center', va='top')
#         else:
#             ax.tick_params(axis='x', labelbottom=False, bottom=False)

#     # 5. Layout Locking
#     plt.subplots_adjust(left=0.25, right=0.85, hspace=hspace, bottom=0.25, top=0.95)
#     return g


import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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
                   bg_alpha=0.1,       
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

stacked_violin(df_melted, 'gene', 'clusters', 'expression', violin_color_by = "column", only_boxplot=False, show_box=False,swap_axes=False,bg_mode="row")
plt.show()

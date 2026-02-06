import pandas as pd
import numpy as np
import scanpy as sc
from PyComplexHeatmap import *
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.collections import QuadMesh
from matplotlib.legend import Legend

# ========== 1. 准备基因列表 ==========
top_markers = (markers[markers['pvals_adj'] < 0.05]
    .groupby('group')
    .apply(lambda x: x.nlargest(10, 'logfoldchanges'))
    .reset_index(drop=True)
    .drop_duplicates('names'))

gene_list = top_markers['names'].unique().tolist()
print(f"共 {len(gene_list)} 个基因")

# ========== 2. 准备表达矩阵 ==========
sort_idx = adata.obs.sort_values('clusters').index

adata_plot = adata[sort_idx, gene_list].copy()

adata_plot.obs['clusters'] = pd.Categorical(
    adata_plot.obs['clusters'], 
    categories=CELL_TYPE_ORDER, 
    ordered=True
)


X = adata_plot.X.toarray() if hasattr(adata_plot.X, 'toarray') else adata_plot.X

expr_df = pd.DataFrame(X, index=adata_plot.obs_names, columns=gene_list).T

# ========== 3. 颜色配置 ==========
def make_color_dict(categories, cmap_name='tab20'):
    n = len(categories)
    colors = cm.get_cmap(cmap_name)(np.linspace(0, 1, n))
    return dict(zip(categories, colors))

clusters = adata.obs['clusters']
color_dict = make_color_dict(clusters.unique(), 'tab20')

gene_to_group = dict(zip(top_markers['names'], top_markers['group']))
gene_groups = pd.Series([gene_to_group[g] for g in gene_list], index=gene_list)
group_colors = make_color_dict(gene_groups.unique(), 'Set3')

# ========== 4. 注释配置 ==========
# 【关键】只给分类数据（cluster, Group）加 legend_kws，连续数据不加任何边框参数
legend_kws = {'frameon': False}

col_ha = HeatmapAnnotation(
    # 分类数据：使用 legend_kws 控制图例边框
    cluster=anno_simple(clusters, colors=color_dict, add_text=False, legend_kws=legend_kws),
    # 连续数据：完全不传 legend_kws，避免 Colorbar 报错
    S_score=anno_simple(adata.obs['S_score'], height=4, cmap='RdYlBu_r', label='S_score'),
    G2M_score=anno_simple(adata.obs['G2M_score'], height=4, cmap='RdYlBu_r', label='G2M_score'),
    verbose=0)

annotation_width = gene_groups.astype(str).str.len().max() * 2

left_ha = HeatmapAnnotation(
    Group=anno_simple(
        gene_groups,
        height=annotation_width,
        colors=group_colors,
        add_text=True,
        legend=True,
        text_kws={'fontsize': 8, 'rotation': 0, 
                 'verticalalignment': 'center', 'horizontalalignment': 'left'},
        legend_kws=legend_kws),
    axis=0,
    show_label=False,
    label_kws={'fontsize': 0},
    verbose=0)

# ========== 5. 绘制热图 ==========
plt.figure(figsize=(8, 10))

cm = ClusterMapPlotter(
    data=expr_df,
    row_cluster=False,
    col_cluster=False,
    top_annotation=col_ha,
    right_annotation=left_ha,
    row_split=gene_groups,
    col_split=clusters,
    row_split_gap=1,
    col_split_gap=1,
    vmin=-2, vmax=2, center=0, cmap='RdBu_r',
    show_rownames=True, row_names_side='left',
    label="Scaled Expr",
    verbose=0)

# ========== 6. 美化边框 ==========
fig = plt.gcf()

# 处理分类数据的 Legend 边框（跳过 Colorbar）
for ax in fig.axes:
    legends = [lgd for lgd in ([ax.get_legend()] + list(ax.get_children())) 
               if isinstance(lgd, Legend)]
    
    for lgd in legends:
        lgd.set_frame_on(False)
        for h in lgd.legend_handles:
            h = h[0] if isinstance(h, list) else h
            if hasattr(h, 'set_edgecolor'):
                h.set(edgecolor='black', linewidth=1.2, alpha=1)

# # 手动给 Colorbar 加边框（如果存在）
# for ax in fig.axes:
#     # 查找 Colorbar 对象
#     for child in ax.get_children():
#         if hasattr(child, 'colorbar') and child.colorbar:
#             cbar = child.colorbar
#             # 给 colorbar 的 outline 加边框
#             if hasattr(cbar, 'outline'):
#                 cbar.outline.set_edgecolor('black')
#                 cbar.outline.set_linewidth(1)

# 处理主热图边框
for ax in fig.axes:
    if any(isinstance(c, QuadMesh) for c in ax.collections):
        for spine in ax.spines.values():
            spine.update({'visible': True, 'edgecolor': 'black', 
                         'linewidth': 1, 'zorder': 100, 'capstyle': 'projecting'})

plt.tight_layout()
plt.show()

import pandas as pd
import numpy as np
import scanpy as sc
from PyComplexHeatmap import *
import matplotlib.pyplot as plt

### markers.head()
# 	group	names	scores	logfoldchanges	pvals	pvals_adj	pct_nz_group	pct_nz_reference
# 0	Ductal	Cldn3	39.846851	10.147877	0.0	0.0	0.991266	0.471223
# 1	Ductal	Dbi	39.586491	13.528131	0.0	0.0	0.998908	0.555036
# 2	Ductal	Spp1	39.285488	79.836403	0.0	0.0	1.000000	0.371942
# 3	Ductal	Krt18	39.166508	17.583662	0.0	0.0	1.000000	0.851799
# 4	Ductal	Anxa2	39.063705	7.364272	0.0	0.0	0.967249	0.168705

# ========== 1. 准备基因列表 ==========
top_markers = markers[markers['pvals_adj'] < 0.05] \
    .groupby('group') \
    .apply(lambda x: x.nlargest(10, 'logfoldchanges')) \
    .reset_index(drop=True)


gene_list = top_markers['names'].drop_duplicates().tolist()
print(f"共 {len(gene_list)} 个基因")

# ========== 2. 准备表达矩阵 ==========
adata_plot = adata[:, gene_list].copy()

expr_df = pd.DataFrame(
    adata_plot.X.toarray() if hasattr(adata_plot.X, 'toarray') else adata_plot.X,
    index=adata_plot.obs_names,
    columns=gene_list
).T


# 获取唯一的 cluster 值
cluster_unique = adata.obs['clusters'].unique()
n_clusters = len(cluster_unique)

# 生成颜色或使用预定义调色板
colors = plt.cm.tab20(np.linspace(0, 1, n_clusters))
color_dict = dict(zip(cluster_unique, colors))

col_ha = HeatmapAnnotation(
    cluster=anno_simple(
        adata.obs['clusters'], 
        colors=color_dict,  # 指定颜色字典
        add_text=False
    ),
    S_score=anno_simple(
    adata.obs['S_score'], 
    height=4,
    cmap='RdYlBu_r',     # 红-黄-蓝，适合 diverging 数据
    label='S_score'
    ),
    G2M_score=anno_simple(
    adata.obs['G2M_score'], 
    height=4,
    cmap='RdYlBu_r',     # 红-黄-蓝，适合 diverging 数据
    label='G2M_score'
    ),
    verbose=0
)


# ========== 4. 行注释（左侧）- 修复版本 ==========
gene_to_group = dict(zip(top_markers['names'], top_markers['group']))
gene_groups_series = pd.Series(
    [gene_to_group[g] for g in gene_list], 
    index=gene_list
)

unique_groups = gene_groups_series.unique()
colors_dict2 = dict(zip(unique_groups, plt.cm.Set3(np.linspace(0, 1, len(unique_groups)))))

# 【关键修复】anno_simple 不要加 axis=0！只给 HeatmapAnnotation 加
left_ha = HeatmapAnnotation(
    Group=anno_simple(
        gene_groups_series,
        colors=colors_dict2,      # 分组颜色
        add_text=True,            # 显示文字
        text_kws={'fontsize': 8}  # 字体大小
    ),
    axis=0,  # ✅ axis 只在这里
    label_kws={
        "rotation":90, 
        "verticalalignment":'center'
    },
    verbose=0
)

plt.figure(figsize=(6, 8))

cm = ClusterMapPlotter(
    data=expr_df, 
    top_annotation=col_ha,
    left_annotation=left_ha,
    vmin=-2, vmax=2, center=0,cmap='RdBu_r',
    show_rownames=True,row_names_side='left',
    label="Scaled Expr"
)
plt.savefig("complexheatmap.pdf",bbox_inches='tight')
plt.show()



#####################################modify##############################
import pandas as pd
import numpy as np
import scanpy as sc
from PyComplexHeatmap import *
import matplotlib.pyplot as plt

# ========== 1. 准备基因列表 ==========
top_markers = markers[markers['pvals_adj'] < 0.05] \
    .groupby('group') \
    .apply(lambda x: x.nlargest(10, 'logfoldchanges')) \
    .reset_index(drop=True) \
    .drop_duplicates(subset=['names'], keep='first')


gene_list = top_markers['names'].drop_duplicates().tolist()
print(f"共 {len(gene_list)} 个基因")

# ========== 2. 准备表达矩阵 ==========
adata_plot = adata[:, gene_list].copy()

expr_df = pd.DataFrame(
    adata_plot.X.toarray() if hasattr(adata_plot.X, 'toarray') else adata_plot.X,
    index=adata_plot.obs_names,
    columns=gene_list
).T


# 获取唯一的 cluster 值
cluster_unique = adata.obs['clusters'].unique()
n_clusters = len(cluster_unique)

# 生成颜色或使用预定义调色板
colors = plt.cm.tab20(np.linspace(0, 1, n_clusters))
color_dict = dict(zip(cluster_unique, colors))

col_ha = HeatmapAnnotation(
    cluster=anno_simple(
        adata.obs['clusters'], 
        colors=color_dict,  # 指定颜色字典
        add_text=False
    ),
    S_score=anno_simple(
    adata.obs['S_score'], 
    height=4,
    cmap='RdYlBu_r',     # 红-黄-蓝，适合 diverging 数据
    label='S_score'
    ),
    G2M_score=anno_simple(
    adata.obs['G2M_score'], 
    height=4,
    cmap='RdYlBu_r',     # 红-黄-蓝，适合 diverging 数据
    label='G2M_score'
    ),
    verbose=0
)


# ========== 4. 行注释（左侧）- 修复版本 ==========
gene_to_group = dict(zip(top_markers['names'], top_markers['group']))
gene_groups_series = pd.Series(
    [gene_to_group[g] for g in gene_list], 
    index=gene_list
)

unique_groups = gene_groups_series.unique()
colors_dict2 = dict(zip(unique_groups, plt.cm.Set3(np.linspace(0, 1, len(unique_groups)))))

# 1. 计算最长文字长度（字符数）
max_text_len = gene_groups_series.astype(str).str.len().max()

# 2. 估算宽度：fontsize=8 时每个字符约 0.11 inch，加 10% 边距
# 公式：字符数 × 单字符宽度 × 1.1
annotation_width = max_text_len * 2  # 可根据实际效果调整系数（0.1-0.15）

# 【关键修复】anno_simple 不要加 axis=0！只给 HeatmapAnnotation 加
left_ha = HeatmapAnnotation(
    Group=anno_simple(
        gene_groups_series,
        height = annotation_width,
        colors=colors_dict2,      # 分组颜色
        add_text=True,            # 显示文字
        text_kws={
            'fontsize': 8,
            'rotation': 0,             # 横向显示（水平）
            'verticalalignment': 'center',            # 垂直居中（在色块中间）
            'horizontalalignment': 'left'             # 水平居中（可选，让文字在色块水平中间）
        },
    ),
    axis=0,  #
    show_label=False,
    label_kws={
        "rotation":0,
        'fontsize': 0,
        "verticalalignment":'center'
    },
    verbose=0
)

plt.figure(figsize=(6, 8))

cm = ClusterMapPlotter(
    data=expr_df,
    row_cluster=False,
    top_annotation=col_ha,
    right_annotation=left_ha,
    row_split=gene_groups_series,
    vmin=-2, vmax=2, center=0,cmap='RdBu_r',
    show_rownames=True,row_names_side='left',
    label="Scaled Expr"
)
plt.savefig("complexheatmap.pdf",bbox_inches='tight')
plt.show()

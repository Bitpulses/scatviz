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

plt.figure(figsize=(6, 8))

cm = ClusterMapPlotter(
    data=expr_df, 
    top_annotation=col_ha,
    vmin=-2, vmax=2, center=0,cmap='RdBu_r',
    show_rownames=True,
    label="Scaled Expr"
)
plt.savefig("complexheatmap.pdf",bbox_inches='tight')
plt.show()

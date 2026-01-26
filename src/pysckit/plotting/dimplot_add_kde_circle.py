import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from adjustText import adjust_text

# 1. 设置
target_groups = ["Ductal", "Beta", "Alpha"]
colors = ["#FF6B6B", "#4ECDC4", "#45B7D1"]

# 2. 绘图
fig, ax = plt.subplots(figsize=(6, 3.8))
plt.subplots_adjust(left=0.08, right=0.6, top=0.9, bottom=0.12)

# 3. 正常绘图，不显示 legend
sc.pl.umap(adata, color="celltype", ax=ax, show=False, legend_loc=None)

annotation_on_data = True

texts = []
# 4. 添加轮廓
for group, color in zip(target_groups, colors):
    mask = adata.obs.celltype == group
    coords = adata[mask].obsm["X_umap"]
    
    if len(coords) > 0:
        sns.kdeplot(x=coords[:, 0], y=coords[:, 1], ax=ax,
                    bw_adjust= 2.5,
                   levels=[0.2], color=color,  linestyles="--",linewidths=2, alpha=0.8)
        
        if annotation_on_data:
            xc, yc = np.median(coords[:, 0]), np.median(coords[:, 1])
            texts.append(ax.text(xc, yc, group, fontsize=10, fontweight='bold',
                                 color='white', ha='center', va='center',
                                 bbox=dict(boxstyle='round,pad=0.3',
                                           facecolor=color, edgecolor='white', lw=2)))
            
            # # 一键避障：expand_points 让文字离散点稍远，arrowprops 可省略
            # adjust_text(texts, 
            #             x=adata.obsm["X_umap"][:,0], y=adata.obsm["X_umap"][:,1],
            #             expand_points=(1.5,1.5),
            #             arrowprops=dict(arrowstyle='-', lw=1.5, color='black'),
            #             #arrowprops=None
            #            )


# 5. 双 legend
C = adata.uns['celltype_colors']
cat = adata.obs['celltype'].cat.categories
h1 = [Line2D([], [], marker='o', ls='none', mfc=c, mew=1.5, mec='w', ms=12) for c in C]
ax.legend(h1, cat, title='Cell Type', loc='upper left', bbox_to_anchor=(1.02,1),
          frameon=False, handletextpad=.3).set_zorder(20)

h2 = [Line2D([], [], marker='o', ls='none', mfc='none', mew=1.5, mec=c, ms=12) for c in colors]
fig.legend(h2, groups, title='Annotation', loc='upper left', bbox_to_anchor=(.90,.90),
           frameon=False, handletextpad=0.3, labelspacing=.8)

# # 5. 创建 celltype legend - 使用 ax.legend 在 axes 内
# if 'celltype_colors' in adata.uns:
#     celltype_colors = adata.uns['celltype_colors']
#     celltype_categories = adata.obs['celltype'].cat.categories
    
#     # handles_celltype = [Patch(facecolor=c, edgecolor='none', label=l) 
#     #                     for c, l in zip(celltype_colors, celltype_categories)]
#     handles_celltype = [Line2D([0], [0], 
#                               linestyle='none',
#                               marker='o',
#                               markerfacecolor=c,      # ✅ 实心填充
#                               markeredgecolor='white', # 白边（可选）
#                               markeredgewidth=1.5,     # 边框宽度
#                               markersize=12,           # marker 大小
#                               label=l)                 # 标签
#                        for c, l in zip(celltype_colors, celltype_categories)]
    
    
#     # 第一个 legend：放在 axes 右侧外部（使用 ax.transAxes）
#     legend1 = ax.legend(handles_celltype, celltype_categories,
#                        title="Cell Type",
#                        loc='upper left',
#                        bbox_to_anchor=(1.02, 1.0),
#                        bbox_transform=ax.transAxes,
#                        frameon=False,
#                        fontsize=10, handletextpad=0.8, 
#                        title_fontsize=11)
    
#     # 关键：保存第一个 legend，防止被覆盖
#     ax.add_artist(legend1)

    

# # 6. 创建 annotation legend - 使用 fig.legend 完全独立
# handles_annotation = [Line2D([0], [0], linestyle='none', marker='o',
#                   markerfacecolor='none', markeredgecolor=c,
#                   markersize=12, markeredgewidth=1.5)
#            for c in colors]

# # 关键：使用 fig.legend 而不是 Legend 类，更容易定位
# legend2 = fig.legend(handles_annotation, target_groups,
#                     title="Annotation",
#                     loc='upper left',
#                     bbox_to_anchor=(0.90, 0.90),  # 图形坐标
#                     frameon=False,
#                     fontsize=10,
#                     title_fontsize=11,
#                     handletextpad=1.2,
#                     labelspacing=0.8)

plt.savefig("celltype_umap_annotation_basal_sec_cilia.pdf", bbox_inches='tight')
plt.show()

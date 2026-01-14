import matplotlib.pyplot as plt
import scanpy as sc
from matplotlib.ticker import FixedLocator
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PolyCollection

keys = ['Gcg', 'Malat1', 'Pyy', "Iapp", "Bex2", "Krt7", "Cryba2","Malat1","Cryba2"]
n_key = len(keys)
ncols = 3
nrows = (n_key + ncols - 1) // ncols 

fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), layout='constrained')
axes = axes.flatten()

# 生成调色板
if 'clusters_colors' not in adata.uns:
    _ = sc.pl.umap(adata, color='clusters', show=False)
    plt.close()
cluster_colors = adata.uns['clusters_colors']

for g, ax in zip(keys, axes):
    sc.pl.violin(adata, keys=g, jitter=0.25, groupby='clusters', ax=ax, show=False)
    ax.set_title(g)
    ax.set_ylabel('Expression Levels', fontsize=14)
    ax.set_xlabel('')
    ax.grid(False)
    ax.tick_params(bottom=True, left=True)

    # ---------- 无缝渐变背景 ----------
    order = adata.obs['clusters'].cat.categories
    pos   = np.arange(len(order))
    x_centers = pos
    # 离散颜色节点
    cmap_data = [(i / (len(order) - 1), cluster_colors[i]) for i in range(len(order))]
    cmap = LinearSegmentedColormap.from_list('cluster_cmap', cmap_data, N=256)

    # 一次性渐变矩形：x±0.5 覆盖整格
    y_min, y_max = ax.get_ylim()
    rects = [[[x - 0.5, y_min], [x + 0.5, y_min],
              [x + 0.5, y_max], [x - 0.5, y_max]] for x in x_centers]
    grad = PolyCollection(rects, cmap=cmap, alpha=0.4, linewidth=0, zorder=0)
    grad.set_array(x_centers)
    ax.add_collection(grad)

    # 旋转标签
    locs = ax.get_xticks()
    labs = ax.get_xticklabels()
    ax.xaxis.set_major_locator(FixedLocator(locs))
    ax.set_xticklabels(labs, rotation=45, ha='right', va='top', rotation_mode='anchor')
    
    for spine in ax.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(1.2)

# 删除多余子图
for j in range(n_key, len(axes)):
    fig.delaxes(axes[j])

plt.savefig("mutiple_gene_violinplot.pdf", bbox_inches='tight')
plt.show()

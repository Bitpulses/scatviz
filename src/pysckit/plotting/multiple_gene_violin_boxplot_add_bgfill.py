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
    # 获取当前基因的表达数据，按簇分组
    grouped_data = [adata[adata.obs['clusters'] == cluster, g].X.toarray().flatten() for cluster in adata.obs['clusters'].cat.categories]
    
    # 1. 绘制小提琴图
    sc.pl.violin(adata, keys=g, stripplot=False, jitter=0.25, groupby='clusters', ax=ax, show=False)
    ax.set_title(g)
    ax.set_ylabel('Expression Levels', fontsize=14)
    ax.set_xlabel('')
    ax.grid(False)
    ax.tick_params(bottom=True, left=True)

    # 2. **重要**: 在添加任何其他元素前，保存 scanpy 设置的原始 X 轴标签和刻度
    original_xtick_labels = [label.get_text() for label in ax.get_xticklabels()] # 获取原始标签文本
    original_xtick_locs = ax.get_xticks() # 获取原始刻度位置

    # 3. 添加箱线图 (使用数值位置对齐，但这会影响内部刻度状态)
    positions = list(range(len(adata.obs['clusters'].cat.categories)))
    
    box_plot_parts = ax.boxplot(
        grouped_data,
        positions=positions,
        widths=0.1,
        patch_artist=True,
        boxprops=dict(edgecolor='black'),
        whiskerprops=dict(color='black'),
        capprops=dict(color='black'),
        flierprops=dict(color='black', markersize=1),#定义异常值的颜色和大小
        # 设置中位数线条的颜色为纯黑色或纯白色
        medianprops=dict(color='white', linewidth=2)  # 或者使用 'white' 作为颜色值
    )
        
    # 为箱线图的箱体着色
    for patch, color in zip(box_plot_parts['boxes'], cluster_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    unified_color = "black"
    for patch in box_plot_parts['boxes']:
        patch.set_facecolor(unified_color)
        patch.set_alpha(0.7)  # 设置透明度

    # 4. 添加无缝渐变背景
    order = adata.obs['clusters'].cat.categories
    pos   = np.arange(len(order))
    x_centers = pos
    cmap_data = [(i / (len(order) - 1), cluster_colors[i]) for i in range(len(order))]
    cmap = LinearSegmentedColormap.from_list('cluster_cmap', cmap_data, N=256)
    y_min, y_max = ax.get_ylim()
    rects = [[[x - 0.5, y_min], [x + 0.5, y_min],
              [x + 0.5, y_max], [x - 0.5, y_max]] for x in x_centers]
    grad = PolyCollection(rects, cmap=cmap, alpha=0.15, linewidth=0, zorder=0)
    grad.set_array(x_centers)
    ax.add_collection(grad)

    # 5. **关键**: 重新应用原始的 X 轴刻度和标签
    ax.set_xticks(original_xtick_locs) # 设置回原始刻度位置
    ax.set_xticklabels(original_xtick_labels, rotation=45, ha='right', va='top', rotation_mode='anchor') # 设置回原始标签文本和格式

    # 6. 设置边框颜色
    for spine in ax.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(1.2)

# 删除多余子图
for j in range(n_key, len(axes)):
    fig.delaxes(axes[j])

plt.savefig("mutiple_gene_violinplot_with_boxplot.pdf", bbox_inches='tight')
plt.show()

# -*- coding: utf-8 -*-
"""
Multi-gene violin plots with dynamic statistical annotations
修正版：确保注释不与顶部边框重叠，同时保持代码简洁
"""
import matplotlib.pyplot as plt
import scanpy as sc
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

# ------------------------------------------------
# 参数配置
keys = ['Gcg', 'Malat1', 'Pyy', "Iapp", "Bex2", "Krt7", "Cryba2","Malat1","Cryba2"]
COMPARE_PAIRS = [('Beta', 'Alpha'), ('Alpha', 'Delta')]
ALPHA = 0.05
TOP_PADDING = 0.15  # 顶部预留空间比例（增大这个值确保不与边框重叠）
# ------------------------------------------------

n_key = len(keys)
ncols = 3
nrows = (n_key + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), layout='constrained')
axes = axes.flatten()

# 获取集群颜色
if 'clusters_colors' not in adata.uns:
    sc.pl.umap(adata, color='clusters', show=False)
    plt.close()
cluster_colors = adata.uns['clusters_colors']
cluster_order = adata.obs['clusters'].cat.categories.tolist()

def add_stats(ax, data, cluster_order, pairs, y_min, y_max):
    """添加统计注释，确保不与小提琴图和顶部边框重叠"""
    y_range = y_max - y_min
    
    # 计算每个集群的最大值（99%分位数）
    max_vals = {}
    for cl in cluster_order:
        vals = data[cl]
        if len(vals) > 0 and np.sum(vals != 0) > 0:
            # 仅考虑非零值的99%分位数，避免零值影响
            nonzero_vals = vals[vals != 0]
            max_vals[cl] = np.percentile(nonzero_vals, 95) if len(nonzero_vals) > 0 else 0
        else:
            max_vals[cl] = 0
    
    # 计算所有比较对需要的最高位置
    max_needed_y = y_min
    stats_to_add = []
    
    for cl1, cl2 in pairs:
        if cl1 not in cluster_order or cl2 not in cluster_order:
            continue
            
        pos1 = cluster_order.index(cl1)
        pos2 = cluster_order.index(cl2)
        
        # 确保pos1 < pos2
        if pos1 > pos2:
            pos1, pos2 = pos2, pos1
            cl1, cl2 = cl2, cl1
            
        # 计算基础高度
        base_height = max(max_vals[cl1], max_vals[cl2])
        
        # 执行统计检验
        x1 = data[cl1]
        x2 = data[cl2]
        if len(x1) >= 3 and len(x2) >= 3 and (np.sum(x1 != 0) >= 3 or np.sum(x2 != 0) >= 3):
            _, p = stats.mannwhitneyu(x1, x2, alternative='two-sided')
            star = '****' if p < 1e-4 else '***' if p < 1e-3 else '**' if p < 0.01 else '*' if p < ALPHA else 'ns'
        else:
            star = 'ns'
        
        stats_to_add.append((base_height, pos1, pos2, star))
        max_needed_y = max(max_needed_y, base_height)
    
    # 计算顶部安全线（确保不与spines重叠）
    top_safe_line = y_max - TOP_PADDING * y_range
    
    # 如果需要，扩展y轴
    if max_needed_y + 0.2 * y_range > top_safe_line:
        new_y_max = max_needed_y + 0.3 * y_range
        ax.set_ylim(y_min, new_y_max)
        y_max = new_y_max
        y_range = y_max - y_min
        top_safe_line = y_max - TOP_PADDING * y_range
    
    # 添加统计注释
    current_y = max_needed_y + 0.08 * y_range
    for base_height, pos1, pos2, star in sorted(stats_to_add):
        # 确保注释在顶部安全线下方
        if current_y > top_safe_line:
            current_y = top_safe_line
        
        # 绘制统计线
        line_height = 0.02 * y_range
        ax.plot([pos1, pos1, pos2, pos2], 
                [current_y, current_y + line_height, current_y + line_height, current_y],
                color='black', lw=0.8, zorder=10)
        ax.text((pos1 + pos2) / 2, current_y + line_height * 1.3, star,
                ha='center', va='bottom', fontsize=9, zorder=11)
        
        # 为下一组注释增加垂直间距
        current_y += line_height * 2.5 + 0.03 * y_range

for g, ax in zip(keys, axes):
    # 1. 绘制小提琴图
    sc.pl.violin(adata, keys=g, groupby='clusters', stripplot=False,
                 jitter=0.25, ax=ax, show=False)
    ax.set_title(g, pad=10)
    ax.set_ylabel('Expression')
    ax.set_xlabel('')
    ax.grid(False)
    ax.tick_params(bottom=True, left=True)
    
    # 2. 获取初始Y轴范围
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    
    # 3. 添加箱线图
    grouped = {cl: adata[adata.obs['clusters'] == cl, g].X.toarray().flatten() 
               for cl in cluster_order}
    bp = ax.boxplot([grouped[cl] for cl in cluster_order], positions=range(len(cluster_order)),
                    widths=0.1, patch_artist=True,
                    boxprops=dict(edgecolor='black'),
                    flierprops=dict(color='black', markersize=0.5),#定义异常值的颜色和大小
                    medianprops=dict(color='white', linewidth=1.5))
    
    for patch, col in zip(bp['boxes'], cluster_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    
    # 4. 添加统计注释（在设置渐变背景前，避免被覆盖）
    add_stats(ax, grouped, cluster_order, COMPARE_PAIRS, y_min, y_max)
    
    # 5. 重新获取Y轴范围（可能已被统计注释函数调整）
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    
    # # 6. 渐变背景
    # for i, cl in enumerate(cluster_order):
    #     ax.axvspan(i-0.4, i+0.4, ymin=0, ymax=1, color=cluster_colors[i], alpha=0.08, zorder=0)
    # ---------- 3. 渐变背景 ----------
    y_min, y_max = ax.get_ylim()
    x_centers = np.arange(len(cluster_order))
    rects = [[[x - 0.5, y_min], [x + 0.5, y_min],
              [x + 0.5, y_max], [x - 0.5, y_max]] for x in x_centers]
    cmap_data = [(i / (len(cluster_order) - 1), cluster_colors[i])
                 for i in range(len(cluster_order))]
    cmap = LinearSegmentedColormap.from_list('cl_cmap', cmap_data, N=256)
    grad = PolyCollection(rects, cmap=cmap, alpha=0.15, linewidth=0, zorder=0)
    grad.set_array(x_centers)
    ax.add_collection(grad)
    
    # 7. 设置x轴标签
    ax.set_xticks(range(len(cluster_order)))
    ax.set_xticklabels(cluster_order, rotation=45, ha='right')
    
    # 8. 高亮边框
    for spine in ax.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(1.0)

# 删除多余子图
for j in range(n_key, len(axes)):
    fig.delaxes(axes[j])

plt.savefig('fixed_violin_plots.pdf', bbox_inches='tight')
plt.savefig('fixed_violin_plots.png', dpi=300, bbox_inches='tight')
plt.show()

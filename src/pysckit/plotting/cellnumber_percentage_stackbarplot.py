import matplotlib.pyplot as plt
import numpy as np

groupby=['groups','clusters']
df = adata.obs.value_counts(groupby).reset_index(name='count')

pivot_df = df.pivot(index='groups', columns='clusters', values='count').fillna(0)
percent_df = pivot_df.div(pivot_df.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(8, 8))

# 绘制堆叠条形图并添加标签
bottom = np.zeros(len(percent_df))

# 生成UMAP颜色映射（若未计算）
if 'clusters_colors' in adata.uns:
    colors = ListedColormap(adata.uns['clusters_colors'])
else:
    colors = plt.cm.get_cmap(name='tab20',lut=len(percent_df.columns)) # 预定义的颜色



# 自定义颜色
# colors = [
#     '#FF0000',  # 红色 (Red)
#     '#00FF00',  # 绿色 (Green) 
#     '#0000FF',  # 蓝色 (Blue)
#     '#FFFF00',  # 黄色 (Yellow)
#     '#FF00FF',  # 品红色 (Magenta)
#     '#00FFFF',  # 青色 (Cyan)
#     '#FFA500',  # 橙色 (Orange)
#     '#800080'   # 紫色 (Purple)
# ]

# colors = ListedColormap(colors)
# colors


for i, (cluster, percent) in enumerate(percent_df.items()):
    bars = ax.bar(percent_df.index, percent, bottom=bottom, label=cluster, color=colors(i), edgecolor='black')
    
    # 添加百分比标签
    for idx, (x, h, b) in enumerate(zip(range(len(percent_df)), percent, bottom)):
        if h > 2:  # 只显示大于2%的标签
            ax.text(x, b + h/2, f'{h:.1f}%', ha='center', va='center', color='white', fontsize=8,
                    path_effects=[plt.matplotlib.patheffects.withStroke(linewidth=0.5, foreground='black' if text_color == 'white' else 'white', alpha=1)]) # color的颜色可以通过参数控制，如果是white，balck则显示对应颜色，如果是auto则根据背景色自动调整颜色
            
    
    bottom += percent

# 设置所有边界线的粗细为 1.5
for spine in ax.spines.values():
    spine.set_linewidth(1.5)

ax.tick_params(
    axis='both',           # 'x', 'y', 或 'both'
    which='major',  # 'major', 'minor', 或 'both'
    width = 1.5,
    labelsize=14,          # 字体大小
    labelcolor='black'  # 字体颜色
)
ax.set_title('Clusters Distribution by Groups', fontsize=14)
ax.set_ylabel('Percentage (%)', fontsize = 14)

ax.legend(title='',frameon=False, bbox_to_anchor=(1.05, 0.5), loc='center left',fontsize =12,handlelength=1.5,handleheight=1.5)
ax.set_ylim(-1, 101)
#ax.yaxis.grid(True, linestyle='--', alpha=0.7)
plt.xticks(rotation=45, ha='right',rotation_mode='anchor' )
plt.tight_layout()
plt.savefig('celltype_cellnumber_stack_barplot.pdf')
plt.show()

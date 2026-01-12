import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

celltype_counts = adata.obs['clusters'].value_counts().sort_index()

# 生成UMAP颜色映射（若未计算）
if 'clusters_colors' in adata.uns:
    colors = ListedColormap(adata.uns['clusters_colors'])
else:
    colors = plt.cm.get_cmap(name='tab20',lut=len(percent_df.columns)) # 预定义的颜色



# 绘制条形图
plt.figure(figsize=(4, 4))
bars = plt.bar(
    x=celltype_counts.index.astype(str),
    height=celltype_counts.values,
    color=adata.uns['clusters_colors'],
    edgecolor='black', linewidth=0.5
)
plt.xlabel('Cell Type')
plt.ylabel('Cell Count')
plt.ylim(0, round(max(celltype_counts) + 0.1*max(celltype_counts)))

plt.title(f"Total Cell Number (N = {sum(celltype_counts)})")

plt.xticks(rotation=45,ha='right',rotation_mode='anchor')

# 添加数值标签
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height, int(height),fontsize=10,
             ha='center', va='bottom')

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
plt.tight_layout()
plt.grid(False)
plt.savefig('celltype_cellnumber_barplot.pdf')
plt.show()

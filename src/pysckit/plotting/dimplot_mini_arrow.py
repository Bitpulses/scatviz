import scanpy as sc
import matplotlib.pyplot as plt

adata = sc.read("./pancreas_day15.h5ad")

width = 5
height = 4

fig, ax = plt.subplots(figsize=(width, height))

basis = 'X_umap'
fontsize =10

sc.pl.umap(adata, color="clusters", add_outline=False, frameon=True, show=False, ax=ax)


embedding = adata.obsm[basis]
x_min, x_max = embedding[:, 0].min(), embedding[:, 0].max()
y_min, y_max = embedding[:, 1].min(), embedding[:, 1].max()

print(x_min, x_max, y_min, y_max)


ax.axis('on')
ax.set_xticks([])
ax.set_yticks([])
ax.spines['left'].set_visible(True)
ax.spines['bottom'].set_visible(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)


x_length = x_max - x_min
y_length = y_max - y_min

ax.spines['bottom'].set_bounds(x_min + (x_min*0.2), x_min + x_length*0.2)
ax.spines['left'].set_bounds(y_min + (y_min*0.2), y_min + y_length*0.2)

ax.set_xlabel(f'{basis}1',loc='left',fontsize=fontsize,labelpad=10)
ax.set_ylabel(f'{basis}2',loc='bottom',fontsize=fontsize,labelpad=10)

# 设置X轴标签位置 (x, y) - 归一化坐标 (0-1)
ax.xaxis.set_label_coords(0.02, -0.02)  # x=5%从左, y=8%在轴线下方

# 设置Y轴标签位置 (x, y) - 归一化坐标 (0-1)
ax.yaxis.set_label_coords(-0.02, 0.02)  # x=8%在轴线左侧, y=5%从下

#ax.set_box_aspect(height/width)
#ax.set_box_aspect(1)
line_width = 1.2  # 设置线宽
ax.spines['left'].set_linewidth(line_width)
ax.spines['bottom'].set_linewidth(line_width)

plt.tight_layout()
plt.show()

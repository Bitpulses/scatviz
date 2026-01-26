import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# 1. 计数 -----------------------------------------------------------------
df = (adata.obs
        .groupby(['celltype', 'groups'])
        .size()
        .unstack(fill_value=0))          # 行索引 celltype，列索引 batch

celltypes = df.index.to_numpy()
batches   = df.columns.to_numpy()
counts    = df.to_numpy()                # shape (n_celltype, n_batch)

# 2. 坐标系 ---------------------------------------------------------------
n_ct  = len(celltypes)
n_bat = len(batches)
width = 0.8                               # 每组总宽
w_bin = width / n_bat                     # 单根柱子宽
x0 = np.arange(n_ct)                      # 每组中心坐标

# 颜色循环
colors = cm.tab20(np.linspace(0, 1, n_bat))

# 3. 画图 -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 4))
for i, bat in enumerate(batches):
    ax.bar(x0 + (i - n_bat/2 + 0.5) * w_bin,   # 每根柱子偏移
           counts[:, i],
           width=w_bin,
           label=bat,
           color=colors[i],
           edgecolor='k',
           linewidth=.5)
    ax.legend(title='Group',frameon=False, bbox_to_anchor=(1.0, 0.5), loc='center left',fontsize =12,handlelength=1.2,handleheight=1.2)

# 坐标轴装饰
ax.set_xticks(x0)
ax.set_xticklabels(celltypes, rotation=45, rotation_mode='anchor',ha='right')
ax.set_xlabel('cell type')
ax.set_ylabel('cell count')     # 可选，去掉右边框
plt.tight_layout()
plt.show()

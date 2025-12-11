import numpy as np
import matplotlib.pyplot as plt
from anndata import AnnData
from matplotlib.colors import ListedColormap

# 假设 adata 是已经被加载的 AnnData 对象，并且包含 'cell_type' 信息
basis = "umap"
basis_values = adata.obsm[f"X_{basis}"]
cell_types = adata.obs['clusters'].values  # 获取细胞类型信息

if size is None:
    # 避免 NaN 值影响计算
    valid_points = ~np.isnan(basis_values).any(axis=1)
    size = 2
    if valid_points > 120000:
        size = 120000 / valid_points.sum()  # 关键默认大小计算

fig, ax = plt.subplots(figsize=(4.5,2.5))

# 创建一个颜色映射
unique_cell_types = np.unique(cell_types)
colors = plt.cm.get_cmap('tab20', len(unique_cell_types))  # 使用 tab20 色板，也可以选择其他色板
cmap = dict(zip(unique_cell_types, colors(np.linspace(0, 1, len(unique_cell_types)))))
color_list = [cmap[cell_type] for cell_type in cell_types]

# 绘制散点图 (2D 核心逻辑)

raster=False
sc = ax.scatter(
    basis_values[:, 0],
    basis_values[:, 1],
    s=size,                  # 应用点大小
    c=color_list,            # 按照细胞类型上色
    marker=".",              # 默认点标记 (非圆圈)
    rasterized=raster,         # 优化大图渲染
)

# TODO：
# 修改坐标轴为小箭头
# 图片边框粗细
# 去掉lenged边框

# 添加图例
legend_elements = [plt.Line2D([0], [0], marker='.', color='w', label=ct,
                              markerfacecolor=cmap[ct], markersize=20)
                   for ct in unique_cell_types]

ax.legend(handles=legend_elements, 
          bbox_to_anchor=(1.0, 0.5), 
          labelspacing=0.3,
          loc='center left')

ax.set_xlabel(f"{basis.upper()}1")
ax.set_ylabel(f"{basis.upper()}2")

# 关键：设置坐标轴线条粗细
boder_linewidth = 1
ax.spines['bottom'].set_linewidth(boder_linewidth)  # x轴粗细
ax.spines['left'].set_linewidth(boder_linewidth) 
ax.spines['top'].set_linewidth(boder_linewidth) # y轴粗细
ax.spines['top'].set_visible(True)    # 隐藏顶部边框
ax.spines['right'].set_visible(True)  # 隐藏右侧边框
ax.spines['right'].set_linewidth(boder_linewidth) 

# 可选：同时设置刻度线粗细以匹配
ax.tick_params(axis='both', width=1.5, length=6)  # width控制刻度线粗细

plt.tight_layout()
# 保存下来的图片和jupyterlab显示的图片不一样，如何解决？
plt.savefig("test.pdf")
#plt.tight_layout()
plt.show()


# TODO
## 实现Seurat 的split.by参数的功能
## 实现小箭头坐标功能
## 实现是否显示坐标轴刻度
## 实现lenged显示细胞计数
## 实现颜色自定义pattelt
## 实现legend的位置自定义

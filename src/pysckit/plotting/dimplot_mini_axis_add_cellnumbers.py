import scanpy as sc
import matplotlib.pyplot as plt
import pandas as pd # 用于 value_counts

# 假设你的adata已经被正确加载
# adata = sc.read("./pancreas_day15.h5ad")
# adata = sc.read("./pbmc.h5ad")

# 检查 adata 是否已定义
try:
    adata
except NameError:
    print("Error: 'adata' is not defined. Please load your data first.")
    exit()

basis = 'X_umap'
axis_label_font_size = 12
width, height = 5, 4
margin = 0.1

fig_size_ratio = height / width if width > height else width / height
fig, ax = plt.subplots(figsize=(width, height))

# 让 scanpy 绘制散点图，但明确不创建图例
# 注意：scanpy 的 pl 函数可能没有 'legend_loc' 参数用于 sc.pl.embedding，
# 但它在 sc.pl.umap 等函数中有。对于 sc.pl.embedding，我们通常需要在绘图后手动管理图例。
# 如果 scanpy 绘图后 ax 上已经存在图例，我们需要先清除它。
# sc.pl.embedding(adata, basis=basis, color="clusters", add_outline=False, frameon=True, show=False, ax=ax, legend_loc='none')

# 尝试先不传递任何图例相关参数，让 scanpy 绘图，然后手动清除可能存在的图例
sc.pl.embedding(adata, basis=basis, color="clusters", add_outline=False, frameon=True, show=False, ax=ax)

# 清除 scanpy 可能自动创建的任何图例，以避免冲突
if ax.legend_:
    ax.legend_.remove()

embedding = adata.obsm[basis]
x_min, x_max = embedding[:, 0].min(), embedding[:, 0].max()
y_min, y_max = embedding[:, 1].min(), embedding[:, 1].max()

ax.axis('on')
ax.set_xticks([])
ax.set_yticks([])

if margin != 0:
    ax.margins(x=margin, y=margin)

ax.spines['left'].set_visible(True)
ax.spines['bottom'].set_visible(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 修正 y 轴边界的计算逻辑，使其更符合预期
# 原始代码 y_min*(...) 在 y_min 为负时行为可能不符合预期
# 我们希望设定一个相对于数据范围的边界
x_range = x_max - x_min
y_range = y_max - y_min
x_margin_abs = x_range * margin
y_margin_abs = y_range * margin
# 设定边界为数据范围向内收缩一定比例
x_spines_star = x_min - x_margin_abs # 这里稍微扩展一下，因为 margin 已经加过了
x_spines_end = x_min + (x_range * 0.2) # 显示从最左边开始约 20% 的范围

# 对 y 轴也做类似处理，显示从最下方开始的一部分
y_spines_star = y_min - y_margin_abs # 同样，稍微扩展
y_spines_end = y_min + (y_range * 0.2) # 显示从最下方开始约 20% 的范围

# 如果想严格按照原始意图（虽然有误），则使用：
# x_spines_star = x_min * (1 + 0.2 + margin) # 当 x_min 为负时，这个会变得更负，不太合理
# x_spines_end = x_min + (x_max - x_min)*0.2
# y_spines_star = y_min*(1 + 0.2 + margin + 0.1*fig_size_ratio) # 当 y_min 为负时也不合理
# y_spines_end = y_min + (y_max - y_min)*(0.2+ 0.1*fig_size_ratio)

# 使用修正后的版本
# (注释掉上面的原始计算，使用下面的)
# x_spines_star = x_min - x_margin_abs # 如果之前用了 margin，这里可能不需要再减
# x_spines_end = x_min + (x_range * 0.2)
# y_spines_star = y_min - y_margin_abs
# y_spines_end = y_min + (y_range * 0.2)

# 如果原始意图是只显示一小块区域，则上面的原始代码可能是设计如此，尽管在某些坐标系下不合理。
# 为了演示目的，我们使用原始代码（注意其潜在问题）
x_spines_star = x_min * (1 + 0.2 + margin) # 保留原始逻辑，但理解其局限
x_spines_end = x_min + (x_max - x_min)*0.2
y_spines_star = y_min*(1 + 0.2 + margin + 0.1*fig_size_ratio) # 保留原始逻辑
y_spines_end = y_min + (y_max - y_min)*(0.2+ 0.1*fig_size_ratio)


ax.spines['bottom'].set_bounds(x_spines_star, x_spines_end)
ax.spines['left'].set_bounds(y_spines_star, y_spines_end)

# spines line width
spines_line_width = 1.2
ax.spines['left'].set_linewidth(spines_line_width)
ax.spines['bottom'].set_linewidth(spines_line_width)

# set the label of x/y
ax.set_xlabel(f'{basis}1', loc='left', fontsize=axis_label_font_size, labelpad=10)
ax.set_ylabel(f'{basis}2', loc='bottom', fontsize=axis_label_font_size, labelpad=10)

# set the position of x/y label
ax.xaxis.set_label_coords(0.01, -0.04)
ax.yaxis.set_label_coords(-0.04, 0.01)

# set figure ratio
ax.set_box_aspect(fig_size_ratio)

# --- 计算计数并创建带有计数的图例 ---
cluster_counts = adata.obs['clusters'].value_counts().to_dict()
# 获取当前图例的句柄和标签
# scanpy 通常会为分类颜色创建图例，即使 show=False
# 但如果我们之前 remove 了，这里可能为空
handles, labels = ax.get_legend_handles_labels()

if not handles or not labels:
    # 如果没有找到句柄和标签，说明 scanpy 没有自动创建
    # 或者我们移除了。这种情况下，我们需要手动根据颜色映射创建。
    # 这比较复杂，因为我们需要知道 scanpy 使用了什么颜色。
    # 一个常用技巧是再次运行绘图函数，但这次只让它返回图例信息而不绘制点。
    # 但这很麻烦。
    # 更好的方法是，我们知道 clusters 列，我们可以获取唯一的值和颜色。
    # 查看 scatter plot 的 collections
    import numpy as np
    from matplotlib.lines import Line2D

    # 获取散点的颜色数组 (如果使用了 categorical colormap)
    scatter_collection = None
    for collection in ax.collections:
        if hasattr(collection, 'get_offsets') and collection.get_offsets().shape[0] > 0:
            scatter_collection = collection
            break

    if scatter_collection:
        # 获取唯一标签和对应的颜色
        # get_array() 通常返回颜色索引
        color_indices = scatter_collection.get_array()
        # 获取实际的颜色 (facecolors 是所有点的颜色，按顺序)
        unique_cluster_names = adata.obs['clusters'].cat.categories # 如果是 category dtype
        if unique_cluster_names.empty:
             unique_cluster_names = adata.obs['clusters'].unique() # fallback
        # 获取 colors 对应的唯一值顺序
        # scatter_collection.get_cmap() 和 get_clim() 提供颜色映射信息
        # 但获取每个类别的具体颜色更可靠的方式是再次绘制一个极小的子集或解析
        # 最简单的方式：假设 scatter_collection 的 facecolors 顺序与 adata.obs['clusters'] 顺序一致
        # 并且颜色是根据 clusters 的排序分配的。
        # scanpy 通常会按照 categories 的顺序分配颜色
        # 我们可以利用 scatter 的 PathCollection 来获取颜色映射
        cmap = scatter_collection.get_cmap()
        norm = scatter_collection.norm
        bounds_for_categories = len(unique_cluster_names)
        # 如果是 ListedColormap (常用于分类)，我们可以获取颜色
        if hasattr(cmap, 'colors'):
            colors_for_cats = cmap.colors
            # 但这不一定与 cluster names 顺序一致
        # 更可靠的方法是利用 PathCollection 的 _facecolors_for_key (内部方法？不确定)
        # 或者，我们重新绘制一个带标签的版本，但不显示，然后获取
        # 或者，我们手动创建 handle
        # 获取每个类别的点的索引
        cluster_colors_map = {}
        for i, cluster_name in enumerate(unique_cluster_names):
             mask = adata.obs['clusters'] == cluster_name
             if mask.any():
                 # 获取第一个属于此类别点的颜色
                 # 因为散点图按顺序绘制，同一类别的点颜色相同
                 # 找到 mask 中第一个 True 的索引
                 first_idx = mask.idxmax() # 这会返回第一个 True 的 index label
                 first_numeric_idx = adata.obs.index.get_loc(first_idx) # 获取 numeric index
                 # 获取该点的颜色
                 point_color = scatter_collection.get_facecolors()[first_numeric_idx]
                 cluster_colors_map[cluster_name] = point_color
        # 现在有了 cluster -> color 映射
        custom_handles = []
        custom_labels = []
        for cluster_name in unique_cluster_names:
            if cluster_name in cluster_colors_map:
                color = cluster_colors_map[cluster_name]
                # 创建一个代表该类别的 handle (一个点)
                handle = Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=8, linestyle='') # Adjust size if needed
                label = f"{cluster_name} ({cluster_counts.get(cluster_name, 0)})"
                custom_handles.append(handle)
                custom_labels.append(label)
        # 创建图例
        legend = ax.legend(
            custom_handles, custom_labels,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            markerscale=1.5,
            frameon=False,
            labelspacing=0.2
        )
else:
    # 如果找到了句柄和标签，就修改标签
    new_labels = [f"{label} ({cluster_counts.get(label, 0)})" for label in labels]
    legend = ax.legend(
        handles, new_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        markerscale=1.5,
        frameon=False,
        labelspacing=0.2
    )


# --- 结束图例创建 ---

plt.tight_layout()
plt.show()

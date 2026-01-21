import scanpy as sc
import matplotlib.pyplot as plt
import math


basis = 'X_umap'
group_key = 'sample_name'          # 按哪一列分组
axis_label_font_size = 12
width, height = 4, 4          # 单个子图大小
fig_size_ratio = height / width if width > height else width / height

spines_line_width = 1.2

# 计算子图行列数
groups = adata.obs[group_key].unique()
n_sub = len(groups)
n_cols = min(3, n_sub)        # 最多 3 列，可自行改
n_rows = math.ceil(n_sub / n_cols)


fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(width * n_cols, height * n_rows),
                         constrained_layout=True)

# 保证 axes 是 1D 数组，方便循环
axes = axes.flatten() if n_rows * n_cols > 1 else [axes]

for ax, g in zip(axes, groups):
    # 取该组子对象
    sub_adata = adata[adata.obs[group_key] == g].copy()

    # 画 UMAP
    sc.pl.umap(sub_adata, color='celltype',
               add_outline=False, frameon=True,
               show=False, ax=ax)

    embedding = adata.obsm[basis]
    x_min, x_max = embedding[:, 0].min(), embedding[:, 0].max()
    y_min, y_max = embedding[:, 1].min(), embedding[:, 1].max()
    
    x_spines_length = x_max - x_min
    y_spines_length = y_max - y_min
    
    ax.axis('on')
    ax.set_xticks([])
    ax.set_yticks([])
    
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if (x_spines_length >  y_spines_length):
        ax.spines['bottom'].set_bounds(x_min - 0.1*x_spines_length, x_min + 0.2*x_spines_length)
        ax.spines['left'].set_bounds(y_min - 0.1*(1/fig_size_ratio)*y_spines_length, y_min + 0.2*(1/fig_size_ratio)*y_spines_length)
    else:
        ax.spines['bottom'].set_bounds(x_min - 0.1*(1/fig_size_ratio)*x_spines_length, x_min + 0.2*(1/fig_size_ratio)*x_spines_length)
        ax.spines['left'].set_bounds(y_min - 0.1*y_spines_length, y_min + 0.2*y_spines_length)


    # set figure ratio
    ax.set_box_aspect(fig_size_ratio)

    # spines line width
    ax.spines['left'].set_linewidth(spines_line_width)
    ax.spines['bottom'].set_linewidth(spines_line_width)

    # 轴标签
    ax.set_xlabel(f'{basis}1', loc='left', fontsize=axis_label_font_size, labelpad=10)
    ax.set_ylabel(f'{basis}2', loc='bottom', fontsize=axis_label_font_size, labelpad=10)
    ax.xaxis.set_label_coords(0.01, -0.04)
    ax.yaxis.set_label_coords(-0.04, 0.01)

    # 图例：只统计该组内出现的细胞类型
    counts = sub_adata.obs['celltype'].value_counts(sort=False)
    handles, labels = ax.get_legend_handles_labels()
    new_labels = [f'{lab} (N={counts[lab]})' for lab in labels]
    ax.legend(handles, new_labels,
              loc='center left', bbox_to_anchor=(1.02, 0.5),
              markerscale=1.5, fontsize=8,
              handletextpad=1.2, frameon=False, labelspacing=0.5)

    # 子图标题
    ax.set_title(f'{group_key} = {g}')

# 隐藏多余的空子图
for ax in axes[n_sub:]:
    ax.set_visible(False)

plt.savefig('celltype_annotation_umap_splitby_group.pdf', format='pdf', bbox_inches='tight')
plt.show()

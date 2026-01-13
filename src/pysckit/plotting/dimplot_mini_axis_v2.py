import scanpy as sc
import matplotlib.pyplot as plt

#adata = sc.read("pancreas_day15.h5ad")
#adata = sc.read("./pbmc.h5ad")

basis = 'X_umap'
axis_label_font_size =12

width, height = 5, 4

fig, ax = plt.subplots(figsize=(width, height))

sc.pl.umap(adata, color="clusters", add_outline=False, frameon=True, show=False, ax=ax)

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


# spines line width
spines_line_width = 1.2
ax.spines['left'].set_linewidth(spines_line_width)
ax.spines['bottom'].set_linewidth(spines_line_width)

# set the label of x/y 
ax.set_xlabel(f'{basis}1', loc='left', fontsize = axis_label_font_size, labelpad=10)
ax.set_ylabel(f'{basis}2', loc='bottom', fontsize = axis_label_font_size ,labelpad=10)

# set the position of x/y label
ax.xaxis.set_label_coords(0.01, -0.04)
ax.yaxis.set_label_coords(-0.04, 0.01)

# set figure ratio
ax.set_box_aspect(fig_size_ratio)

# set the legned 
# ax.legend(
#     loc="center left",
#     bbox_to_anchor=(1.02, 0.5),
#     markerscale=1.5,
#     frameon=False,          # 去掉背景框
#     labelspacing=0.2    # 增大纵向间距（默认 0.5，数值越大越稀疏）
# )

#  统计每类细胞数
counts = adata.obs['clusters'].value_counts(sort=False)

# 3拿到 legend 的文本句柄
handles, labels = ax.get_legend_handles_labels()
new_labels = [f'{lab} (N={counts[lab]})' for lab in labels]
ax.legend(
    handles, new_labels,
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    markerscale=1.5,
    fontsize = 8,
    frameon=False,          # 去掉背景框
    labelspacing=0.5    # 增大纵向间距（默认 0.5，数值越大越稀疏）
)

plt.tight_layout()
plt.savefig("test.pdf")
plt.show()

import scanpy as sc
import matplotlib.pyplot as plt

adata = sc.read("./pancreas_day15.h5ad")
#adata = sc.read("./pbmc.h5ad")



basis = 'X_umap'
axis_label_font_size =12

width, height = 5, 4

fig_size_ratio = height / width if width > height else width / height

fig, ax = plt.subplots(figsize=(width, height))


#sc.pl.umap(adata, color="bulk_labels", add_outline=False, frameon=True, show=False, ax=ax)
sc.pl.umap(adata, color="clusters", add_outline=False, frameon=True, show=False, ax=ax)


embedding = adata.obsm[basis]
x_min, x_max = embedding[:, 0].min(), embedding[:, 0].max()
y_min, y_max = embedding[:, 1].min(), embedding[:, 1].max()


ax.axis('on')
ax.set_xticks([])
ax.set_yticks([])

margin = 0.1
if margin != 0:
    ax.margins(x=margin,y=margin)

ax.spines['left'].set_visible(True)
ax.spines['bottom'].set_visible(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)


x_spines_star = x_min* (1 + 0.2 + margin)
x_spines_end = x_min + (x_max - x_min)*0.2 

y_spines_star = y_min*(1 + 0.2 + margin + 0.1*fig_size_ratio)
y_spines_end = y_min + (y_max - y_min)*(0.2+ 0.1*fig_size_ratio)

# x_spines_l = x_spines_end - x_spines_star
# y_spines_l = y_spines_end - y_spines_star

ax.spines['bottom'].set_bounds(x_spines_star, x_spines_end)
ax.spines['left'].set_bounds(y_spines_star, y_spines_end)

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


plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
import scanpy as sc
from matplotlib.ticker import FixedLocator


keys = ['Gcg', 'Malat1', 'Pyy', "Iapp", "Bex2", "Krt7", "Cryba2","Malat1","Cryba2"]
n_key = len(keys)

ncols = 3
nrows = (n_key + ncols - 1) // ncols 

fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), layout='constrained')

axes = axes.flatten()

for g, ax in zip(keys, axes):
    sc.pl.violin(adata, keys=g, jitter = 0.25, groupby='clusters', ax=ax, show=False)
    ax.set_title(g)
    ax.set_ylabel('Expression Levels', fontsize=14)
    ax.set_xlabel('')
    ax.grid(False)
    ax.tick_params(bottom=True, left="True")
    locs = ax.get_xticks()
    labs = ax.get_xticklabels()
    ax.xaxis.set_major_locator(FixedLocator(locs))
    ax.set_xticklabels(labs,
                       rotation=45,
                       ha='right',
                       va='top',
                       rotation_mode='anchor')
    
    for spine in ax.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(1.2)


for j in range(n_key, len(axes)):
    fig.delaxes(axes[j])
    
# plt.tight_layout(pad=2, w_pad=3, h_pad=1)

fig.set_constrained_layout_pads(
    w_pad=0.05,   # column space
    h_pad=0.05,   # row space
    wspace=0.05, # 轴内水平留白（可选）
    hspace=0.05)

plt.savefig("mutiple_gene_violinplot.pdf")
plt.show()

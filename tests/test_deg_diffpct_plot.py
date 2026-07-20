"""
Test deg_diffpct_plot: load example data, plot all variants, save figures.
Run:  python tests/test_deg_diffpct_plot.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import scanpy as sc
import scatviz as pys

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "test_outs_deg_diffpct")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, f"{name}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")

# ---- Load data ----
print("Loading data...")
adata = pys.datasets.load_example_data()

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.rank_genes_groups(adata, "clusters", method="wilcoxon", pts=True)

df_raw = sc.get.rank_genes_groups_df(adata, None)
groups = df_raw["group"].unique()
print(f"  Groups: {groups.tolist()}")

df_single = df_raw[df_raw["group"] == groups[0]].copy()

# ---- 1. Auto multi-panel from df with 'group' column ----
print("\n1. Auto multi-panel (all groups)")
save_path = os.path.join(OUTPUT_DIR, "01_multi_panel.png")
pys.pl.deg_diffpct_plot(df_raw, save=save_path, show=False)

# ---- 2. Multi-panel with ncols=2 ----
print("2. Multi-panel ncols=2")
save_path = os.path.join(OUTPUT_DIR, "02_ncols2.png")
pys.pl.deg_diffpct_plot(df_raw, ncols=2, save=save_path, show=False)

# ---- 3. Multi-panel with custom cmap ----
print("3. Multi-panel coolwarm")
save_path = os.path.join(OUTPUT_DIR, "03_multi_coolwarm.png")
pys.pl.deg_diffpct_plot(df_raw, cmap="coolwarm", save=save_path, show=False)

# ---- 4. Single group (filtered df, only 1 group in 'group' col) ----
print("4. Single group (Ductal)")
save_path = os.path.join(OUTPUT_DIR, "04_single_group.png")
pys.pl.deg_diffpct_plot(df_single, save=save_path, show=False)

# ---- 5. Single panel without group col ----
print("5. No group col")
df_no_group = df_single.drop(columns=["group"])
save_path = os.path.join(OUTPUT_DIR, "05_no_group_col.png")
pys.pl.deg_diffpct_plot(df_no_group, save=save_path, show=False)

# ---- 6. Custom group_col ----
print("6. Custom group_col (comparison)")
df_custom = df_raw.rename(columns={"group": "comparison"})
save_path = os.path.join(OUTPUT_DIR, "06_custom_group_col.png")
pys.pl.deg_diffpct_plot(df_custom, group_col="comparison", ncols=4, save=save_path, show=False)

# ---- 7. Multi-panel with suptitle ----
print("7. Multi-panel with suptitle")
save_path = os.path.join(OUTPUT_DIR, "07_suptitle.png")
pys.pl.deg_diffpct_plot(df_raw, title="All Clusters DEG DiffPct", ncols=4, save=save_path, show=False)

# ---- 8. Class API multi-panel ----
print("8. Class API multi-panel")
dp = pys.pl.DegDiffPctPlot(df_raw, ncols=4)
dp.style(cmap="RdYlBu_r", dot_size=12).annotate(n_top=5, min_diff_pct=0.3).make_figure()
save(dp.fig, "08_class_multi")

# ---- 9. Multi-panel with vcenter ----
print("9. Multi-panel vcenter")
save_path = os.path.join(OUTPUT_DIR, "09_vcenter.png")
pys.pl.deg_diffpct_plot(df_raw, vcenter=0, vmin=-5, vmax=5, ncols=4, save=save_path, show=False)

# ---- 10. Multi-panel with custom dot style ----
print("10. Multi-panel custom dots")
save_path = os.path.join(OUTPUT_DIR, "10_custom_dots.png")
pys.pl.deg_diffpct_plot(
    df_raw, dot_size=15, dot_lw=0.5, dot_edgecolor="grey",
    n_top=5, ncols=4, save=save_path, show=False,
)

# ---- 11. Single group with ax ----
print("11. Single group with ax")
fig, ax = plt.subplots(figsize=(6, 5))
pys.pl.deg_diffpct_plot(df_single, ax=ax, show=False)
fig.tight_layout()
save(fig, "11_single_ax")

# ---- 12. Multi-panel with figsize ----
print("12. Multi-panel custom figsize")
save_path = os.path.join(OUTPUT_DIR, "12_figsize.png")
pys.pl.deg_diffpct_plot(df_raw, figsize=(20, 10), ncols=4, save=save_path, show=False)

# ---- 13. get_data ----
print("13. get_data test")
dp = pys.pl.DegDiffPctPlot(df_raw)
data = dp.get_data()
print(f"  Processed data shape: {data.shape}")
assert "diff_pct" in data.columns
assert "log10_padj" in data.columns
assert "rank_score" in data.columns

# ---- 14. norm + vmin error ----
print("14. norm + vmin error test")
try:
    norm = mcolors.TwoSlopeNorm(vmin=-5, vcenter=0, vmax=5)
    dp = pys.pl.DegDiffPctPlot(df_single, norm=norm, vmin=-3)
    dp.make_figure()
    print("  ERROR: Should have raised ValueError!")
except ValueError as e:
    print(f"  Correctly raised ValueError: {e}")

# ---- 15. Subset groups ----
print("15. Subset groups (first 3)")
df_subset = df_raw[df_raw["group"].isin(groups[:3])]
save_path = os.path.join(OUTPUT_DIR, "15_subset_groups.png")
pys.pl.deg_diffpct_plot(df_subset, ncols=3, save=save_path, show=False)

print("\n" + "=" * 50)
print(f"All done! Figures saved to: {OUTPUT_DIR}")
print("=" * 50)

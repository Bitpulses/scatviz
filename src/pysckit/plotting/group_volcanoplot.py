

from narwhals import col
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

# 数据准备同前
df_raw = pd.read_csv('markers.csv')
df_raw['log10_padj'] = np.where(
    df_raw['logfoldchanges'] >= 0,
    -np.log10(np.maximum(df_raw['pvals_adj'],
                         df_raw[df_raw['pvals_adj'] > 0]['pvals_adj'].min() * 1e-2)),
    -np.log10(np.maximum(df_raw['pvals_adj'],
                         df_raw[df_raw['pvals_adj'] > 0]['pvals_adj'].min() * 1e-2))
)
df_raw = df_raw[(df_raw['pvals_adj'] < 0.05) & (df_raw['logfoldchanges'].abs() < 10)]

#df_raw['rank_score'] = -np.log10(df_raw['pvals_adj']) * np.abs(df_raw['diff_pct'])


plt.figure(figsize=(12, 5))
ax = sns.stripplot(data=df_raw,
                   x="group", y="logfoldchanges",
                   hue="group",
                   s=3, edgecolor="black", linewidth=0.5,
                   jitter=0.45, dodge=False, zorder=1)

ax.axhline(0, color='black', lw=0.8, zorder=0)   # 0 线
ax.set_xticks([])
ax.set_xlabel("Celltype")

# 锁定 x 范围
groups = df_raw['group'].unique()
n_grp = len(groups)
ax.set_xlim(-0.5, n_grp - 0.5)

palette = sns.color_palette("tab10", n_grp)

# 标签高度 → data 坐标
pad_axes = 0.06                        # axes 坐标上下边距
dy = pad_axes * (ax.get_ylim()[1] - ax.get_ylim()[0])

# 底层色带
for idx, color in enumerate(palette):
    rect = Rectangle((idx - 0.5, -dy/2), 1, dy,
                     facecolor=color, edgecolor='black', lw=1,
                     transform=ax.transData, clip_on=False, zorder=1)
    ax.add_patch(rect)

# 顶层文字
for idx, g in enumerate(groups):
    ax.text(idx, 0, g, ha='center', va='center',
            fontsize=10, color='white',weight="bold", zorder=1)

ax.tick_params(axis='both',          # 也可单独 'x' 或 'y'
               which='major',        # 'major' 或 'minor' 或 'both'
               width=1.5)     
for side in ['left', 'right', 'top', 'bottom']:
    ax.spines[side].set_linewidth(1.5)

plt.show()

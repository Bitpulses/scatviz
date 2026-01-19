#####################################################
# 1. 导入
#####################################################
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import adjustText
from matplotlib.collections import PolyCollection

# 2. 读数 & 预处理
# df = pd.read_csv('markers.csv')
rng = np.random.default_rng(42)
mask = df['logfoldchanges'].abs() < 10
df = df[mask].copy()

codes, uniq = pd.factorize(df['group'])
df['group_jitter'] = codes + rng.uniform(-0.45, 0.45, len(df))
df['logfoldchanges'] += rng.normal(0, 0.2, len(df))

# 3. 画图
fig, ax = plt.subplots(figsize=(12, 6))
palette = plt.cm.tab10(np.linspace(0, 1, len(uniq)))
ax.scatter(df['group_jitter'], df['logfoldchanges'],
           s=12, c=palette[codes], edgecolors='k', lw=0.5, alpha=0.75)

# 4. 底部色带 + 文字
n = len(uniq)
pad = 0.06 * np.diff(ax.get_ylim())[0]
for idx, (lab, color) in enumerate(zip(uniq, palette)):
    ax.add_patch(plt.Rectangle((idx - 0.5, -pad / 2), 1, pad,
                               facecolor=color, edgecolor='k', lw=1,
                               transform=ax.transData, clip_on=False))
    ax.text(idx, 0, lab, ha='center', va='center',
            color='w', weight='bold', fontsize=10)

# 5. 标注最显著基因
N_TOP = 10
anno_df = (df.groupby('group', group_keys=False)
             .apply(lambda x: pd.concat([x.nlargest(N_TOP, 'logfoldchanges'),
                                         x.nsmallest(N_TOP, 'logfoldchanges')]))
             .reset_index(drop=True))
texts = [ax.text(r['group_jitter'], r['logfoldchanges'], r['names'],
                 fontsize=8, ha='center', va='bottom') for _, r in anno_df.iterrows()]

adjustText.adjust_text(texts, ax=ax, ensure_inside_axes=True, expand_axes=False,
                       arrowprops=dict(arrowstyle='-', color='grey', lw=0.5),
                       force_text=(1, 2), force_points=(0.8, 0.8),lim=150)


# 6. 美化
ax.grid(False)
ax.set_xlim(-0.5, n - 0.5)
ax.margins(x=0, y=0.1)
ax.set_xticks([])
ax.set_xlabel('Celltype')
ax.set_ylabel('Log2FoldChange')
plt.setp(ax.spines.values(), color='black', linewidth=1.5)
ax.tick_params(width=1.5)
ax.tick_params(axis='both', which='major', direction='out', length=3,
               top=False, right=False,left=True, width=1.5)

# 7. 渐变背景
y_min, y_max = ax.get_ylim()
grad = PolyCollection([[(x - 0.5, y_min), (x + 0.5, y_min),
                        (x + 0.5, y_max), (x - 0.5, y_max)] for x in range(n)],
                      facecolors=palette, alpha=0.15, lw=0, zorder=0)
ax.add_collection(grad)


plt.show()

#####################################################
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import adjustText  # pip install adjustText

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PolyCollection

# 1. 读数 & 预处理 -------------------------------------------------
#df = pd.read_csv('markers.csv')
rng = np.random.default_rng(42)
mask = df['logfoldchanges'].abs() < 10
df = df[mask].copy()

# df = df[(df['pvals_adj'] < 0.05) & (df['logfoldchanges'].abs() < 10)]


codes, uniq = pd.factorize(df['group'])
jitter = rng.uniform(-0.45, 0.45, size=len(df))
df['group_jitter'] = codes + jitter



#df['logfoldchanges'] = df['logfoldchanges'] + rng.uniform(-0.45, 0.45, size=len(df))
df['logfoldchanges'] = df['logfoldchanges'] + np.random.normal(0, 0.2, len(df))
# 2. 画图 ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))


# >>> 1) 生成与色带完全一致的颜色表
palette = plt.cm.tab10(np.linspace(0, 1, len(uniq)))   # RGBA (n,4)

# >>> 2) 每个点按 codes 取色
point_colors = palette[codes]

ax.scatter(df['group_jitter'], df['logfoldchanges'],
           s=12, edgecolors='black', alpha=0.75,linewidth=0.5,
           c=point_colors)          # 关键：不再用 'C0'

# 3. 底部色带 + 文字 ------------------------------------------------
n = len(uniq)
pad = 0.06 * (ax.get_ylim()[1] - ax.get_ylim()[0])
for idx, (lab, color) in enumerate(zip(uniq, palette)):
    ax.add_patch(plt.Rectangle((idx-0.5, -pad/2), 1, pad,
                               facecolor=color, edgecolor='k', lw=1,
                               transform=ax.transData, clip_on=False))
    ax.text(idx, 0, lab, ha='center', va='center',
            color='white', weight='bold', fontsize=10)
    

# 2. 分别取最显著的一批
N_TOP = 10

anno_df = (
    df.groupby('group', group_keys=False)
      .apply(lambda x: pd.concat([
          x.nlargest(N_TOP, 'logfoldchanges'),
          x.nsmallest(N_TOP, 'logfoldchanges')
      ]))
      .reset_index(drop=True)
)
# 3. 把文字画上去（先占位，后调整）
texts = []
for _, row in anno_df.iterrows():
    texts.append(ax.text(row['group_jitter'], row['logfoldchanges'],
                         row['names'],   # 假设列叫 gene_name，没有就换成 gene_id 等
                         fontsize=8, color='black',
                         ha='center', va='bottom'))

# 4. 自动避碰
adjustText.adjust_text(texts,
                       ax=ax,
                       ensure_inside_axes = True,
                       expand_axes = True,

                       arrowprops=dict(arrowstyle='-', color='grey', lw=0.5),
                       expand_points=(1.2, 1.2),
                       force_text=(0.8, 0.8))


# 在jupyterlab里面需要手动设置spines
# 改为以下代码
ax.grid(False)
# 设置边框
# 一行代码设置所有边框
plt.setp(ax.spines.values(), color='black', linewidth=1)



   
# 明确设置刻度线
ax.tick_params(axis='both',          # x轴和y轴
               which='major',         # 主刻度和次刻度
               direction='out',      # 刻度线朝外
               length=3,             # 长度
               width=1,              # 宽度
               color='black',        # 颜色
               top=False,            # 不显示顶部刻度
               right=False,          # 不显示右侧刻度
               bottom=True,          # 确保显示底部刻度
               left=True)

# 4. 坐标轴美化 -----------------------------------------------------
ax.set_xlim(-0.5, n-0.5)
ax.margins(x=0.1, y=0.1) 
ax.set_xticks([])
ax.set_xticklabels([])
ax.set_xlabel('Celltype')
ax.set_ylabel('Log2FoldChange')
for sp in ax.spines.values():
    sp.set_linewidth(1.5)
ax.tick_params(width=1.5)


# 4. 添加无缝渐变背景
order =  df['group'].unique()
pos   = np.arange(len(order))
x_centers = pos
cmap_data = [(i / (len(order) - 1), cluster_colors[i]) for i in range(len(order))]
cmap = LinearSegmentedColormap.from_list('cluster_cmap', cmap_data, N=256)
y_min, y_max = ax.get_ylim()
rects = [[[x - 0.5, y_min], [x + 0.5, y_min],
          [x + 0.5, y_max], [x - 0.5, y_max]] for x in x_centers]
grad = PolyCollection(rects, cmap=cmap, alpha=0.15, linewidth=0, zorder=0)
grad.set_array(x_centers)
ax.add_collection(grad)


# # 添加连续渐变颜色，不安分组颜色
# order = df['group'].unique()
# pos = np.arange(len(order))
# x_centers = pos
# cmap_data = [(i / (len(order) - 1), cluster_colors[i]) for i in range(len(order))]
# cmap = LinearSegmentedColormap.from_list('cluster_cmap', cmap_data, N=256)

# # 获取当前坐标轴范围
# y_min, y_max = ax.get_ylim()
# x_min, x_max = ax.get_xlim()

# # 创建一个覆盖整个绘图区域的渐变背景
# # 使用网格创建平滑渐变
# x_vals = np.linspace(x_min, x_max, 500)
# y_vals = np.linspace(y_min, y_max, 500)
# X, Y = np.meshgrid(x_vals, y_vals)

# # 根据 x 坐标确定颜色（垂直渐变）
# Z = (X - x_min) / (x_max - x_min)

# # 使用 pcolormesh 创建渐变背景
# grad = ax.pcolormesh(X, Y, Z, cmap=cmap, alpha=0.15, shading='auto', zorder=0)





plt.show()




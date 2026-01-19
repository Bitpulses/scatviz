# import pandas as pd
# import numpy as np



# from narwhals import col
# import seaborn as sns
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# from matplotlib.patches import Rectangle


# def jitter_group(df: pd.DataFrame,
#                  group_col: str,
#                  jitter: float = 0.1,
#                  seed: int | None = None) -> pd.DataFrame:
#     """
#     给离散分组变量加 jitter，返回带 <group_col>_jitter 的新 DataFrame。

#     参数
#     ----
#     df        : 原始数据
#     group_col : 离散分组列名（str/int 类别）
#     jitter    : 抖动幅度（推荐 0.05~0.2）
#     seed      : 随机种子，保证可重复

#     返回
#     ----
#     新增一列 <group_col>_jitter 的 DataFrame（不修改原表）
#     """
#     if seed is not None:
#         np.random.seed(seed)

#     df = df.copy()

#     # 1. 离散变量 → 整数编码
#     codes, uniq = pd.factorize(df[group_col])          # codes 为 0,1,2,...

#     # 2. 加随机偏移
#     offset = np.random.uniform(-jitter, jitter, size=len(df))
#     df[f'{group_col}_jitter'] = codes + offset

#     # 3. 把整数 → 原标签，方便绘图时恢复刻度
#     df[f'{group_col}_codes'] = codes                   # 可选，调试用
#     df[f'{group_col}_uniq'] = np.array(uniq)[codes]    # 可选，调试用
#     return df

# # 绘图
# import matplotlib.pyplot as plt

# markers = pd.read_csv('markers.csv')
# df_jit = jitter_group(markers, 'group', jitter=0.45, seed=42)


# df_jit = df_jit[abs(df_jit['logfoldchanges']) < 10]

# plt.figure(figsize=(12, 5))
# plt.scatter(df_jit['group_jitter'], df_jit['logfoldchanges'], alpha=0.6)

# ax = plt.gca()
# ax.axhline(0, color='black', lw=0.8, zorder=0)   # 0 线
# ax.set_xticks([])
# ax.set_xlabel("Celltype")

# # 锁定 x 范围
# groups = df_jit['group'].unique()
# n_grp = len(groups)
# ax.set_xlim(-0.5, n_grp - 0.5)
# import seaborn as sns
# palette = sns.color_palette("tab10", n_grp)

# # 标签高度 → data 坐标
# pad_axes = 0.06                        # axes 坐标上下边距
# dy = pad_axes * (ax.get_ylim()[1] - ax.get_ylim()[0])

# # 底层色带
# for idx, color in enumerate(palette):
#     rect = Rectangle((idx - 0.5, -dy/2), 1, dy,
#                      facecolor=color, edgecolor='black', lw=1,
#                      transform=ax.transData, clip_on=False, zorder=1)
#     ax.add_patch(rect)

# # 顶层文字
# for idx, g in enumerate(groups):
#     ax.text(idx, 0, g, ha='center', va='center',
#             fontsize=10, color='white',weight="bold", zorder=1)

# ax.tick_params(axis='both',          # 也可单独 'x' 或 'y'
#                which='major',        # 'major' 或 'minor' 或 'both'
#                width=1.5)     
# for side in ['left', 'right', 'top', 'bottom']:
#     ax.spines[side].set_linewidth(1.5)

# plt.show()


#####################################################
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import adjustText  # pip install adjustText

# 1. 读数 & 预处理 -------------------------------------------------
df = pd.read_csv('markers.csv')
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



# 4. 坐标轴美化 -----------------------------------------------------
ax.set_xlim(-0.5, n-0.5)
ax.margins(x=0.1, y=0.1) 
ax.set_xticks(range(n))
ax.set_xticklabels(uniq)
ax.set_xlabel('Celltype')
ax.set_ylabel('Log2FoldChange')
for sp in ax.spines.values():
    sp.set_linewidth(1.5)
ax.tick_params(width=1.5)

plt.show()




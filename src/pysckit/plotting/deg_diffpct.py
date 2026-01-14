# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.ticker import FixedLocator

# # --------------------------------------------------
# # 0. 读数据
# # --------------------------------------------------
# df_raw = pd.read_csv('markers.csv')          # 换成你的文件
# group  = "Ductal"
# df_raw = df_raw[df_raw['group'] == group]
# df_raw['diff_pct'] = df_raw['pct_nz_group'] - df_raw['pct_nz_reference']

# df_raw['log10_padj'] = np.where(
#     df_raw['logfoldchanges'] >= 0,
#     -np.log10(df_raw['pvals_adj']),   # 上半区：负对数
#     np.log10(df_raw['pvals_adj'])     # 下半区：正对数（向下）
# )

# fig, ax = plt.subplots(figsize=(6, 5))

# # 上半区散点
# ax.scatter(df_raw['diff_pct'],
#            df_raw['log10_padj'],
#            s=25, c=df_raw['logfoldchanges'],
#            cmap='RdBu_r',
#            edgecolors='black', lw=0.3, zorder=3)

# # 色标
# # Y 轴刻度显示绝对值
# ticks = ax.get_yticks()
# ax.yaxis.set_major_locator(FixedLocator(ticks))
# ax.set_yticklabels([str(int(abs(tick))) for tick in ticks])

# # 辅助线
# ax.axhline(0, color='black', lw=1)
# ax.set_xlabel('diff_pct (%)')
# ax.set_ylabel('-log10(padj)')
# ax.set_title('Mirror scatter: color by log2FC')
# plt.tight_layout()
# plt.show()
import adjustText  # pip install adjustText


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

# 读取数据（替换为你的实际文件路径）
df_raw = pd.read_csv('markers.csv')
group = "Ductal"
df_raw = df_raw[df_raw['group'] == group]
df_raw['diff_pct'] = df_raw['pct_nz_group'] - df_raw['pct_nz_reference']

# 创建对称的 log10(padj) 值（上半区为正，下半区为负）
df_raw['log10_padj'] = np.where(
    df_raw['logfoldchanges'] >= 0,
    -np.log10(np.maximum(df_raw['pvals_adj'], df_raw[df_raw['pvals_adj'] > 0]['pvals_adj'].min() * 1e-2)),# 上调基因：负对数（正值）
    np.log10(np.maximum(df_raw['pvals_adj'], df_raw[df_raw['pvals_adj'] > 0]['pvals_adj'].min() * 1e-2))  # 下调基因：正对数（负值）
)

# 创建图形
fig, ax = plt.subplots(figsize=(6, 5))

# 绘制散点图（保存为变量 sc 用于 colorbar）
sc = ax.scatter(
    df_raw['diff_pct'],
    df_raw['log10_padj'],
    s=25, 
    c=df_raw['logfoldchanges'],  # 颜色映射值
    cmap='RdBu_r',               # 红-蓝渐变色
    vmin=-3, vmax=3,             # 建议设置颜色范围（根据数据调整）
    #edgecolors='black', 
    lw=0.3, 
    zorder=3
)

# ======== 新增：添加 colorbar ========
cbar = fig.colorbar(sc, ax=ax,shrink=0.4, aspect = 10)
cbar.set_label('log2FoldChange', fontsize=10)
cbar.ax.tick_params(labelsize=9)  # 调整刻度字体大小

N_TOP = 15      # 每类最多标几个基因
MIN_Y = 0.4  


# 1. 计算显著性得分
df_raw['rank_score'] = -np.log10(df_raw['pvals_adj']) * np.abs(df_raw['diff_pct'])

# 2. 分别取最显著的一批
up_anno   = df_raw[df_raw['logfoldchanges'] > 0 & (df_raw['diff_pct'] > MIN_Y)].nlargest(N_TOP, 'rank_score')
dn_anno   = df_raw[df_raw['logfoldchanges'] < 0 & (df_raw['diff_pct'] < -MIN_Y)].nlargest(N_TOP, 'rank_score')

anno_df   = pd.concat([up_anno, dn_anno])

# 3. 把文字画上去（先占位，后调整）
texts = []
for _, row in anno_df.iterrows():
    texts.append(ax.text(row['diff_pct'], row['log10_padj'],
                         row['names'],   # 假设列叫 gene_name，没有就换成 gene_id 等
                         fontsize=8, color='black',
                         ha='center', va='bottom'))

# 4. 自动避碰
adjustText.adjust_text(texts,
                       ax=ax,
                       arrowprops=dict(arrowstyle='-', color='grey', lw=0.5),
                       expand_points=(1.5, 1.5),
                       force_text=(0.8, 0.8))



# ======== 新增结束 ========


# 辅助线
ax.axhline(0, color='black', lw=1, linestyle='--', alpha=0.7)
ax.axvline(0, color='black', lw=1, linestyle='--', alpha=0.7)

# 设置标签和标题
ax.set_xlabel('diff_pct', fontsize=10)
ax.set_ylabel('-log10(padj)', fontsize=10)
ax.set_title(f'Ductal vs Reference: {group} Markers', fontsize=12)

# Y 轴刻度显示绝对值
ticks = ax.get_yticks()
ax.yaxis.set_major_locator(FixedLocator(ticks))
ax.set_yticklabels([str(int(abs(tick))) for tick in ticks])



# 优化布局
plt.tight_layout()
plt.show()

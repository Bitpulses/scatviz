import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ===============  基因注释（防重叠版）  ===============
import adjustText  # pip install adjustText

N_TOP = 20        # 每类最多标几个基因
MIN_Y = 2   


df = pd.read_csv('test_sg_vs_ctrl.csv')

sig = df['padj'] <= 0.05
up  = sig & (df['log2FoldChange'] >= 1)
dn  = sig & (df['log2FoldChange'] <= -1)

fig, ax = plt.subplots(figsize=(5, 4))


ax.scatter(df['log2FoldChange'][up],  -np.log10(df['padj'][up]),
           s=25, c='firebrick',edgecolors='black', alpha=0.8, label='UP')
ax.scatter(df['log2FoldChange'][~sig], -np.log10(df['padj'][~sig]),
           s=25, c='grey', edgecolors='black', alpha=0.8, label='NS')
ax.scatter(df['log2FoldChange'][dn],  -np.log10(df['padj'][dn]),
           s=25, c='steelblue',edgecolors='black', alpha=0.8, label='DN')

ax.axhline(-np.log10(0.05), ls='--', lw=0.8, c='k')
ax.axvline(1,  ls='--', lw=0.8, c='k')
ax.axvline(-1, ls='--', lw=0.8, c='k')

lim = np.abs(ax.get_xlim()).max()
ax.set_xlim(-lim, lim)

ax.set_xlabel('log2FoldChange')
ax.set_ylabel('-log10(padj)')
ax.set_title("SG vs Ctrl \n padj < 0.05 and |log2fc| >= 1")
ax.grid(False)

# 1. 计算显著性得分
df['rank_score'] = -np.log10(df['padj']) * np.abs(df['log2FoldChange'])

# 2. 分别取最显著的一批
up_anno   = df[up & (-np.log10(df['padj']) > MIN_Y)].nlargest(N_TOP, 'rank_score')
dn_anno   = df[dn & (-np.log10(df['padj']) > MIN_Y)].nlargest(N_TOP, 'rank_score')
anno_df   = pd.concat([up_anno, dn_anno])

# 3. 把文字画上去（先占位，后调整）
texts = []
for _, row in anno_df.iterrows():
    texts.append(ax.text(row['log2FoldChange'], -np.log10(row['padj']),
                         row['gene'],   # 假设列叫 gene_name，没有就换成 gene_id 等
                         fontsize=8, color='black',
                         ha='center', va='bottom'))

# 4. 自动避碰
adjustText.adjust_text(texts,
                       ax=ax,
                       arrowprops=dict(arrowstyle='-', color='grey', lw=0.5),
                       expand_points=(1.5, 1.5),
                       force_text=(0.8, 0.8))

# ===============  图例/布局  ===============
legend = ax.legend(loc='center left',
                   bbox_to_anchor=(1.02, 0.5),
                   frameon=False,
                   markerscale=2.5)
plt.tight_layout()
plt.show()
















#################函数化+++++++++++++++
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# import adjustText as at

# def volcano(csv_path,
#             # --- 数据列名 ---
#             fc_col='log2FoldChange',
#             p_col='padj',
#             gene_col='gene',
#             # --- 显著阈值 ---
#             p_th=0.05,
#             fc_th=1,
#             min_log10p=2,          # 标注时 -log10(padj) 下限
#             # --- 取前 N 个 ---
#             n_top=20,
#             # --- 点外观 ---
#             s=25,
#             alpha=0.8,
#             edgecolors='black',
#             lw=0,
#             up_color='firebrick',
#             dn_color='steelblue',
#             ns_color='grey',
#             # --- 辅助线 ---
#             line_kw=dict(ls='--', lw=0.8, c='k'),
#             # --- 标注外观 ---
#             text_size=8,
#             text_color='black',
#             arrowprops=dict(arrowstyle='-', color='grey', lw=0.5),
#             expand_points=(1.5, 1.5),
#             force_text=(0.8, 0.8),
#             # --- 图例 ---
#             legend_ms=2.5,
#             legend_loc='center left',
#             bbox_legend=(1.02, 0.5),
#             frameon=False,
#             # --- 画布 ---
#             figsize=(5, 4),
#             title='Volcano Plot\npadj < {:.2f} and |log2FC| >= {:.1f}',
#             tight=True,
#             save_path=None,
#             dpi=300):
#     """
#     一键火山图 + 自动避碰注释
#     参数全部带默认值，可按需覆盖。
#     """
#     df = pd.read_csv(csv_path)

#     # 计算显著性
#     sig = df[p_col] <= p_th
#     up = sig & (df[fc_col] >= fc_th)
#     dn = sig & (df[fc_col] <= -fc_th)

#     fig, ax = plt.subplots(figsize=figsize)

#     # 绘图
#     ax.scatter(df[fc_col][up], -np.log10(df[p_col][up]),
#                s=s, c=up_color, edgecolors=edgecolors, lw=lw, alpha=alpha, label='UP')
#     ax.scatter(df[fc_col][dn], -np.log10(df[p_col][dn]),
#                s=s, c=dn_color, edgecolors=edgecolors, lw=lw, alpha=alpha, label='DN')
#     ax.scatter(df[fc_col][~sig], -np.log10(df[p_col][~sig]),
#                s=s, c=ns_color, edgecolors=edgecolors, lw=lw, alpha=alpha, label='NS')

#     # 辅助线
#     ax.axhline(-np.log10(p_th), **line_kw)
#     ax.axvline(fc_th, **line_kw)
#     ax.axvline(-fc_th, **line_kw)

#     # 坐标轴对称
#     lim = np.abs(ax.get_xlim()).max()
#     ax.set_xlim(-lim, lim)

#     # 标签
#     ax.set_xlabel('log2FC')
#     ax.set_ylabel('-log10(padj)')
#     ax.set_title(title.format(p_th, fc_th))
#     ax.grid(False)

#     # 注释
#     df['rank_score'] = -np.log10(df[p_col]) * np.abs(df[fc_col])
#     up_anno = df[up & (-np.log10(df[p_col]) > min_log10p)].nlargest(n_top, 'rank_score')
#     dn_anno = df[dn & (-np.log10(df[p_col]) > min_log10p)].nlargest(n_top, 'rank_score')
#     anno_df = pd.concat([up_anno, dn_anno])

#     texts = []
#     for _, row in anno_df.iterrows():
#         texts.append(ax.text(row[fc_col], -np.log10(row[p_col]),
#                              row[gene_col], fontsize=text_size,
#                              color=text_color, ha='center', va='bottom'))
#     at.adjust_text(texts, ax=ax, arrowprops=arrowprops,
#                    expand_points=expand_points, force_text=force_text)

#     # 图例
#     ax.legend(loc=legend_loc, bbox_to_anchor=bbox_legend,
#               frameon=frameon, markerscale=legend_ms)

#     if tight:
#         plt.tight_layout()
#     if save_path:
#         fig.savefig(save_path, dpi=dpi)
#     plt.show()


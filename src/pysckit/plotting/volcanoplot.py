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



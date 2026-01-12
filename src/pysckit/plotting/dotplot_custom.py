import matplotlib.pyplot as plt

dp = sc.pl.dotplot(adata, markers[0:30], groupby='clusters', 
                   log=True, return_fig=True, show=False)

# 1. 获取所有组件
axes = dp.get_axes()
fig = axes['mainplot_ax'].get_figure()

# 2. 压缩主图，为顶部留出空间 (top=0.8 表示主图只到画布 80% 高度)
fig.subplots_adjust(left = 0.1)
#fig.set_size_inches(12, 3.5)
# 3. 移动颜色条 (color_legend_ax) 到顶部
# 坐标格式：[左, 下, 宽, 高]

# 修改 x 轴（基因名）字体大小
axes['mainplot_ax'].tick_params(axis='x', labelsize=12)

# 修改 y 轴（聚类名）字体大小
axes['mainplot_ax'].tick_params(axis='y', labelsize=12)

legend_width = 0.1
legend_star_pos = 0.1
if 'color_legend_ax' in axes:
    # 这里的坐标虽然是数字，但因为我们设置了比例，它会随画布等比缩放
    axes['color_legend_ax'].set_position([legend_star_pos, 0.75, legend_width, 0.04])


# 4. 移动点大小图例 (size_legend_ax) 到顶部
if 'size_legend_ax' in axes:
    axes['size_legend_ax'].set_position([legend_star_pos + legend_width* (1 + 0.1) , 0.75, legend_width, 0.1])
    # 注意：size_legend 通常是垂直排列的，移到顶部后可能需要微调
    
# 获取matplotlib的axes对象
ax = dp.get_axes()['mainplot_ax']  # 新版Scanpy使用命名轴

# 旋转x轴标签45度
ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=45,
    rotation_mode='anchor',  # ✅ 正确位置
    ha='right',              # 水平对齐
    va='top'                 # 垂直对齐
)


plt.savefig('marker_dotplot.pdf',bbox_inches='tight')
plt.tight_layout()
plt.show()

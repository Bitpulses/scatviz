import matplotlib.pyplot as plt
import numpy as np

def plot_flow_stacked_bar(data, categories, group_names, colors, smooth=True, alpha=0.3, spacing=1.2, curvature=6.0):
    # 数据归一化及基础变量
    data_perc = data / data.sum(axis=0) * 100
    n_cats, n_groups = data_perc.shape
    x = np.arange(n_groups) * spacing
    bar_width, bottoms = 0.5, np.zeros(n_groups)
    
    fig, ax = plt.subplots(figsize=(10, 6))

    for i in range(n_cats):
        y_vals = data_perc[i]
        # 1. 绘制柱状图
        ax.bar(x, y_vals, bar_width, bottom=bottoms, color=colors[i], label=categories[i], edgecolor='black', linewidth=1.5, zorder=3)
        
        # 2. 绘制连接流线
        for j in range(n_groups - 1):
            x_range = np.linspace(x[j] + bar_width/2, x[j+1] - bar_width/2, 50 if smooth else 2)
            
            # 计算平滑权重 (Sigmoid 归一化)
            if smooth:
                s = 1 / (1 + np.exp(-curvature * (np.linspace(0, 1, 50) - 0.5)))
                weight = (s - s[0]) / (s[-1] - s[0])
            else:
                weight = np.array([0, 1])

            # 插值计算路径
            y_bot = bottoms[j] + (bottoms[j+1] - bottoms[j]) * weight
            y_top = y_bot + y_vals[j] + (y_vals[j+1] - y_vals[j]) * weight
            
            ax.fill_between(x_range, y_bot, y_top, color=colors[i], alpha=alpha, edgecolor=colors[i], linewidth=1.5, zorder=2)
            
        bottoms += y_vals

    # 3. 细节修饰
    ax.set(xticks=x, xticklabels=group_names, ylabel='Fractions (%)', ylim=(-2, 102))
    plt.setp(ax.spines.values(), linewidth=1.5)
    ax.legend(title='',frameon=False, bbox_to_anchor=(1.05, 0.5), loc='center left',fontsize =12,handlelength=1.5,handleheight=1.5)
    ax.grid(False)
    plt.tight_layout()
    
    return fig, ax

# 测试数据
data = np.array([[45, 30, 55], [25, 45, 20], [30, 25, 25]])
plot_flow_stacked_bar(data, ['A', 'B', 'C'], ['Q1', 'Q2', 'Q3'], ['#4E79A7', '#F28E2B', '#E15759'])

plt.show()


# 1. 原始数据处理
groupby = ['groups', 'clusters']
df = adata.obs.value_counts(groupby).reset_index(name='count')

# 2. 透视表转换
pivot_df = df.pivot(index='groups', columns='clusters', values='count').fillna(0)

# --- 核心修改部分：准备函数输入参数 ---

# 提取组名 (X轴刻度)
group_names = pivot_df.index.tolist()

# 提取类别名 (图例)
categories = pivot_df.columns.tolist()

# 转换数据为 Numpy 数组并转置 (需符合：行=类别, 列=组)
data_array = pivot_df.to_numpy().T 

# 自动生成颜色列表 (也可手动指定)
colors = plt.cm.get_cmap('tab20')(np.linspace(0, 1, len(categories)))

# 3. 调用函数
# 注意：函数内部已有百分比归一化逻辑，直接传入原始 count 数组即可
plot_flow_stacked_bar(
    data=data_array, 
    categories=categories, 
    group_names=group_names, 
    colors=colors, 
    smooth=False, 
    curvature=6.0,
    spacing=1
)

plt.setp(ax.spines.values(), linewidth=1.5)
ax.tick_params(
    axis='both',           # 'x', 'y', 或 'both'
    which='major',  # 'major', 'minor', 或 'both'
    width = 1.5,
    labelsize=14,          # 字体大小
    labelcolor='black'  # 字体颜色
)
plt.xticks(rotation=45, ha='right',rotation_mode='anchor' )

plt.tight_layout()

plt.show()

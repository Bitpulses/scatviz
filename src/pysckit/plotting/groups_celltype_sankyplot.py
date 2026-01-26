import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.patches as patches
import pandas as pd
import numpy as np

def draw_sankey_final(adata, left_col, right_col, draw_flow_edge=False, ax=None):
    """
    使用纯 matplotlib 绘制单细胞 Sankey 图
    
    参数:
    - adata: AnnData 对象
    - left_col: obs 中的起始列名 (如 'groups')
    - right_col: obs 中的目标列名 (如 'celltype')
    - draw_flow_edge: 是否为流线添加黑色边框
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    # 1. 数据准备
    df = adata.obs[[left_col, right_col]].copy()
    for col in [left_col, right_col]:
        if not pd.api.types.is_categorical_dtype(df[col]):
            df[col] = df[col].astype('category')
            
    counts = df.groupby([left_col, right_col]).size().reset_index(name='count')
    left_labels = list(df[left_col].cat.categories)
    right_labels = list(df[right_col].cat.categories)
    total_cells = counts['count'].sum()

    # 2. 颜色映射函数
    def get_color_map(col_name, labels):
        uns_key = f"{col_name}_colors"
        if uns_key in adata.uns:
            return {label: color for label, color in zip(labels, adata.uns[uns_key])}
        else:
            cmap = plt.cm.get_cmap('tab20', len(labels))
            return {label: cmap(i) for i, label in enumerate(labels)}

    left_colors = get_color_map(left_col, left_labels)
    right_colors = get_color_map(right_col, right_labels)

    # 3. 布局参数
    width = 0.4
    gap = 0.02 * total_cells
    
    # 4. 绘制左侧矩形
    left_pos = {}
    curr_y = 0
    for label in left_labels:
        sub_total = counts[counts[left_col] == label]['count'].sum()
        if sub_total == 0: continue
        left_pos[label] = (curr_y, curr_y + sub_total)
        ax.add_patch(plt.Rectangle((0, curr_y), width, sub_total, 
                                   facecolor=left_colors[label], 
                                   edgecolor='black', linewidth=1, alpha=0.9, zorder=3))
        ax.text(-0.1, curr_y + sub_total/2, label, ha='right', va='center', fontsize=10)
        curr_y += sub_total + gap
    max_y_left = curr_y - gap

    # 5. 绘制右侧矩形
    right_pos = {}
    curr_y = 0
    for label in right_labels:
        sub_total = counts[counts[right_col] == label]['count'].sum()
        if sub_total == 0: continue
        right_pos[label] = (curr_y, curr_y + sub_total)
        ax.add_patch(plt.Rectangle((2, curr_y), width, sub_total, 
                                   facecolor=right_colors[label], 
                                   edgecolor='black', linewidth=1, alpha=0.9, zorder=3))
        ax.text(2 + width + 0.1, curr_y + sub_total/2, label, ha='left', va='center', fontsize=10)
        curr_y += sub_total + gap
    max_y_right = curr_y - gap

    # 6. 绘制 Flow (连接流)
    left_used = {l: 0 for l in left_labels}
    right_used = {r: 0 for r in right_labels}

    # 根据参数决定边框样式
    flow_edge_color = 'black' if draw_flow_edge else 'none'
    flow_line_width = 0.5 if draw_flow_edge else 0

    for _, row in counts.iterrows():
        l, r, c = row[left_col], row[right_col], row['count']
        if c <= 0: continue
        
        y_l_start = left_pos[l][0] + left_used[l]
        y_l_end = y_l_start + c
        y_r_start = right_pos[r][0] + right_used[r]
        y_r_end = y_r_start + c
        
        verts = [
            (width, y_l_start), (1.0, y_l_start), (1.0, y_r_start), (2, y_r_start), 
            (2, y_r_end), (1.0, y_r_end), (1.0, y_l_end), (width, y_l_end), 
            (width, y_l_start)
        ]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, 
                 Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
        
        path = Path(verts, codes)
        # 绘制流线，zorder设为2，确保在矩形框(zorder=3)之下
        ax.add_patch(patches.PathPatch(path, 
                                       facecolor=left_colors[l], 
                                       alpha=0.3, 
                                       edgecolor=flow_edge_color, 
                                       linewidth=flow_line_width,
                                       zorder=2))
        
        left_used[l] += c
        right_used[r] += c

    # 7. 坐标轴设置
    ax.set_xlim(-1, 3 + width)
    ax.set_ylim(-gap, max(max_y_left, max_y_right) + gap)
    ax.axis('off')
    
    return ax

# 使用示例
draw_sankey_final(adata, 'groups', 'celltype', draw_flow_edge=True)
plt.savefig("groups_celltyp_sankyplot.pdf")
plt.show()

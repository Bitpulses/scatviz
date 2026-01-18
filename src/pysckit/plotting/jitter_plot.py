import pandas as pd
import numpy as np

def jitter_group(df: pd.DataFrame,
                 group_col: str,
                 jitter: float = 0.1,
                 seed: int | None = None) -> pd.DataFrame:
    """
    给离散分组变量加 jitter，返回带 <group_col>_jitter 的新 DataFrame。

    参数
    ----
    df        : 原始数据
    group_col : 离散分组列名（str/int 类别）
    jitter    : 抖动幅度（推荐 0.05~0.2）
    seed      : 随机种子，保证可重复

    返回
    ----
    新增一列 <group_col>_jitter 的 DataFrame（不修改原表）
    """
    if seed is not None:
        np.random.seed(seed)

    df = df.copy()

    # 1. 离散变量 → 整数编码
    codes, uniq = pd.factorize(df[group_col])          # codes 为 0,1,2,...

    # 2. 加随机偏移
    offset = np.random.uniform(-jitter, jitter, size=len(df))
    df[f'{group_col}_jitter'] = codes + offset

    # 3. 把整数 → 原标签，方便绘图时恢复刻度
    df[f'{group_col}_codes'] = codes                   # 可选，调试用
    df[f'{group_col}_uniq'] = np.array(uniq)[codes]    # 可选，调试用
    return df

# 绘图
import matplotlib.pyplot as plt
df_jit = jitter_group(markers, 'group', jitter=0.4, seed=42)


df_jit = df_jit[abs(df_jit['logfoldchanges']) < 10]
plt.scatter(df_jit['group_jitter'], df_jit['logfoldchanges'], alpha=0.6)

# 把横轴刻度还原成原标签
import matplotlib.ticker as ticker
uniq = df_jit['group'].unique()
plt.xticks(ticks=range(len(uniq)), labels=uniq)
plt.xlabel('group')
plt.ylabel('value')
plt.show()

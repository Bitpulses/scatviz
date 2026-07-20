from scanpy.get import obs_df
from scanpy import read as scread

adata = scread(r'scatviz\datasets\pancreas_day15_sub.h5ad')
keys = ['Gcg', 'Malat1', 'Pyy', "Iapp", "Bex2", "Krt7", "Cryba2"]
# Scanpy 内置函数一行搞定：
# 它会自动判断 layer, use_raw, 自动转换稀疏矩阵, 自动对齐 index
layer="log1p"
groupby="clusters"
use_raw=False
df_expr = obs_df(
    adata, 
    keys=keys + [groupby], 
    use_raw=use_raw, 
    layer=layer
)

print(df_expr.head())
df_melted = df_expr.melt(id_vars=groupby, var_name='gene', value_name='expression')
print(df_melted.head())
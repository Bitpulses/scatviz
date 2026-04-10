import pandas as pd
import scipy.sparse as sp
import anndata
import numpy as np

def prepare_expression_data(adata: anndata.AnnData, 
                          genes: list, 
                          groupby: str, 
                          layer: str = "log1p",
                          use_raw: bool = False):
    """
    Scanpy-style data extraction with strict gene validation.
    
    Parameters:
    - adata: AnnData object.
    - genes: List of genes to extract.
    - groupby: Column name in adata.obs for grouping.
    - layer: Layer name.
    - use_raw: Whether to use adata.raw.
    """

    # Check raw exists when use_raw=True
    if use_raw and adata.raw is None:
        raise ValueError("adata.raw is None. Cannot use use_raw=True")

    # 1. 严格基因检测：参考 Scanpy 的报错逻辑
    source_var_names = adata.raw.var_names if use_raw else adata.var_names
    missing_genes = [g for g in genes if g not in source_var_names]
    if missing_genes:
        # 报错并清晰列出所有不在数据中的基因名
        raise ValueError(f"The following genes are not in adata: {missing_genes}")

    # 2. 验证分组字段
    if groupby not in adata.obs.columns:
        raise KeyError(f"Could not find groupby column: '{groupby}' in adata.obs")

    # Check groupby exists
    if groupby not in adata.obs.columns:
        raise ValueError(f"'{groupby}' not found in adata.obs")
    
    # Check layer and use_raw are mutually exclusive
    if layer is not None and use_raw:
        raise ValueError("Cannot specify both 'layer' and 'use_raw'. Please use only one.")
    
    # Check layer exists
    if layer is not None and layer not in adata.layers:
        raise ValueError(f"Layer '{layer}' not found in adata.layers")
    
    if use_raw:
        matrix_data = adata.raw.X.toarray()
    else:
        
        matrix_data = adata.layers[layer]
    if hasattr(matrix_data, 'toarray'):
        df_expr = pd.DataFrame(
            matrix_data.toarray(), 
            index=adata.obs_names, 
            columns=adata.var_names
        )
        group_key = 'clusters' 
        df_expr[group_key] = adata.obs[group_key].values

        #将宽表转换为长表 (Melt)，以匹配之前定义的函数输入
        df_melted = df_expr.melt(
            id_vars=group_key, 
            var_name='gene', 
            value_name='expression'
        )
    
    # 5. 保持 Categorical 顺序（Scanpy 绘图的关键）
    if isinstance(adata.obs[groupby].dtype, pd.CategoricalDtype):
        df_melted[groupby] = pd.Categorical(
            df_melted[groupby], 
            categories=adata.obs[groupby].cat.categories, 
            ordered=True
        )

    print(f"Successfully extracted data for genes: {genes}")
    return df_melted

# --- Example Usage ---
# genes_to_plot = ["CD3D", "UNKNOWN_GENE", "MS4A1"]
# try:
#     df = get_stacked_violin_df(adata, genes=genes_to_plot, groupby='clusters')
# except ValueError as e:
#     print(f"Extraction failed: {e}")

"""
差异表达基因分析使用示例
"""

import scanpy as sc
import pandas as pd
from deg_analysis import find_markers, find_all_markers, DEGAnalyzer


def example_basic_usage():
    """基础使用示例"""
    print("=" * 60)
    print("示例1: 基础使用")
    print("=" * 60)
    
    # 加载示例数据
    adata = sc.datasets.pbmc3k()
    
    # 预处理
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    
    # 识别高变基因
    sc.pp.highly_variable_genes(adata, n_top_genes=2000)
    
    # 降维和聚类
    sc.pp.pca(adata)
    sc.pp.neighbors(adata)
    sc.tl.leiden(adata, resolution=0.5)
    
    print(f"数据维度: {adata.shape}")
    print(f"细胞群数量: {adata.obs['leiden'].nunique()}")
    
    # 1. 比较两个cluster
    print("\n1. 比较cluster 0 vs cluster 1:")
    markers_0_vs_1 = find_markers(
        adata, 
        ident_1='0', 
        ident_2='1',
        group_by='leiden',
        logfc_threshold=0.25,
        min_pct=0.1
    )
    print(f"找到 {len(markers_0_vs_1)} 个差异基因")
    print("\n前10个差异基因:")
    print(markers_0_vs_1.head(10)[['avg_log2FC', 'pct.1', 'pct.2', 'p_val', 'p_val_adj']])
    
    # 2. 比较一个cluster vs 所有其他细胞
    print("\n2. 比较cluster 0 vs 所有其他细胞:")
    markers_0_vs_rest = find_markers(
        adata,
        ident_1='0',
        group_by='leiden',
        only_pos=True,  # 只返回上调基因
        logfc_threshold=0.25
    )
    print(f"找到 {len(markers_0_vs_rest)} 个上调基因")
    print("\n前10个上调基因:")
    print(markers_0_vs_rest.head(10)[['avg_log2FC', 'pct.1', 'pct.2', 'p_val_adj']])
    
    return adata


def example_find_all_markers():
    """FindAllMarkers使用示例"""
    print("\n" + "=" * 60)
    print("示例2: 为所有cluster寻找标记基因")
    print("=" * 60)
    
    # 加载并预处理数据
    adata = sc.datasets.pbmc3k()
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000)
    sc.pp.pca(adata)
    sc.pp.neighbors(adata)
    sc.tl.leiden(adata, resolution=0.5)
    
    # 为所有cluster寻找标记基因
    print("\n寻找所有cluster的标记基因...")
    all_markers = find_all_markers(
        adata,
        group_by='leiden',
        only_pos=True,
        logfc_threshold=0.25,
        min_pct=0.25,
        test_use='wilcoxon',
        verbose=True
    )
    
    print(f"\n总共找到 {len(all_markers)} 个标记基因")
    print(f"涉及 {all_markers['cluster'].nunique()} 个cluster")
    
    # 查看每个cluster的标记基因数量
    print("\n每个cluster的标记基因数量:")
    marker_counts = all_markers.groupby('cluster').size()
    print(marker_counts)
    
    # 查看特定cluster的top标记基因
    print("\nCluster 0的top 10标记基因:")
    cluster_0_markers = all_markers[all_markers['cluster'] == '0']
    print(cluster_0_markers.head(10)[['gene','cluster', 'avg_log2FC', 'pct.1', 'pct.2', 'p_val','p_val_adj']])
    
    # 保存结果
    all_markers.to_csv('all_markers.csv')
    print("\n结果已保存到 all_markers.csv")
    
    return all_markers


def example_advanced_usage():
    """高级使用示例"""
    print("\n" + "=" * 60)
    print("示例3: 高级参数使用")
    print("=" * 60)
    
    # 加载数据
    adata = sc.datasets.pbmc3k()
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.pca(adata)
    sc.pp.neighbors(adata)
    sc.tl.leiden(adata, resolution=0.5)
    
    # 创建分析器对象
    analyzer = DEGAnalyzer(adata)
    
    # 1. 使用不同的统计检验方法
    print("\n1. 使用t检验:")
    markers_ttest = analyzer.find_markers(
        ident_1='0',
        ident_2='1',
        group_by='leiden',
        test_use='t-test',
        logfc_threshold=0.25
    )
    print(f"找到 {len(markers_ttest)} 个差异基因")
    
    # 2. 设置更严格的过滤条件
    print("\n2. 使用严格过滤条件:")
    markers_strict = analyzer.find_markers(
        ident_1='0',
        group_by='leiden',
        logfc_threshold=0.5,  # 更高的fold change阈值
        min_pct=0.25,  # 更高的表达比例阈值
        min_diff_pct=0.1,  # 要求两组间表达比例差异
        only_pos=True,
        return_thresh=0.001  # 更严格的p值阈值
    )
    print(f"找到 {len(markers_strict)} 个高质量标记基因")
    
    # 3. 下采样大数据集
    print("\n3. 使用下采样:")
    markers_downsampled = analyzer.find_markers(
        ident_1='0',
        ident_2='1',
        group_by='leiden',
        max_cells_per_ident=100,  # 每组最多100个细胞
        random_seed=42
    )
    print(f"找到 {len(markers_downsampled)} 个差异基因")
    
    # 4. 只测试特定基因
    print("\n4. 只测试特定基因:")
    genes_of_interest = ['CD3D', 'CD3E', 'CD8A', 'CD4', 'CD19', 'MS4A1']
    # 过滤存在的基因
    genes_of_interest = [g for g in genes_of_interest if g in adata.var_names]
    
    if len(genes_of_interest) > 0:
        markers_subset = analyzer.find_markers(
            ident_1='0',
            ident_2='1',
            group_by='leiden',
            features=genes_of_interest
        )
        print(f"测试了 {len(genes_of_interest)} 个基因")
        print("\n结果:")
        print(markers_subset[['avg_log2FC', 'pct.1', 'pct.2', 'p_val']])
    
    return analyzer


def example_result_analysis():
    """结果分析示例"""
    print("\n" + "=" * 60)
    print("示例4: 结果分析和可视化")
    print("=" * 60)
    
    # 加载数据并运行分析
    adata = sc.datasets.pbmc3k()
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.pca(adata)
    sc.pp.neighbors(adata)
    sc.tl.leiden(adata, resolution=0.5)
    
    # 寻找所有标记基因
    all_markers = find_all_markers(
        adata,
        group_by='leiden',
        only_pos=True,
        logfc_threshold=0.25,
        min_pct=0.25,
        verbose=False
    )
    
    # 1. 获取每个cluster的top N标记基因
    print("\n1. 每个cluster的top 5标记基因:")
    top_markers = all_markers.groupby('cluster').apply(
        lambda x: x.nsmallest(5, 'p_val_adj')
    )
    for cluster in sorted(all_markers['cluster'].unique()):
        cluster_top = top_markers.loc[cluster]
        print(f"\nCluster {cluster}:")
        print(cluster_top[['gene', 'avg_log2FC', 'p_val_adj']].to_string(index=False))
    
    # 2. 过滤高质量标记基因
    print("\n2. 高质量标记基因统计:")
    high_quality = all_markers[
        (all_markers['p_val_adj'] < 0.01) &
        (all_markers['avg_log2FC'] > 0.5) &
        (all_markers['pct.1'] > 0.5) &
        (all_markers['pct.2'] < 0.2)
    ]
    print(f"找到 {len(high_quality)} 个高质量标记基因")
    print(f"分布在 {high_quality['cluster'].nunique()} 个cluster中")
    
    # 3. 统计信息
    print("\n3. 标记基因统计:")
    print(f"平均log2FC: {all_markers['avg_log2FC'].mean():.3f}")
    print(f"最大log2FC: {all_markers['avg_log2FC'].max():.3f}")
    print(f"平均pct.1: {all_markers['pct.1'].mean():.3f}")
    print(f"平均pct.2: {all_markers['pct.2'].mean():.3f}")
    
    return all_markers


if __name__ == "__main__":
    print("单细胞差异表达基因分析示例\n")
    
    # 运行示例
    try:
        # 示例1: 基础使用
        adata = example_basic_usage()
        
        # 示例2: FindAllMarkers
        all_markers = example_find_all_markers()
        
        # 示例3: 高级参数
        analyzer = example_advanced_usage()
        
        # 示例4: 结果分析
        results = example_result_analysis()
        
        print("\n" + "=" * 60)
        print("所有示例运行完成!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n错误: {e}")
        impo

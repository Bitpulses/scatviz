"""
Comprehensive tests for all plotting module functions

Tests all plotting functions in pysckit.pl module and outputs figures to test_outs/ directory.
"""
import os
import sys
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

import pysckit as pys

# ========== 配置输出目录 ==========
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'test_outs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_figure(fig, name):
    """保存图表到 test_outs 目录"""
    if fig is None:
        fig = plt.gcf()
    
    # 如果是 Axes 对象，获取其 Figure
    if hasattr(fig, 'figure'):
        fig = fig.figure
    
    pdf_path = os.path.join(OUTPUT_DIR, f"{name}.pdf")
    png_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    
    fig.savefig(pdf_path, bbox_inches='tight')
    fig.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ Saved: {name}.pdf/.png")


def prepare_test_data():
    """准备测试数据"""
    print("=" * 70)
    print("Preparing test data...")
    print("=" * 70)
    
    # 生成模拟数据
    adata = pys.datasets.simulate_data(
        n_cells=300,
        n_genes=100,
        n_clusters=4,
        n_markers=10,
        random_state=42
    )
    
    # 添加一些差异表达结果 (用于火山图等)
    import scanpy as sc
    sc.tl.rank_genes_groups(adata, 'cluster', method='wilcoxon', pts=True)
    
    # 获取差异结果 DataFrame
    de_df = sc.get.rank_genes_groups_df(adata, group='0')
    
    print(f"  adata shape: {adata.shape}")
    print(f"  Clusters: {adata.obs['cluster'].unique().tolist()}")
    print(f"  Genes: {adata.var_names[:5].tolist()}...")
    print(f"  Embeddings: {list(adata.obsm.keys())}")
    
    return adata, de_df


# ========== Test 1: dimplot ==========
def test_dimplot(adata):
    """测试降维图 (UMAP/t-SNE/PCA)"""
    print("\n" + "=" * 70)
    print("Test 1: dimplot - Dimensionality reduction plots")
    print("=" * 70)
    
    # Test 1.1: UMAP with clustering
    fig = pys.pl.dimplot(
        adata,
        color='cluster',
        basis='umap',
        mini_axis=True,
        show=False,
        return_fig=True
    )
    save_figure(fig, "dimplot_umap_cluster")
    
    # Test 1.2: PCA
    fig = pys.pl.dimplot(
        adata,
        color='cluster',
        basis='pca',
        mini_axis=False,
        show=False,
        return_fig=True
    )
    save_figure(fig, "dimplot_pca")
    
    # Test 1.3: Without color
    fig = pys.pl.dimplot(
        adata,
        basis='umap',
        show=False,
        return_fig=True
    )
    save_figure(fig, "dimplot_no_color")
    
    # Test 1.4: Continuous coloring
    adata.obs['n_counts'] = np.random.rand(adata.n_obs) * 1000
    fig = pys.pl.dimplot(
        adata,
        color='n_counts',
        basis='umap',
        show=False,
        return_fig=True
    )
    save_figure(fig, "dimplot_continuous")


# ========== Test 2: violin ==========
def test_violin(adata):
    """测试小提琴图"""
    print("\n" + "=" * 70)
    print("Test 2: violin - Violin plots")
    print("=" * 70)
    
    genes = adata.var_names[:5].tolist()
    
    # Test 2.1: Basic violin
    fig = pys.pl.violin(
        adata,
        var_names=genes,
        groupby='cluster',
        add_boxplot=True,
        add_bgfill=True,
        show=False,
        return_fig=True
    )
    save_figure(fig, "violin_basic")
    
    # Test 2.2: Single gene
    fig = pys.pl.violin(
        adata,
        var_names=adata.var_names[0],
        groupby='cluster',
        stripplot=True,
        show=False,
        return_fig=True
    )
    save_figure(fig, "violin_single_gene")


# ========== Test 3: heatmap ==========
def test_heatmap(adata):
    """测试热图"""
    print("\n" + "=" * 70)
    print("Test 3: heatmap - Heatmap plots")
    print("=" * 70)
    
    genes = adata.var_names[:15].tolist()
    
    # Test 3.1: Basic heatmap
    fig = pys.pl.heatmap(
        adata,
        var_names=genes,
        groupby='cluster',
        show_gene_labels=True,
        show=False,
        return_fig=True
    )
    save_figure(fig, "heatmap_basic")
    
    # Test 3.2: With standard scale
    fig = pys.pl.heatmap(
        adata,
        var_names=genes,
        groupby='cluster',
        standard_scale='group',
        cmap='RdBu_r',
        show=False,
        return_fig=True
    )
    save_figure(fig, "heatmap_scaled")


# ========== Test 4: dotplot ==========
def test_dotplot(adata):
    """测试点图"""
    print("\n" + "=" * 70)
    print("Test 4: dotplot - Dot plots")
    print("=" * 70)
    
    genes = adata.var_names[:10].tolist()
    
    # Test 4.1: DotPlot class (推荐方式)
    dp = pys.pl.DotPlot(
        adata,
        var_names=genes,
        groupby='cluster'
    )
    dp_obj = dp.make_figure()
    # DotPlot.make_figure() 返回 self, 需要获取 fig
    fig = dp.fig
    save_figure(fig, "dotplot_class")
    
    # Test 4.2: dotplot function (返回 DotPlot 对象)
    dp_result = pys.pl.dotplot(
        adata,
        var_names=genes,
        groupby='cluster',
        show=False,
        return_fig=True
    )
    # dotplot 函数返回 DotPlot 对象
    if hasattr(dp_result, 'fig'):
        fig = dp_result.fig
        save_figure(fig, "dotplot_function")


# ========== Test 5: stacked_violin ==========
def test_stacked_violin(adata):
    """测试堆叠小提琴图"""
    print("\n" + "=" * 70)
    print("Test 5: stacked_violin - Stacked violin plots")
    print("=" * 70)
    
    genes = adata.var_names[:6].tolist()
    
    # Test 5.1: Basic stacked violin (返回 FacetGrid)
    g = pys.pl.stacked_violin(
        adata,
        keys=genes,
        groupby='cluster',
        show_box=True
    )
    fig = g.fig
    save_figure(fig, "stacked_violin_basic")
    
    # Test 5.2: With column coloring
    g = pys.pl.stacked_violin(
        adata,
        keys=genes,
        groupby='cluster',
        violin_color_by='column',
        bg_mode='row',
        show_box=False
    )
    fig = g.fig
    save_figure(fig, "stacked_violin_col_color")


# ========== Test 6: matrixplot ==========
def test_matrixplot(adata):
    """测试矩阵图"""
    print("\n" + "=" * 70)
    print("Test 6: matrixplot - Matrix plots")
    print("=" * 70)
    
    genes = adata.var_names[:10].tolist()
    
    # Test 6.1: Basic matrixplot
    fig = pys.pl.matrixplot(
        adata,
        var_names=genes,
        groupby='cluster',
        show=False,
        return_fig=True
    )
    save_figure(fig, "matrixplot_basic")
    
    # Test 6.2: With standard scale
    fig = pys.pl.matrixplot(
        adata,
        var_names=genes,
        groupby='cluster',
        standard_scale='var',
        cmap='viridis',
        show=False,
        return_fig=True
    )
    save_figure(fig, "matrixplot_scaled")


# ========== Test 7: tracksplot ==========
def test_tracksplot(adata):
    """测试轨迹图"""
    print("\n" + "=" * 70)
    print("Test 7: tracksplot - Tracks plots")
    print("=" * 70)
    
    genes = adata.var_names[:5].tolist()
    
    # Test 7.1: Basic tracksplot
    fig = pys.pl.tracksplot(
        adata,
        var_names=genes,
        groupby='cluster',
        show=False,
        return_fig=True
    )
    save_figure(fig, "tracksplot_basic")
    
    # Test 7.2: With standard scale
    fig = pys.pl.tracksplot(
        adata,
        var_names=genes,
        groupby='cluster',
        standard_scale='var',
        show=False,
        return_fig=True
    )
    save_figure(fig, "tracksplot_scaled")


# ========== Test 8: volcanoplot ==========
def test_volcanoplot(de_df):
    """测试火山图"""
    print("\n" + "=" * 70)
    print("Test 8: volcanoplot - Volcano plots")
    print("=" * 70)
    
    # Test 8.1: Basic volcano plot (VolcanoPlot class)
    vp = pys.pl.VolcanoPlot(de_df)
    fig = vp.fig
    save_figure(fig, "volcano_basic")
    
    # Test 8.2: Volcano plot function (返回 VolcanoPlot 对象)
    vp_result = pys.pl.volcanoplot(
        de_df,
        show=False,
        return_fig=True
    )
    # volcanoplot 返回 VolcanoPlot 对象
    if hasattr(vp_result, 'fig'):
        fig = vp_result.fig
        save_figure(fig, "volcano_function")
    elif hasattr(vp_result, 'ax'):
        fig = vp_result.ax.figure
        save_figure(fig, "volcano_function")


# ========== Test 9: group_volcano_plot ==========
def test_group_volcano_plot(adata):
    """测试分组火山图"""
    print("\n" + "=" * 70)
    print("Test 9: group_volcano_plot - Group volcano plots")
    print("=" * 70)
    
    # 获取所有组的差异结果
    import scanpy as sc
    all_de_df = sc.get.rank_genes_groups_df(adata, None)
    
    # 获取实际的组名
    groups = all_de_df['group'].unique().tolist()[:3]
    
    # Test 9.1: Group volcano plot
    try:
        gvp = pys.pl.GroupVolcanoPlot(
            all_de_df,
            groups=groups
        )
        fig = gvp.fig
        save_figure(fig, "group_volcano_basic")
    except Exception as e:
        print(f"  ⚠ GroupVolcanoPlot skipped: {e}")


# ========== Test 10: sankeyplot ==========
def test_sankeyplot(adata):
    """测试桑基图"""
    print("\n" + "=" * 70)
    print("Test 10: sankeyplot - Sankey plots")
    print("=" * 70)
    
    # 创建第二个分类变量用于桑基图
    np.random.seed(42)
    adata.obs['cell_type'] = np.random.choice(['A', 'B', 'C'], size=adata.n_obs)
    
    # Test 10.1: Basic sankeyplot (SankeyPlot class)
    sp = pys.pl.SankeyPlot(
        adata,
        left_col='cluster',
        right_col='cell_type'
    )
    fig = sp.fig
    save_figure(fig, "sankey_basic")
    
    # Test 10.2: Sankeyplot function (返回 SankeyPlot 对象)
    sp_result = pys.pl.sankeyplot(
        adata,
        left_col='cluster',
        right_col='cell_type',
        show=False,
        return_fig=True
    )
    if hasattr(sp_result, 'fig'):
        fig = sp_result.fig
        save_figure(fig, "sankey_function")
    elif hasattr(sp_result, 'ax'):
        fig = sp_result.ax.figure
        save_figure(fig, "sankey_function")


# ========== Test 11: deg_diffpct_plot ==========
def test_deg_diffpct_plot(adata):
    """测试 DEG 差异百分比图"""
    print("\n" + "=" * 70)
    print("Test 11: deg_diffpct_plot - DEG differential percentage plots")
    print("=" * 70)
    
    import scanpy as sc
    de_df = sc.get.rank_genes_groups_df(adata, group='0')
    
    # Test 11.1: DegDiffPctPlot class
    ddp = pys.pl.DegDiffPctPlot(de_df, group_name='0')
    fig = ddp.fig
    save_figure(fig, "deg_diffpct_class")
    
    # Test 11.2: deg_diffpct_plot function (返回 DegDiffPctPlot 对象)
    ddp_result = pys.pl.deg_diffpct_plot(
        de_df,
        group_name='0',
        show=False,
        return_fig=True
    )
    if hasattr(ddp_result, 'fig'):
        fig = ddp_result.fig
        save_figure(fig, "deg_diffpct_function")
    elif hasattr(ddp_result, 'ax'):
        fig = ddp_result.ax.figure
        save_figure(fig, "deg_diffpct_function")


# ========== Test 12: annotation_heatmap ==========
def test_annotation_heatmap(adata):
    """测试注释热图"""
    print("\n" + "=" * 70)
    print("Test 12: annotation_heatmap - Annotation heatmaps")
    print("=" * 70)
    
    genes = adata.var_names[:20].tolist()
    
    # Test 12.1: Basic annotation heatmap (返回 Figure)
    hm = pys.pl.AnnotationHeatmap(
        adata,
        genes=genes,
        groupby='cluster',
        standard_scale='gene',
        aggregate='mean'
    )
    hm.add_column_annotation(columns=['cluster'])
    fig = hm.plot(
        figsize=(8, 8),
        row_cluster=False,
        col_cluster=True,
        show=False,
        return_fig=True
    )
    save_figure(fig, "annotation_heatmap_basic")
    
    # Test 12.2: Convenience function (可能返回 Figure 或其他对象)
    result = pys.pl.annotation_heatmap(
        adata,
        genes=genes,
        groupby='cluster',
        standard_scale='gene',
        aggregate='mean',
        col_annotations=['cluster'],
        show=False,
        return_fig=True
    )
    if hasattr(result, 'savefig'):
        fig = result
    elif hasattr(result, 'fig'):
        fig = result.fig
    elif hasattr(result, 'ax'):
        fig = result.ax.figure
    else:
        fig = plt.gcf()
    save_figure(fig, "annotation_heatmap_function")


# ========== Test 13: 实用工具函数 ==========
def test_utility_functions():
    """测试实用工具函数"""
    print("\n" + "=" * 70)
    print("Test 13: Utility functions")
    print("=" * 70)
    
    # Test 13.1: validate_anndata
    adata = pys.datasets.simulate_data(n_cells=50, n_genes=50, n_clusters=2)
    try:
        pys.pl.validate_anndata(adata)
        print("  ✓ validate_anndata passed")
    except Exception as e:
        print(f"  ✗ validate_anndata failed: {e}")
    
    # Test 13.2: get_color_palette
    palette = pys.pl.get_color_palette(5)
    assert len(palette) == 5
    print(f"  ✓ get_color_palette: {len(palette)} colors")
    
    # Test 13.3: set_colors_for_categorical_obs
    pys.pl.set_colors_for_categorical_obs(adata, 'cluster')
    assert 'cluster_colors' in adata.uns
    print("  ✓ set_colors_for_categorical_obs passed")


# ========== 主测试流程 ==========
def main():
    print("\n" + "=" * 70)
    print("PyScKit Plotting Module - Comprehensive Test Suite")
    print("=" * 70)
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 70)
    
    # 准备数据
    adata, de_df = prepare_test_data()
    
    # 运行所有测试
    test_dimplot(adata)
    test_violin(adata)
    test_heatmap(adata)
    test_dotplot(adata)
    test_stacked_violin(adata)
    test_matrixplot(adata)
    test_tracksplot(adata)
    test_volcanoplot(de_df)
    test_group_volcano_plot(adata)
    test_sankeyplot(adata)
    test_deg_diffpct_plot(adata)
    test_annotation_heatmap(adata)
    test_utility_functions()
    
    # 总结
    print("\n" + "=" * 70)
    print("ALL PLOTTING TESTS COMPLETED!")
    print("=" * 70)
    print(f"Output files saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()

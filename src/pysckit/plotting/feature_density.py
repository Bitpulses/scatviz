# Like Nebulosa Joint Density plot
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy import stats
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

def wkde2d(x, y, w, adjust=1.0, n=100, lims=None):
    """
    加权2D核密度估计
    
    Parameters
    ----------
    x : array-like
        第一维坐标
    y : array-like
        第二维坐标
    w : array-like
        每个观测点的权重
    adjust : float, optional
        带宽调整因子
    n : int or tuple, optional
        每个方向上的网格点数
    lims : list, optional
        网格范围[xl, xu, yl, yu]
    
    Returns
    -------
    dict
        包含x, y网格坐标和z密度矩阵的字典
    """
    # 验证输入
    x = np.asarray(x)
    y = np.asarray(y)
    w = np.asarray(w)
    
    if not (len(x) == len(y) == len(w)):
        raise ValueError("数据向量长度必须相同")
    
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("数据中不允许有缺失值或无限值")
    
    # 设置范围
    if lims is None:
        lims = [np.min(x), np.max(x), np.min(y), np.max(y)]
    
    # 计算带宽 (使用Scott规则作为默认)
    # 注意: Python中没有完全等同于R ks::hpi的实现
    # 这里使用Scott规则并乘以adjust
    n_points = len(x)
    std_x = np.std(x)
    std_y = np.std(y)
    
    # Scott规则: h = n^(-1/(d+4))
    h_x = std_x * n_points**(-1/6) * adjust
    h_y = std_y * n_points**(-1/6) * adjust
    
    # 确保带宽不为零
    h_x = max(h_x, 1e-6)
    h_y = max(h_y, 1e-6)
    
    # 创建网格
    if isinstance(n, int):
        n_x = n_y = n
    else:
        n_x, n_y = n
    
    gx = np.linspace(lims[0], lims[1], n_x)
    gy = np.linspace(lims[2], lims[3], n_y)
    
    # 归一化权重
    w = w / np.sum(w) * len(w)
    
    # 计算加权核密度
    # 使用向量化操作，但可能会占用大量内存
    # 替代方案：分批计算或使用scipy.stats.gaussian_kde
    z = np.zeros((n_y, n_x))
    
    # 遍历所有数据点计算加权密度
    for i in range(len(x)):
        if w[i] == 0:
            continue
            
        # 计算每个网格点的高斯核值
        dx = (gx - x[i]) / h_x
        dy = (gy - y[i]) / h_y
        
        # 2D高斯核
        kernel_x = stats.norm.pdf(dx)
        kernel_y = stats.norm.pdf(dy)
        
        # 外积得到2D核
        kernel_2d = np.outer(kernel_y, kernel_x)
        
        # 加权累加
        z += w[i] * kernel_2d
    
    # 归一化
    z = z / (np.sum(w) * h_x * h_y * (2 * np.pi))
    
    return {
        'x': gx,
        'y': gy,
        'z': z
    }

def get_dens(data, dens, method="wkde"):
    """
    获取数据点对应的密度值
    
    Parameters
    ----------
    data : array-like
        形状为(n, 2)的数据点
    dens : dict
        密度估计结果
    method : str
        密度估计方法
    
    Returns
    -------
    array
        每个数据点的密度值
    """
    if method == "wkde":
        # 找到每个数据点在网格中的位置
        ix = np.digitize(data[:, 0], dens['x']) - 1
        iy = np.digitize(data[:, 1], dens['y']) - 1
        
        # 确保索引在有效范围内
        ix = np.clip(ix, 0, len(dens['x']) - 1)
        iy = np.clip(iy, 0, len(dens['y']) - 1)
        
        # 获取密度值
        z = dens['z'][iy, ix]
        return z
    else:
        raise ValueError("目前仅支持'wkde'方法")

def calculate_density(w, x, method="wkde", adjust=1.0, map=True):
    """
    计算加权核密度
    
    Parameters
    ----------
    w : array-like
        权重向量
    x : array-like
        形状为(n, d)的矩阵，只使用前两个维度
    method : str
        密度估计方法: "wkde"
    adjust : float
        带宽调整因子
    map : bool
        是否将密度映射到观测点
    
    Returns
    -------
    array or dict
        如果map为True，返回每个观测点的密度值向量
        否则返回密度估计结果
    """
    # 只使用前两个维度
    coords = np.column_stack((x[:, 0], x[:, 1]))
    
    # 计算密度
    dens = wkde2d(
        x=coords[:, 0],
        y=coords[:, 1],
        w=w,
        adjust=adjust
    )
    
    if map:
        return get_dens(coords, dens, method)
    else:
        return dens

def create_viridis_cmap(option="viridis"):
    """创建viridis颜色映射"""
    if option == "viridis":
        return plt.cm.viridis
    elif option == "magma":
        return plt.cm.magma
    elif option == "inferno":
        return plt.cm.inferno
    elif option == "plasma":
        return plt.cm.plasma
    elif option == "cividis":
        return plt.cm.cividis
    else:
        return plt.cm.viridis

def plot_density(z, feature_name, cell_embeddings, dim_names=("UMAP1", "UMAP2"), 
                 shape='o', size=1, legend_title="Density", 
                 pal="viridis", raster=False, dpi=300, 
                 figsize=(8, 6), **kwargs):
    """
    绘制密度估计图
    
    Parameters
    ----------
    z : array-like
        每个细胞的密度值
    feature_name : str
        要绘制的特征名称
    cell_embeddings : array-like
        细胞在降维空间中的坐标
    dim_names : tuple
        坐标轴名称
    shape : str
        点的形状
    size : float
        点的大小
    legend_title : str
        图例标题
    pal : str
        viridis颜色映射选项
    raster : bool
        是否栅格化输出
    dpi : int
        分辨率
    figsize : tuple
        图形大小
    **kwargs : dict
        传递给颜色映射的其他参数
    
    Returns
    -------
    matplotlib.figure.Figure
        生成的图形
    matplotlib.axes.Axes
        图形的坐标轴
    """
    # 创建数据框
    df = pd.DataFrame({
        dim_names[0]: cell_embeddings[:, 0],
        dim_names[1]: cell_embeddings[:, 1],
        'density': z
    })
    
    # 创建图形
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi if raster else 100)
    
    # 选择颜色映射
    cmap = create_viridis_cmap(pal)
    
    # 绘制散点图
    scatter = ax.scatter(
        df[dim_names[0]], 
        df[dim_names[1]],
        c=df['density'],
        s=size*10,
        marker=shape,
        cmap=cmap,
        **kwargs
    )
    
    # 添加标签和标题
    ax.set_xlabel(dim_names[0].replace('_', ' '))
    ax.set_ylabel(dim_names[1].replace('_', ' '))
    ax.set_title(feature_name)
    
    # 添加颜色条
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label(legend_title)
    
    # 设置背景为白色，移除边框
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(0.5)
    
    # 调整布局
    plt.tight_layout()
    
    return fig, ax

# 示例用法
if __name__ == "__main__":
    # 生成模拟数据
    np.random.seed(42)
    n_cells = 1000
    
    # 模拟UMAP坐标
    umap_coords = np.column_stack([
        np.random.normal(0, 5, n_cells),
        np.random.normal(0, 3, n_cells)
    ])
    
    # 模拟基因表达 (例如CD3D)
    gene_expr = np.abs(np.random.normal(0, 1, n_cells))
    gene_expr[gene_expr < 0.3] = 0  # 添加一些零表达
    
    # 计算密度
    densities = calculate_density(
        w=gene_expr,
        x=umap_coords,
        method="wkde",
        adjust=0.5
    )
    
    # 绘制密度图
    fig, ax = plot_density(
        z=densities,
        feature_name="CD3D",
        cell_embeddings=umap_coords,
        dim_names=("UMAP1", "UMAP2"),
        size=1,
        pal="viridis",
        raster=True
    )
    
    # 保存图形
    fig.savefig("cd3d_density.png", dpi=300, bbox_inches='tight')
    plt.close(fig)

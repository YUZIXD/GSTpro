import scanpy as sc
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

def preprocess(adata):
    '''scanpy标准预处理和可视化过程'''

    adata.var_names_make_unique()
    if adata.n_vars > 200:
        sc.pp.filter_cells(adata, min_genes=200) 
        sc.pp.filter_genes(adata, min_cells=3) 
    else:
        sc.pp.filter_cells(adata, min_genes=3) 
        sc.pp.filter_genes(adata, min_cells=1) 

    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)

    if adata.n_vars > 200:
        adata.obsm['X_pca'] = PCA(n_components=200, random_state=42).fit_transform(adata.X)
    else:
        n_pcs = min(200, adata.n_obs, adata.n_vars)
        if n_pcs > 100:
            adata.obsm['X_pca'] = PCA(n_components=50, random_state=42).fit_transform(adata.X)
        elif 100 > n_pcs >= 30:
            adata.obsm['X_pca'] = PCA(n_components=30, random_state=42).fit_transform(adata.X)
        else:
            raise ValueError("too few features for PCA!")

def construct_delaunay_graph(adata, obsm_key = 'spatial', add_key = 'Gs'):

    # Perform Delaunay triangulation
    coordinates = adata.obsm[obsm_key].copy()
    tri = Delaunay(coordinates)

    # 计算邻接矩阵
    edges = set()
    for s in tri.simplices:
        for i in range(3):
            for j in range(i + 1, 3):
                edge = tuple(sorted((s[i], s[j])))
                edges.add(edge)

    # 构建稀疏矩阵
    rows, cols = zip(*list(edges))
    N = len(coordinates) 
    adjacency_matrix = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N))
    adjacency_matrix = adjacency_matrix + adjacency_matrix.T 
    adjacency_matrix[adjacency_matrix > 1] = 1 

    adata.obsm[add_key+'_adj'] = adjacency_matrix

def construct_knn_graph(adata, n_neighbors=6, obsm_key='spatial', add_key='Gs'):
    """
    构建KNN图并存储在adata对象中
    
    参数:
        adata: AnnData对象
        n_neighbors: 每个点的邻居数
        obsm_key: 存储坐标的obsm键
        add_key: 添加到adata中的键名前缀
        mode: 'connectivity'只返回邻接矩阵，'distance'返回距离矩阵
        
    返回:
        修改adata对象，添加邻接矩阵和距离矩阵
    """
    # 获取坐标
    coordinates = adata.obsm[obsm_key].copy()
    
    # 计算KNN
    nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean').fit(coordinates)
    adjacency_matrix = nbrs.kneighbors_graph(mode='connectivity')

    # 确保矩阵对称
    adjacency_matrix = adjacency_matrix.maximum(adjacency_matrix.T)
    
    # 存储结果
    adata.obsm[f'{add_key}_adj'] = adjacency_matrix
    
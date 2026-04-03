import scanpy as sc
import numpy as np
import pandas as pd
import ot
from . import SDMBench as sdmbench 
import matplotlib.pyplot as plt

def clustering(adata, use_rep='Gs_emb', n_clusters=7, radius=50, 
               refinement=False, start=0.1, end=2.0, increment=0.05, method='leiden'):
    
    if method=='leiden':
        res = search_res(adata, n_clusters, method='leiden', use_rep=use_rep, start=start, end=end, increment=increment)
        add_key_emb = use_rep + '_res' + f"{res:.2f}" # Gf_emb_res0.8 / Gf_emb_pca_res0.8
        sc.tl.leiden(adata, key_added=add_key_emb, random_state=0, resolution=res)
        adata.obs['emb_label'] = adata.obs[add_key_emb]
        print(f'clustering result saved in adata.obsm["{add_key_emb}"]')
    elif method == 'mclust':
        adata = mclust_R(adata, used_obsm=use_rep, num_cluster=n_clusters)
        adata.obs['emb_label'] = adata.obs['mclust']
        print(f'clustering result saved in adata.obs["mclust"]')
    elif method == "kmeans":
        # stMMR
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=n_clusters, random_state=1234).fit(np.nan_to_num(adata.obsm[use_rep]))
        adata.obs['kmeans'] = pd.Categorical(kmeans.labels_)
        adata.obs['emb_label'] = adata.obs['kmeans']
        print(f'clustering result saved in adata.obs["kmeans"]')

    if refinement:  
        new_type = refine_label(adata, radius, key='emb_label')
        # adata.obs[add_key_emb] = new_type 
        # adata.obs['refined_label'] = adata.obs[add_key_emb]
        adata.obs['refined_label'] = new_type

def refine_label(adata, radius=50, key=None):

    n_neigh = radius
    new_type = []
    old_type = adata.obs[key].values
    
    #calculate distance
    position = adata.obsm['spatial']
    distance = ot.dist(position, position, metric='euclidean')
           
    n_cell = distance.shape[0]
    
    for i in range(n_cell):
        vec  = distance[i, :]
        index = vec.argsort()
        neigh_type = []
        for j in range(1, n_neigh+1):
            neigh_type.append(old_type[index[j]])
        max_type = max(neigh_type, key=neigh_type.count)
        new_type.append(max_type)
        
    new_type = [str(i) for i in list(new_type)]    
    #adata.obs['label_refined'] = np.array(new_type)
    
    return new_type

def search_res(adata, n_clusters, method='leiden', use_rep='emb', start=0.1, end=3.0, increment=0.01):

    print('Searching resolution...')
    label = 0
    sc.pp.neighbors(adata, n_neighbors=50, use_rep=use_rep)
    for res in list(np.arange(start, end, increment)):
        # TODO：保证分辨率稳定
        # res = np.round(res, 2)
        if method == 'leiden':
           sc.tl.leiden(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
           print('resolution={}, cluster number={}'.format(res, count_unique))
        elif method == 'louvain':
           sc.tl.louvain(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['louvain']).louvain.unique()) 
           print('resolution={}, cluster number={}'.format(res, count_unique))
        if count_unique >= n_clusters:
            label = 1
            break

    assert label==1, "Resolution is not found. Please try bigger range or smaller step!." 
       
    return res    

def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='emb_pca', random_seed=1234):
    """\
    Clustering using the mclust algorithm.
    The parameters are the same as those in the R package mclust.
    """
    
    np.random.seed(random_seed)
    import rpy2.robjects as robjects
    robjects.r.library("mclust")

    import rpy2.robjects.numpy2ri
    rpy2.robjects.numpy2ri.activate()
    r_random_seed = robjects.r['set.seed']
    r_random_seed(random_seed)
    rmclust = robjects.r['Mclust']

    # df_data = pd.DataFrame(adata.obsm[used_obsm])
    # r_data = rpy2.robjects.pandas2ri.py2rpy(df_data)
    # res = rmclust(r_data, num_cluster, modelNames)
    res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)

    mclust_res = np.array(res[-2])
    # mclust_res = np.array(res['classification'])

    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')
    return adata

def cluster_summary(adata, label_keys, ground_truth_key=None, save_path = None, visualization = False, indecies=None):
    
    # evaluation
    df_metrices = []
    for label_key in label_keys:
        res = compute_indices(adata, ground_truth_key, label_key)
        df_metrices.append(res)

    column_names =['ARI','NMI','HOM','COM','CHAOS','PAS','ASW']
    df_metrices = pd.DataFrame(df_metrices, columns=column_names, index=label_keys)
    df_metrices = df_metrices.round(4)

    if save_path:
        df_metrices.to_csv(f'{save_path}/cluster_summary.csv')
        
    # visualization
    if visualization:
        label_keys.insert(0, ground_truth_key)
        for label_key in label_keys:

            if 'spatial' not in adata.uns:
                sc.pl.embedding(adata, basis="spatial", color=label_key, show=False)
            else:
                sc.pl.spatial(adata, color=label_key, show=False)
            if save_path:
                plt.savefig(f'{save_path}/{label_key}_spatial.png', dpi=300, bbox_inches='tight')

            sc.pl.umap(adata, color=label_key, show=False)
            if save_path:
                plt.savefig(f'{save_path}/{label_key}_umap.png', dpi=300, bbox_inches='tight')

    return df_metrices

def compute_indices(adata, ground_truth_key, label_key):
        
        ari=sdmbench.compute_ARI(adata,ground_truth_key,label_key)
        nmi=sdmbench.compute_NMI(adata, ground_truth_key,pred_key=label_key)
        hom=sdmbench.compute_HOM(adata,ground_truth_key,label_key)
        com=sdmbench.compute_COM(adata,ground_truth_key,label_key)
        chaos=sdmbench.compute_CHAOS(adata,label_key)
        pas=sdmbench.compute_PAS(adata,label_key,spatial_key='spatial')
        asw=sdmbench.compute_ASW(adata,label_key,spatial_key='spatial')
        # moranI, gearyC=sdmbench.marker_score(adata,ground_truth_key)
        res = [ari,nmi,hom,com,chaos,pas,asw]

        return res
import os
import argparse
import scanpy as sc
import pandas as pd
import numpy as np

from gstpro.pipeline import pipeline
from gstpro.utils import fix_seed, visualize
from gstpro.mydata import preprocess, construct_delaunay_graph
from gstpro.clustering import clustering, cluster_summary
from gstpro.configs import *

if __name__ == '__main__':
    ### setting
    parser = argparse.ArgumentParser(description='GSTpro', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset', type=str, default="Dataset1")
    parser.add_argument('--model', type=str, default="GSTpro")
    parser.add_argument('--expe', type=str, default="default")
    args = parser.parse_args()

    # 从 config.py 获取默认配置
    cfs_pp = DEFAULT_CONFIGS.copy()
    cfs_spec = get_specific_configs(args.dataset, args.model, args.expe)
    cfs_pp.update(cfs_spec)

    ### pipeline
    for idx, data_id in enumerate(cfs_pp['data_ids']):

        # message
        print(f"\n=============== Experiment {idx+1}: {data_id} ===============\n")

        # fix seed
        fix_seed(cfs_pp['seed'])
        save_prefix = cfs_pp['home_path'] + f'/{data_id}_'

        # load data
        if os.path.exists(cfs_pp['data_path'] + f'{data_id}_processed.h5ad'):
            print(f"Loading preprocessed data for {data_id}...")
            adata = sc.read_h5ad(cfs_pp['data_path'] + f'{data_id}_processed.h5ad')
        else:
            print(f"Processing data for {data_id}...")
            adata = sc.read_h5ad(cfs_pp['data_path'] + f'{data_id}.h5ad')
            preprocess(adata)
            construct_delaunay_graph(adata, obsm_key = 'spatial')
            adata.write(cfs_pp['data_path'] + f'{data_id}_processed.h5ad')

        # train model and inference
        pp_x = pipeline(
            featues =  adata.obsm['X_pca'],
            adjencacy = adata.obsm['Gs_adj'],
            configs = cfs_pp,
            save_prefix = save_prefix,
        )

        TrainResults = pp_x.train()
        TrainResults.plot(save_path = save_prefix + 'losses_record.png')

        InferenceResults = pp_x.inference()

        # clustering
        if not 'n_cluster' in cfs_pp:
            if 'ground_truth' in adata.obs:
                cfs_pp['n_cluster'] = adata.obs["ground_truth"].nunique()

        adata.obsm['emb'] = InferenceResults
        emb = pd.DataFrame(adata.obsm['emb'], index=adata.obs.index)
        emb.to_csv(save_prefix  + 'emb.csv', index=True)

        n_clusters = cfs_pp['n_cluster']
        clustering(adata, use_rep='emb', n_clusters=n_clusters, method='mclust', radius=50, refinement=True)
        adata.obs['mclust'] = adata.obs['emb_label'].copy()
        adata.obs['mclustR'] = adata.obs['refined_label'].copy()

        label_keys = ['mclust', 'mclustR']
        cluRes = pd.DataFrame(adata.obs[label_keys], index=adata.obs.index, columns=label_keys)
        cluRes.to_csv(save_prefix + 'mclust_results.csv')

        # evaluate
        df_metrices = []
        adata_filtered = adata[~pd.isnull(adata.obs['ground_truth'])].copy()

        for label_key in label_keys:
            res = cluster_summary(adata_filtered, [label_key], ground_truth_key='ground_truth')
            df_metrices.append(res.values.tolist()[0])

        df_metrices = pd.DataFrame(np.stack(df_metrices, axis=0),
                                    index = label_keys,
                                    columns = ['ARI','NMI','HOM','COM','CHAOS','PAS','ASW'])
        df_metrices.to_csv(save_prefix + 'mclust_metrices.csv')
        visualize(adata_filtered, label_keys, df_metrices, cfs_pp['data_name'], save_path = save_prefix + 'mclust_results.pdf')

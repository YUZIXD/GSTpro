import os
import random
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt

import torch
import torch.backends.cudnn as cudnn
import dgl

def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8' 

def build_masks(num_nodes, split_ratios=(0.7, 0.3), seed=1234):
    
    fix_seed(seed)
    shuffle_samples = [i for i in range(num_nodes)]
    random.shuffle(shuffle_samples)

    train_mask = torch.BoolTensor(np.full(num_nodes,False))
    val_mask = torch.BoolTensor(np.full(num_nodes,False))
    mask_counts = [round(split_ratio*num_nodes) for split_ratio in split_ratios]

    train_mask[shuffle_samples[:mask_counts[0]]] = True
    val_mask[shuffle_samples[mask_counts[0]:(mask_counts[0]+mask_counts[1])]] = True

    masks = (train_mask, val_mask)
    return masks

def shuffle_feature(feature, seed=1234):

    fix_seed(seed)
    shuf_idx = np.random.permutation(feature.shape[0])
    shuf_feat = feature[shuf_idx, :]

    return shuf_feat 

def drop_feature(x, drop_prob=0.2):
    drop_prob = torch.tensor(drop_prob, device=x.device)
    drop_mask = torch.empty(
        (x.size(1), ),
        dtype=torch.float32,
        device=x.device).uniform_(0, 1) < drop_prob
    x = x.clone()
    x[:, drop_mask] = 0
    return x

def drop_edge(graph, drop_prob=0.4):
    drop_prob = torch.tensor(drop_prob)
    edge_mask = torch.bernoulli(torch.ones(graph.number_of_edges()) * (1 - drop_prob)).bool()
    graph = dgl.edge_subgraph(graph, edge_mask, relabel_nodes=False)
    return graph

def visualize(adata, label_keys=['mclust', 'mclustR'], df_metrics=None, data_name='Vis_DLPFC', 
              figsize=(7, 3), invert_x = False, invert_y = False,
              show_fig = True, save_path = None):
        
        if data_name in ['osmFish_Cortex']:
            figsize=(7, 5)
        elif data_name in ['STARmap_Cortex']:
            figsize=(10, 3)
        elif data_name in ['StereoSeq_Embryo']:
            invert_y = True

        if df_metrics is not None:
            missing_keys = [key for key in label_keys if key not in df_metrics.index]
            if missing_keys:
                raise ValueError(
                    f"Label keys {missing_keys} not found in df_metrics index. "
                    f"Available index: {df_metrics.index.tolist()}. "
                    "Please check the input data."
                )

        fig, axs = plt.subplots(1, 2,figsize=figsize, constrained_layout=True)
        for idx in range(len(label_keys)):
            label_key = label_keys[idx]
            ax = axs[idx]

            if 'spatial' not in adata.uns:
                sc.pl.embedding(adata, basis="spatial", color=label_key, show=False, ax=ax, size=30)
            else:
                sc.pl.spatial(adata, color=label_key, show=False, ax=ax)

            if invert_x:
                ax.invert_xaxis()
            if invert_y:
                ax.invert_yaxis()

            if df_metrics is not None:
                nmi = df_metrics.loc[label_key,'NMI']
                ari = df_metrics.loc[label_key,'ARI']
                ax.set_title(f'{label_key}\n(NMI = {nmi:.4f}, ARI = {ari:.4f})')

        if save_path:
            try:
                fig.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Figure saved to {save_path}")
            except Exception as e:
                print(f"Error saving figure: {e}")

        if show_fig:
            plt.show()
        else:
            plt.close(fig)

        return fig
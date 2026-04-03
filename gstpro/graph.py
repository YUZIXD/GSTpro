import numpy as np
import torch
import dgl

def build_DGL_graph(feat, adj):
    
    # build graph
    # rows, cols = sp.csr_matrix(adj).nonzero()
    rows, cols = adj.nonzero()
    indices = np.stack([rows, cols], axis=0)
    edge_index = torch.tensor(indices, dtype=torch.long)
    num_nodes =  feat.shape[0]

    graph = dgl.graph((edge_index[0],edge_index[1]), num_nodes=num_nodes)
    graph.ndata['x'] = torch.tensor(feat.copy(), dtype=torch.float)

    return graph

def preprocess_adjencacy(adj):
    identity_matrix = np.eye(adj.shape[0])
    identity_matrix_sparse = sparse.csr_matrix(identity_matrix)
    adj = adj + identity_matrix_sparse
    adj = adj.minimum(1) 
    return adj

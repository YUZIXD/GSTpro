import torch
import torch.nn.functional as F
from dgl.nn import GraphConv
from dgl.nn.pytorch.glob import AvgPooling
import torch.nn as nn

def build_model(model_name, model_config):
    if model_name == 'GSTpro':
        model = GSTpro(
            model_config['in_size'], model_config['hid_size'], model_config['out_size'], 
            model_config['dropout'],
            )
    return model

class Discriminator(nn.Module):
    def __init__(self, n_h):
        super(Discriminator, self).__init__()
        self.f_k = nn.Bilinear(n_h, n_h, 1)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Bilinear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, c, h_pl, h_mi, s_bias1=None, s_bias2=None):
        c_x = c.expand_as(h_pl)  

        sc_1 = self.f_k(h_pl, c_x)
        sc_2 = self.f_k(h_mi, c_x)

        if s_bias1 is not None:
            sc_1 += s_bias1
        if s_bias2 is not None:
            sc_2 += s_bias2

        return sc_1, sc_2

class MLP(nn.Module):
    def __init__(self, in_ft, out_ft, hid_ft=None):
        super(MLP, self).__init__()
        if hid_ft is None:
            self.ffn = nn.Sequential(
                nn.Linear(in_ft, out_ft),
                nn.ReLU(),
                nn.Linear(out_ft, out_ft),
                # nn.ReLU(),
                # nn.Linear(out_ft, out_ft),
                # nn.PReLU()
            )
        else:
            self.ffn = nn.Sequential(
                nn.Linear(in_ft, hid_ft),
                nn.ReLU(),
                nn.Linear(hid_ft, out_ft),
                # nn.ReLU(),
                # nn.Linear(out_ft, out_ft),
                # nn.PReLU()
            )
        # self.linear_shortcut = nn.Linear(in_ft, out_ft)

    def forward(self, x):
        # x = F.dropout(x, 0.2, self.training)
        # return self.ffn(x) + self.linear_shortcut(x)
        return self.ffn(x) 

class GSTpro(nn.Module):
    def __init__(self, in_size, hid_size, out_size, dropout=0.4):
        super(GSTpro, self).__init__()
        self.dropout_feat = dropout

        self.encoder = GraphConv(in_size, hid_size, allow_zero_in_degree=True)
        self.decoder = GraphConv(hid_size, out_size, allow_zero_in_degree=True)

        self.mlp = MLP(hid_size, hid_size)
        self.disc = Discriminator(hid_size)
        self.pooling = AvgPooling()
        self.act_fn = nn.Sigmoid()

    def forward(self, graphs, feat_a, feat_s):

        # Semantic
        x_a = F.dropout(feat_a, self.dropout_feat, self.training) # augmented feature
        x_s = F.dropout(feat_s, self.dropout_feat, self.training) # shuffled feature
        
        # GNN
        h_list = []
        c_list = []
        recon_x_list = []
        recon_g_list = None
        for idx in range(len(graphs)):
            graph = graphs[idx]

            # Encoder
            h_a = self.encoder(graph, x_a)

            # Decoder
            recon_x = self.decoder(graph, F.relu(h_a))
            # recon_g = self.innerProductDecoder(F.relu(h_a))

            # Data augmentation
            h_s = self.encoder(graph, x_s)

            # Pooling
            emb_a = self.mlp(F.relu(h_a))
            emb_s = self.mlp(F.relu(h_s))

            g_a = self.act_fn(self.pooling(graph, emb_a))
            # g_s = self.act_fn(self.pooling(graph, emb_s))

            # Discriminator
            sc_1, sc_2 = self.disc(g_a, emb_a, emb_s) 
            # sc_3, sc_4 = self.disc(g_s, emb_s, emb_a) 
            # logits = torch.cat((sc_1, sc_3, sc_2, sc_4))
            logits = torch.cat((sc_1, sc_2))

            # Store
            h_list.append(h_a)
            c_list.append(logits)
            recon_x_list.append(recon_x)
            # recon_g_list.append(recon_g)

        return h_list, c_list, recon_x_list, recon_g_list
    
    def get_single_emb(self, graph, feature):
        # Semantic
        x = feature

        # Encoder
        h = self.encoder(graph, x)

        return h


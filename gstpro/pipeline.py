
import pandas as pd
import torch

import time
from tqdm.auto import tqdm

from .utils import fix_seed, build_masks, shuffle_feature, drop_feature, drop_edge
from .model import build_model
from .train import TrainResults
from .graph import build_DGL_graph, preprocess_adjencacy
from .loss import recon_x_loss, contrast_loss

class pipeline():
    def __init__(self, 
        featues, adjencacy, 
        configs = None,
        save_prefix = None,
        ):

        self.num_nodes = featues.shape[0]
        self.num_features = featues.shape[1]

        self.seed = configs['seed']
        self.num_epochs = configs['num_epochs']
        self.lr_scheduler = configs['lr_scheduler']
        self.learning_rate = configs['learning_rate']
        self.patience = configs['patience']
        self.save_prefix = save_prefix

        self.model_name = configs['model_name']
        self.model_config = {
            'in_size': configs['in_size'] if configs['in_size'] == self.num_features else self.num_features,  
            'hid_size': configs['hid_size'] ,
            'out_size': configs['out_size'] if configs['out_size'] == self.num_features else self.num_features,
            'dropout': configs['dropout'], 
        }

        self.cont_cf = configs['cont_cf']
        self.simi_cf = configs['simi_cf']
        self.recon_x_cf = configs['recon_x_cf']
        
        self.drop_feat_ratio = configs['drop_feat_ratio']
        self.drop_edge_ratio = configs['drop_edge_ratio']

        # device
        if 'cuda:' in configs['device']:
            idx = int(configs['device'].split(':')[1])
            torch.cuda.set_device(idx)
            self.device = torch.device(configs['device']) 
        else:
            self.device = torch.device('cpu')

        # seed
        fix_seed(self.seed)

        # build graph
        print('Loading graph...\n')
        process_adj = preprocess_adjencacy(adjencacy)
        self.graph = build_DGL_graph(feat = featues, adj = process_adj).to(self.device)

        # build mask
        masks = build_masks(self.num_nodes)
        self.masks = (masks[0].to(self.device), masks[1].to(self.device))

        # build model
        print('building model...\n')
        model = build_model(self.model_name, self.model_config)
        self.model = model.to(self.device)
        
        # Input
        self.feature = torch.tensor(featues.copy(), dtype=torch.float).to(self.device)
        self.shuf_feature = shuffle_feature(self.feature, seed=self.seed).to(self.device)

    def model_forward(self):

        h_list, c_list, recon_x_list = self.model([self.graphs_aug], self.feat_aug, self.shuf_feat_aug)
        h_list2, c_list2, recon_x_list2 = self.model([self.graphs_aug2], self.feat_aug, self.shuf_feat_aug)
         
        recon_x_list = [recon_x_list[0], recon_x_list2[0]]
        c_list = [c_list[0], c_list2[0]]
        h_list = [h_list[0], h_list2[0]]

        return h_list, recon_x_list, c_list

    def calculate_extra_loss(self):

        h_list = self.h_list
        loss_inter = torch.tensor(0.0, device=self.device)

        for idx_o in range(len(h_list)-1):
            for idx_i in range(idx_o+1, len(h_list)):
                loss_inter += contrast_loss(h_list[idx_o], h_list[idx_i], self.masks[0], 'Cosine')

        return loss_inter
    
    def train(self):
        
        print('training model...\n')
        
        # Define optimizer
        optimizer = torch.optim.Adam(self.model.parameters(), self.learning_rate, weight_decay=5e-4)
        if self.lr_scheduler:
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

        # records
        best_val_loss = float('inf')
        best_epoch = 0
        epochs_no_improve = 0
        start_time = time.time()
        loss_records = {
            'train_losses': [],
            'val_losses': [],
            'reconx_losses': [],
            'cont_losses': [],
            'simi_losses': [],
        }

        # Training loop
        for epoch in tqdm(range(self.num_epochs), desc='Training model'):
            
            self.epoch = epoch
            epoch_start_time = time.time()
            self.model.train()
            optimizer.zero_grad()

            # Data augmentation
            self.feat_aug = drop_feature(self.feature, drop_prob=self.drop_feat_ratio).to(self.device)
            self.shuf_feat_aug = drop_feature(self.shuf_feature, drop_prob=self.drop_feat_ratio).to(self.device)
            self.graphs_aug = drop_edge(self.graph, drop_prob=self.drop_edge_ratio)
            self.graphs_aug2 = drop_edge(self.graph, drop_prob=self.drop_edge_ratio)

            # Forward pass
            self.h_list, self.recon_x_list, self.c_list = self.model_forward()

            # reconstruction loss for node features
            loss_x = recon_x_loss(self.recon_x_list, self.feature, self.masks[0])

            # contrast loss for data augmentation
            loss_cont = torch.tensor(0.0, device=self.device)
            if self.c_list is not None:
                for idx in range(len(self.c_list)):
                    loss_cont += contrast_loss(self.c_list[idx], None, self.masks[0], 'BCE')

            # similarity loss
            loss_simi = torch.tensor(0.0, device=self.device)
            if self.h_list is not None:
                for idx_o in range(len(self.h_list)-1):
                    for idx_i in range(idx_o+1, len(self.h_list)):
                        loss_simi += contrast_loss(self.h_list[idx_o], self.h_list[idx_i], self.masks[0], 'Cosine')
            
            # total loss
            loss = loss_x*self.recon_x_cf + \
                loss_cont*self.cont_cf + \
                loss_simi*self.simi_cf

            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Evaluate
            eval_loss = self.evaluate()
            
            # records losses
            loss_records['train_losses'].append(loss.detach().cpu().numpy())
            loss_records['val_losses'].append(eval_loss.detach().cpu().numpy())
            loss_records['reconx_losses'].append(loss_x.detach().cpu().numpy()*self.recon_x_cf)
            loss_records['cont_losses'].append(loss_cont.detach().cpu().numpy()*self.cont_cf)
            loss_records['simi_losses'].append(loss_simi.detach().cpu().numpy()*self.simi_cf)

            # best model
            if eval_loss < best_val_loss:
                best_val_loss = eval_loss
                best_epoch = epoch
                epochs_no_improve = 0
                if self.save_prefix is not None:
                    model_dict_name = self.save_prefix + 'best_model.pt'
                    torch.save(self.model.state_dict(), model_dict_name)
            else:
                epochs_no_improve += 1
                if epochs_no_improve == self.patience:
                    print('Early stopping triggered!, no improvement in val loss for {} epochs'.format(self.patience))
                    break

            print(f"Epoch {epoch+1:05d} | Train Loss: {loss.item():.4f} | Eval Loss: {eval_loss:.4f} | Time: {time.time() - epoch_start_time:.2f}s")
            if self.lr_scheduler:
                scheduler.step()
            
        # updated
        self.model = self.load_best_model()
        self.loss_records = loss_records
        TrainRes = TrainResults(loss_records, best_epoch, epoch + 1, time.time() - start_time)

        return TrainRes

    def evaluate(self):
        
        self.model.eval()
        with torch.no_grad():
            # Forward pass
            self.h_list, self.recon_x_list, self.c_list = self.model_forward()
                
        # reconstruction loss for node features
        loss_x = recon_x_loss(self.recon_x_list, self.feature, self.masks[1])

        # contrast loss for data augmentation
        loss_cont = torch.tensor(0.0, device=self.device)
        if self.c_list is not None:
            for idx in range(len(self.c_list)):
                loss_cont += contrast_loss(self.c_list[idx], None, self.masks[1], 'BCE')

        # similarity loss
        loss_simi = torch.tensor(0.0, device=self.device)
        if self.h_list is not None:
            for idx_o in range(len(self.h_list)-1):
                for idx_i in range(idx_o+1, len(self.h_list)):
                    loss_simi += contrast_loss(self.h_list[idx_o], self.h_list[idx_i], self.masks[1], 'Cosine')

        # total loss
        loss = loss_x*self.recon_x_cf + \
                loss_cont*self.cont_cf + \
                loss_simi*self.simi_cf
             
        return loss

    def inference(self):

        print('model inference...')
        self.model.eval()
        with torch.no_grad():
            emb = self.model.get_single_emb(self.graph, self.feature)

        print('saving results...')
        emb = emb.squeeze().detach().cpu().numpy()

        if self.save_prefix is not None:
            df_emb = pd.DataFrame(emb)
            emb_path = self.save_prefix  + 'emb.csv'
            df_emb.to_csv(emb_path, index=False)
            print('Saved embeddings to {}'.format(emb_path))

        return emb

    def load_best_model(self):
        if self.save_prefix is not None:
            model_dict_name = self.save_prefix + 'best_model.pt'
            if self.model is None:
                print('Building model from scratch')
                model = build_model(self.model_name, self.model_config)
            else:
                model = self.model

            model.load_state_dict(torch.load(model_dict_name))
            print('Loaded best model from {}'.format(model_dict_name))
            
        else:
            print('No model path specified, cannot load best model')

        return model
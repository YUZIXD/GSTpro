import torch
import torch.nn as nn
import torch.nn.functional as F

def recon_x_loss(inputs, target, mask):
    if inputs is None:
        return torch.tensor(0.0, device=mask.device)
        
    loss_list = []
    for idx in range(len(inputs)):
        loss = mse_loss(
            input = inputs[idx].squeeze()[mask], 
            target = target[mask], 
            )
        loss_list.append(loss)

    return sum(loss_list)

def contrast_loss(h1, h2, mask, loss_type):

    if h1 is None:
        return torch.tensor(0.0, device=mask.device)

    if loss_type == 'Cosine':
        inputs = [input.squeeze()[mask] for input in [h1, h2]]
        loss = cosine_similarity_loss(inputs[0], inputs[1])

    elif loss_type == 'BCE':
        num_nodes = mask.size(0)
        num_repeat = int(h1.size(0) / num_nodes)
        
        tg1 = torch.ones(int(num_nodes*num_repeat/2))
        tg2 = torch.zeros(int(num_nodes*num_repeat/2))
        targets = torch.cat((tg1, tg2)).to(mask.device)

        mask_repeat = mask.repeat(num_repeat, 1).view(-1) 

        inputs = [input.squeeze()[mask_repeat] for input in [h1, targets]]
        loss = BCE_loss(inputs[0], inputs[1]) 

    return loss

############

def mse_loss(input, target):
    loss_fcn = nn.MSELoss()
    loss = loss_fcn(input, target)
    return loss

def BCE_loss(input, target):
    loss_fcn = nn.BCEWithLogitsLoss()
    loss = loss_fcn(input, target)
    return loss

def cosine_similarity_loss(h1, h2):
    '''cosine similarity loss: refer to GPT4o'''
    targets = torch.ones(h1.size(0), device=h1.device)
    loss = F.cosine_embedding_loss(h1, h2, targets)
    return loss 

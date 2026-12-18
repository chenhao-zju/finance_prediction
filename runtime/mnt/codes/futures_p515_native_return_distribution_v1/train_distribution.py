"""Fit a moment head and an ordered return distribution on the same patch trunk."""
import numpy as np
import torch
from torch import nn

import replay_full as full

patch = full.patch
CUTS = np.array([-2.,-1.,-.5,-.15,.15,.5,1.,2.])
BINS = len(CUTS)+1


def categories(target,weight):
    code=np.searchsorted(CUTS,target,side='right')
    bound=np.r_[-3.,CUTS,3.]
    default=(bound[1:]+bound[:-1])/2.
    mass=np.bincount(code,weights=weight,minlength=BINS)
    center=np.divide(np.bincount(code,weights=weight*target,minlength=BINS),
                     mass,out=default,where=mass>0.)
    assert np.all((center>=bound[:-1]-1.e-9)&(center<=bound[1:]+1.e-9))
    return code,center


def train(x,board,target,weight,product,device):
    classes,center=categories(target,weight)
    torch.manual_seed(480)
    model=patch.PatchNet(x.shape[1]).to(device)
    previous=model.readout[-1]
    head=nn.Linear(previous.in_features,BINS+1).to(device)
    with torch.no_grad():
        head.weight[0].copy_(previous.weight[0])
        head.bias[0].copy_(previous.bias[0])
        head.bias[1:].zero_()
    model.readout[-1]=head
    adam=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.035)
    rng=np.random.default_rng(480)
    steps=(len(x)+patch.BATCH-1)//patch.BATCH
    for epoch in range(patch.EPOCHS):
        adam.param_groups[0]['lr']=.0017*(.85**epoch)
        for ix in full.batches(len(x),steps,patch.BATCH,rng):
            f=model(patch.put(x[ix],device),patch.put(product[ix],device,torch.long),
                    patch.put(board[ix],device)).reshape(-1,BINS+1)
            y=patch.put(target[ix],device,torch.float32)
            labels=patch.put(classes[ix],device,torch.long)
            cost=patch.put(weight[ix],device,torch.float32)
            ce=nn.functional.cross_entropy(f[:,1:],labels,reduction='none')
            loss=((f[:,0]-y).square().add(.25*ce)*cost).mean()
            adam.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            adam.step()
    return model.eval(),center,steps*patch.EPOCHS


@torch.no_grad()
def predict(model,x,board,keys,center,device):
    f=model(patch.put(x,device),patch.put(keys%64,device,torch.long),
            patch.put(board,device)).reshape(-1,BINS+1)
    probability=torch.softmax(f[:,1:],dim=1)
    mean=probability@patch.put(center,device,torch.float32)
    # Equal-magnitude directional control. The center bin contributes zero.
    sign=probability[:,5:].sum(dim=1)-probability[:,:4].sum(dim=1)
    return torch.stack((f[:,0].clamp(-2.,2.),mean.clamp(-2.,2.),sign),dim=1).cpu().numpy()

"""Paired full-data supervision of endpoint and within-label path shape."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from train_clock_heads import FrozenMixer, decode, inputs, patch, categories, BINS
import replay_full as full

AUX=2


class PathAdapter(nn.Module):
    def __init__(self,hidden,windows):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(14,16),nn.LayerNorm(16),nn.SiLU())
        self.body=nn.Sequential(nn.Linear(hidden+windows*16,64),nn.LayerNorm(64),nn.SiLU())
        self.output=nn.Linear(64,BINS+1+AUX)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,hidden,board):
        valid=torch.isfinite(board[:,:,0,None])
        source=torch.where(valid,board,torch.zeros_like(board)).float()
        tokens=self.embed(torch.cat((source.clamp(-8.,8.),valid.float()),dim=2))*valid
        return self.output(self.body(torch.cat((hidden,tokens.flatten(start_dim=1)),dim=1)))


def train(raw,boards,rows,mean,width,target,cost,keys,shapes,steps,device,checkpoint,assess):
    bins,center=categories(target,cost)
    np.testing.assert_array_equal(center,checkpoint['center'])
    torch.manual_seed(480)
    model=FrozenMixer(2*(raw.shape[1]-2)).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval().requires_grad_(False)
    first=PathAdapter(model.readout[-1].in_features,boards.shape[1]).to(device)
    arms=(first,deepcopy(first),deepcopy(first))
    opts=[torch.optim.AdamW(arm.parameters(),lr=.0017,weight_decay=.035) for arm in arms]
    rng=np.random.default_rng(480)
    for _ in range(4):
        rng.permutation(len(rows))
    signs=np.where(full.BASE.hash_keys(keys^np.int64(810548))>>np.uint64(63),-1.,1.).astype(np.float32)
    assess(0,model,arms,opts,center)
    batches=np.array_split(rng.permutation(len(rows)),steps)
    assert batches[-1].size>0 and batches[0].size-batches[-1].size<=1
    for j,ix in enumerate(batches):
        at=rows[ix]
        level=j//(steps//patch.EPOCHS)
        batch=inputs(raw[at],boards[at],keys[ix]%64,mean,width,device)
        with torch.no_grad():
            hidden,base=model.hidden(*batch)
        labels=patch.put(bins[ix],device,torch.long)
        y=patch.put(target[ix],device,torch.float32)
        weight=patch.put(cost[ix],device,torch.float32)
        natural=patch.put(shapes[ix],device,torch.float32)
        scrambled=natural*patch.put(signs[ix,None],device)
        for model_id,(head,optimizer) in enumerate(zip(arms,opts)):
            optimizer.param_groups[0]['lr']=.0017*(.85**level)
            raw_head=head(hidden,batch[-1])
            primary=base+raw_head[:,:BINS+1]
            categorical=nn.functional.cross_entropy(primary[:,1:],labels,reduction='none')
            value=(primary[:,0]-y).square()+.25*categorical
            if model_id:
                aux=natural if model_id==1 else scrambled
                value=value+.25*(raw_head[:,BINS+1:]-aux).square().mean(dim=1)
            objective=(weight*value).mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(head.parameters(),2.)
            optimizer.step()
    assert all({int(s['step'].item()) for s in opt.state.values()}=={steps} for opt in opts)
    assess(1,model,arms,opts,center)
    return center,(batches[-1].size,batches[0].size),int(np.count_nonzero(signs>0))

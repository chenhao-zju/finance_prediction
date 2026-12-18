"""Fit equal-budget residual expert heads on a frozen full-data mixer."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

import replay_full as full
from train_mixing import MixedPatch, categories, BINS

patch = full.patch
EXPERTS = 4


def clock_group(keys):
    minute = (keys//64)%1440
    night = (minute<480)|(minute>=1080)
    return np.select((night,minute<660,minute<810),(0,1,2),default=3).astype(np.int64)


class FrozenMixer(MixedPatch):
    def hidden(self,x,ids,board):
        core = self.context(torch.cat((x,self.product(ids)),dim=1))
        mask = torch.isfinite(board[:,:,0])
        valid = mask[:,:,None]
        value = self.patch(torch.where(valid,board,torch.zeros_like(board)).float())+self.position
        sequence = (value*valid).transpose(1,2)
        value = value+self.time_mix(sequence).transpose(1,2)
        value = value+self.channel_mix(value)
        logits = (self.query(core)[:,None,:]*self.key(value)).sum(dim=-1)/4.
        distribution = torch.softmax(logits.masked_fill(~mask,-1.e4),dim=1)*mask
        weighted = (value*distribution[:,:,None]).sum(dim=1)
        average = (value*valid).sum(dim=1)/mask.sum(dim=1,keepdim=True).clamp_min(1)
        linear,norm,activation,readout = self.readout
        hidden = activation(norm(linear(torch.cat((core,weighted,average),dim=1))))
        return hidden,readout(hidden)


class ResidualExperts(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width+EXPERTS,EXPERTS)
        self.experts = nn.Linear(width,EXPERTS*(BINS+1))
        nn.init.zeros_(self.gate.weight[:,width:])
        nn.init.zeros_(self.experts.weight)
        nn.init.zeros_(self.experts.bias)

    def forward(self,hidden,clock):
        z = self.norm(hidden)
        weights = self.gate(torch.cat((z,clock),dim=1)).softmax(dim=1)
        values = self.experts(z).reshape(-1,EXPERTS,BINS+1)
        return (weights[:,:,None]*values).sum(dim=1)


def torch_clock(groups,device):
    index = patch.put(groups,device,torch.long)
    return nn.functional.one_hot(index,num_classes=EXPERTS).to(torch.float32)


def inputs(raw,boards,ids,mean,width,device):
    return (patch.put(patch.xdata(raw,mean,width),device),
            patch.put(ids,device,torch.long),patch.put(boards,device))


def decode(prediction,center):
    probability = prediction[:,1:].softmax(dim=1)
    mean = probability@center
    sign = probability[:,5:].sum(dim=1)-probability[:,:4].sum(dim=1)
    return torch.stack((prediction[:,0].clamp(-2.,2.),mean.clamp(-2.,2.),sign),dim=1).cpu().numpy()


def train(raw,boards,rows,mean,width,target,cost,keys,steps,device,checkpoint,assess):
    bins,center = categories(target,cost)
    np.testing.assert_array_equal(center,checkpoint['center'])
    torch.manual_seed(480)
    model = FrozenMixer(2*(raw.shape[1]-2)).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval().requires_grad_(False)
    expert = ResidualExperts(model.readout[-1].in_features).to(device)
    arms = (expert,deepcopy(expert))
    optimizers = tuple(torch.optim.AdamW(head.parameters(),lr=.0017,weight_decay=.035) for head in arms)
    rng = np.random.default_rng(480)
    for _ in range(4):
        rng.permutation(len(rows))
    assess(0,model,arms,optimizers,center)
    batches = np.array_split(rng.permutation(len(rows)),steps)
    assert batches[-1].size>0 and batches[0].size-batches[-1].size<=1
    groups = clock_group(keys)
    for j,ix in enumerate(batches):
        level = j//(steps//patch.EPOCHS)
        r = rows[ix]
        with torch.no_grad():
            hidden,base = model.hidden(*inputs(raw[r],boards[r],keys[ix]%64,mean,width,device))
        clock = torch_clock(groups[ix],device)
        y = patch.put(target[ix],device,torch.float32)
        labels = patch.put(bins[ix],device,torch.long)
        weight = patch.put(cost[ix],device,torch.float32)
        for head,opt,context in zip(arms,optimizers,(torch.zeros_like(clock),clock)):
            opt.param_groups[0]['lr'] = .0017*(.85**level)
            logits = base+head(hidden,context)
            auxiliary = nn.functional.cross_entropy(logits[:,1:],labels,reduction='none')
            loss = (weight*((logits[:,0]-y).square()+.25*auxiliary)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),2.)
            opt.step()
    assert all({int(s['step'].item()) for s in opt.state.values()}=={steps} for opt in optimizers)
    assess(1,model,arms,optimizers,center)
    return center,(batches[-1].size,batches[0].size),np.bincount(groups,minlength=EXPERTS)

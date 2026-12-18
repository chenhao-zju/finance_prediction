"""Add a masked residual mixer along the ordered historical windows."""
import numpy as np
import torch
from torch import nn

import replay_full as full
from train_distribution import BINS,categories,predict

patch=full.patch


class MixedPatch(patch.PatchNet):
    def __init__(self,width):
        super().__init__(width)
        previous=self.readout[-1]
        head=nn.Linear(previous.in_features,BINS+1)
        with torch.no_grad():
            head.weight[0].copy_(previous.weight[0])
            head.bias[0].copy_(previous.bias[0])
            head.bias[1:].zero_()
        self.readout[-1]=head
        count=self.position.shape[0]
        self.time_mix=nn.Linear(count,count,bias=False)
        self.channel_mix=nn.Sequential(nn.LayerNorm(20),nn.Linear(20,40),nn.SiLU(),nn.Linear(40,20))
        nn.init.zeros_(self.time_mix.weight)
        nn.init.zeros_(self.channel_mix[-1].weight)
        nn.init.zeros_(self.channel_mix[-1].bias)
        self.diagonal_only=False

    def forward(self,x,ids,patch=None):
        core=self.context(torch.cat((x,self.product(ids)),dim=1))
        if patch is None:
            return self.readout(torch.cat((core,core.new_zeros((len(x),40))),dim=1)).flatten()
        mask=torch.isfinite(patch[:,:,0])
        valid=mask[:,:,None]
        value=self.patch(torch.where(valid,patch,torch.zeros_like(patch)).float())+self.position
        sequence=(value*valid).transpose(1,2)
        if self.diagonal_only:
            time=(sequence*self.time_mix.weight.diagonal()).transpose(1,2)
        else:
            time=self.time_mix(sequence).transpose(1,2)
        value=value+time
        value=value+self.channel_mix(value)
        logits=(self.query(core)[:,None,:]*self.key(value)).sum(dim=-1)/4.
        weight=torch.softmax(logits.masked_fill(~mask,-1.e4),dim=1)*mask
        weighted=(value*weight[:,:,None]).sum(dim=1)
        average=(value*valid).sum(dim=1)/mask.sum(dim=1,keepdim=True).clamp_min(1)
        return self.readout(torch.cat((core,weighted,average),dim=1)).flatten()


def train(x,board,target,weight,product,device):
    classes,center=categories(target,weight)
    torch.manual_seed(480)
    model=MixedPatch(x.shape[1]).to(device)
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

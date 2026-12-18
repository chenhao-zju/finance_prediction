"""Match neural update budgets while varying native label density and path order."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

import replay_dense as dense


BASE = dense.sparse
SAMPLE = 16
BATCH = 8192
EPOCHS = 4
WINDOWS = ((0,4),(4,8),(8,16),(16,32),*BASE.WINDOWS)
ARMS = ('sparse_context','dense_context','dense_shuffled','dense_ordered')


class PatchNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.product = nn.Embedding(64,8)
        self.context = nn.Sequential(nn.Linear(width+8,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.patch = nn.Sequential(nn.Linear(13,20),nn.LayerNorm(20),nn.SiLU())
        self.position = nn.Parameter(torch.zeros(len(WINDOWS),20))
        self.key = nn.Linear(20,16)
        self.query = nn.Linear(32,16)
        self.readout = nn.Sequential(nn.Linear(72,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,1))
        nn.init.normal_(self.position,std=.05)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self,x,ids,patch=None):
        core = self.context(torch.cat((x,self.product(ids)),dim=1))
        if patch is None:
            features = core.new_zeros((len(x),40))
        else:
            mask = torch.isfinite(patch[:,:,0])
            context = self.patch(torch.where(mask[:,:,None],patch,torch.zeros_like(patch)).float())+self.position
            logits = (self.query(core)[:,None,:]*self.key(context)).sum(dim=-1)/4.
            importance = torch.softmax(logits.masked_fill(~mask,-1.e4),dim=1)*mask
            weighted = (context*importance[:,:,None]).sum(dim=1)
            average = (context*mask[:,:,None]).sum(dim=1)/mask.sum(dim=1,keepdim=True).clamp_min(1)
            features = torch.cat((weighted,average),dim=1)
        return self.readout(torch.cat((core,features),dim=1)).flatten()


def controls(keys):
    return np.column_stack([((BASE.hash_keys(keys^np.int64(480107+727*i))>>np.uint64(63))==0)
                            for i in range(len(WINDOWS))])


def put(a,device,dtype=None):
    return torch.as_tensor(a,device=device,dtype=dtype)


def scramble(patch,sign):
    if sign is None:
        return patch
    return torch.cat((patch[:,:,:9],patch[:,:,9:]*sign[:,:,None]),dim=2)


def xdata(x,mean,width):
    value = (x[:,2:]-mean)/width
    return np.column_stack((np.nan_to_num(value,nan=0.).clip(-8.,8.),np.isfinite(value))).astype(np.float32)


def train(raw,patch,target,cost,sign,ids,updates,mode,device):
    data = put(raw,device)
    ids = put(ids,device,torch.long)
    target = put(target,device,torch.float32)
    weight = put(cost,device,torch.float32)
    board = put(patch,device) if mode>=2 else None
    flip = put(np.where(sign,1.,-1.).astype(np.float16),device) if mode==2 else None
    torch.manual_seed(480)
    model = PatchNet(data.shape[1]).to(device)
    adam = torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.035)
    rng = np.random.default_rng(480)
    for epoch in range(EPOCHS):
        for g in adam.param_groups:
            g['lr'] = .0017*(.85**epoch)
        choices = rng.permutation(len(raw))
        offset = 0
        for _ in range(updates):
            if offset+BATCH<=len(choices):
                a = choices[offset:offset+BATCH]
                offset += BATCH
            else:
                before = choices[offset:]
                choices = rng.permutation(len(raw))
                offset = BATCH-len(before)
                a = np.r_[before,choices[:offset]]
            take = put(a,device,torch.long)
            q = None if board is None else scramble(board[take],None if flip is None else flip[take])
            prediction = model(data[take],ids[take],q)
            error = prediction-target[take]
            objective = (weight[take]*error.square()).mean()
            adam.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            adam.step()
    return model.eval()


@torch.no_grad()
def predict(model,raw,patch,keys,mode,device):
    board = put(patch,device) if mode>=2 else None
    flips = put(np.where(controls(keys),1.,-1.).astype(np.float16),device) if mode==2 else None
    q = None if board is None else scramble(board,flips)
    return model(put(raw,device),put(keys%64,device,torch.long),q).clamp(-2.,2.).cpu().numpy()


def collect(raw,keys,y,end,symbols,recipe):
    windows,denom = BASE.WINDOWS,BASE.historical.SAMPLE
    BASE.WINDOWS,BASE.historical.SAMPLE = WINDOWS,SAMPLE
    try:
        return BASE.collect(raw,keys,y,end,symbols,recipe)
    finally:
        BASE.WINDOWS,BASE.historical.SAMPLE = windows,denom


def exercise(past,score,scale,old,patch,keys,reference,device):
    hkeys,y,end,risk,raw = past
    dates = (keys//64).astype('datetime64[m]').astype('datetime64[M]')
    history = (hkeys//64).astype('datetime64[m]').astype('datetime64[M]')
    hash = BASE.hash_keys(hkeys)>>np.uint64(32)
    assert (hash%SAMPLE==0).all()
    sparse = hash%BASE.historical.SAMPLE==0
    result = np.empty((len(keys),4),np.float32)
    folds = {}
    for month in np.unique(dates)[::3]:
        cutoff = int((month-1).astype('datetime64[m]').astype(np.int64))
        dense_rows = np.flatnonzero((end<cutoff)&(history>=month-61))
        less = dense_rows[sparse[dense_rows]]
        assert len(less)==reference['folds'][str(month)]['long_rows']
        test = np.flatnonzero((dates>=month)&(dates<month+3))
        mean = np.nanmean(raw[dense_rows,2:],axis=0)
        width = np.maximum(.04,np.nanstd(raw[dense_rows,2:],axis=0))
        normalizer = np.median(risk[dense_rows])
        steps = (len(dense_rows)+BATCH-1)//BATCH
        for arm,select in enumerate((less,dense_rows,dense_rows,dense_rows)):
            x = xdata(raw[select],mean,width)
            y1 = (y[select].astype(np.float64)/risk[select]).clip(-3.,3.)
            mass = (risk[select]/normalizer).clip(.5,3.)
            model = train(x,old[select] if arm>=2 else None,y1,mass,
                          controls(hkeys[select]) if arm==2 else None,hkeys[select]%64,steps,arm,device)
            for i in range(0,len(test),32768):
                part = test[i:i+32768]
                v = predict(model,xdata(score[part],mean,width),patch[part] if arm>=2 else None,keys[part],arm,device)
                result[part,arm] = scale[part]*v
        folds[str(month)] = dict(cutoff=cutoff,last=int(end[dense_rows].max()),sparse_rows=len(less),
            dense_rows=len(dense_rows),scored=len(test),updates=steps*EPOCHS,
            before_2018=int((history[dense_rows]<np.datetime64('2018-01','M')).sum()))
        print('DENSE PATCH FIT',month,len(less),len(dense_rows),folds[str(month)]['updates'],flush=True)
    assert np.isfinite(result).all()
    return dates,result,folds


def main(raw,logs,out):
    torch.set_num_threads(3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('PATCH DEVICE',device.type,flush=True)
    source = logs/'futures_p459_native_long_multiscale_history_v1/results.json'
    prior = json.loads(source.read_text())
    keys,y,end,_,symbols,_ = BASE.anchor_data(logs)
    _,identity,_,manifest = BASE.incumbent(logs,keys,y)
    recipe = BASE.module_at('p304_dense_patch',BASE.P304)
    past,score,scale,old,patch,files = collect(raw,keys,y,end,symbols,recipe)
    assert files==prior['inputs']==manifest['inputs'] and identity==prior['key_sha256']
    dates,f,folds = exercise(past,score,scale,old,patch,keys,prior,device)
    del past,score,scale,old,patch
    g,n = dense.join(raw,logs,out,dates,f,prior)
    result = BASE.audit(g,n,prior['months'],BASE.NAMES)
    archive = out/'dense_patch_moments.npz'
    np.savez_compressed(archive,grams=g,counts=n)
    result.update(inputs=files,key_sha256=identity,p459_sha256=BASE.sha(source),folds=folds,device=device.type,
                  source_sha256=BASE.sha(Path(__file__)),archive_sha256=BASE.sha(archive),
                  forecast_alias=dict(zip(BASE.NAMES,ARMS)))
    target = out/'results.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temp.replace(target)
    print('COMPLETE DENSE PATCH NETWORK',result['floor'],flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

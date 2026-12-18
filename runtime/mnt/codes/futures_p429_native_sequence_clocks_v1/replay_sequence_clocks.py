"""Compare causal sequence pooling in observation, time and turnover units."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

from replay_curvature import BOUNDARY
from replay_daily_peers import incumbent
from replay_eras import hash_keys
from replay_joint import module_at, read
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_overlap_projection import COLUMNS
from replay_path_gradients import join
from replay_projection_loss import anchor_data, projection

WINDOW = 32
EPOCHS = 5
SEED = 429
NAMES = ('observation_age','wall_time_age','rotated_turnover_age','turnover_age')
CENTERS = (.75,2.5,8.,24.)


def tokens(time,bars):
    o,h,l,c,volume,interest = bars
    valid = np.isfinite(o+h+l+c)&(l>0.)&(l<=o)&(o<=h)&(l<=c)&(c<=h)
    comparable = np.r_[False,valid[:-1]&valid[1:]]
    adjacent = np.r_[False,np.diff(time)==1]&comparable
    log_close = np.log(np.where(valid,c,1.))
    change = np.where(comparable,np.r_[0.,np.diff(log_close)],0.)
    noise = np.square(np.where(adjacent,change,0.))
    rv = pd.Series(noise).shift().rolling(120,min_periods=20).mean().fillna(1.e-7).to_numpy()
    sigma = np.sqrt(np.maximum(rv,1.e-10))
    good_volume = np.isfinite(volume)&(volume>0.)
    qty = np.where(good_volume,volume,0.)
    reference = np.ones(len(time))
    phases = (time>=BOUNDARY).astype(np.int8)
    for flag in np.unique(phases):
        rows = np.flatnonzero(phases==flag)
        track = pd.Series(qty[rows]).shift().rolling(120,min_periods=20).mean().fillna(0.).to_numpy()
        reference[rows] = np.maximum(track,1.)
    activity = (qty/reference).clip(0.,8.)
    delta = np.r_[0.,np.diff(interest)]
    known = comparable&good_volume&np.isfinite(delta)&(np.abs(delta)<=volume)
    known &= np.r_[False,np.diff(phases)==0]
    flow = np.divide(delta,volume,out=np.zeros(len(time)),where=known)
    data = np.column_stack((np.where(adjacent,change/sigma,0.).clip(-8.,8.),
                            np.where(comparable&~adjacent,change/sigma,0.).clip(-8.,8.),
                            np.log(np.where(valid,c,1.)/np.where(valid,o,1.))/sigma,
                            np.log(np.where(valid,h,1.)/np.where(valid,l,1.))/sigma,
                            np.log1p(activity),flow,good_volume,known)).astype(np.float32)
    return data.clip(-8.,8.),activity.astype(np.float32)


def cumulative_age(amount):
    tail = np.cumsum(amount[:,::-1],axis=1)[:,::-1]
    return tail-amount


def window_frame(minutes,sequence,transaction,rows,keys):
    indices = rows[:,None] + np.arange(-WINDOW,0)[None,:]
    context = sequence[indices]
    when = minutes[indices]
    wall = (when[:,-1:]-when).clip(0,1440).astype(np.float32)
    observed = np.broadcast_to(np.arange(WINDOW-1,-1,-1,dtype=np.float32),wall.shape)
    turnover = transaction[indices]
    shift = (1+hash_keys(keys^np.int64(429113))%np.uint64(WINDOW-1)).astype(np.intp)
    perm = (np.arange(WINDOW)[None,:]+shift[:,None])%WINDOW
    rotated = np.take_along_axis(turnover,perm,axis=1)
    age = np.stack((observed,wall,cumulative_age(rotated),cumulative_age(turnover)),axis=1)
    return context,age


class SequenceClock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.token = nn.Sequential(nn.Linear(8,20),nn.LayerNorm(20),nn.GELU())
        self.log_rate = nn.Parameter(torch.tensor(CENTERS,dtype=torch.float32).log())
        self.symbol = nn.Embedding(64,8)
        self.out = nn.Sequential(nn.Linear(width+20*(len(CENTERS)+1)+8,64),nn.LayerNorm(64),
                                 nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,sequence,age,context,product):
        channels = self.token(sequence)
        lifetime = self.log_rate.clamp(-2.,6.).exp()
        decay = torch.softmax(-age[:,None,:]/lifetime[None,:,None],dim=-1)
        average = torch.bmm(decay,channels).flatten(1)
        return self.out(torch.cat((average,channels[:,-1],context,self.symbol(product)),dim=1)).squeeze(1)


def collect(raw,keys,y,end,symbols,recipe):
    n = len(keys)
    product = keys%64
    rows = np.empty(n,np.int32)
    own = np.empty((n,len(COLUMNS)+1),np.float32)
    risk = np.empty(n,np.float32)
    seen = np.zeros(n,dtype=bool)
    times,streams,volumes,files = [],[],[],[]
    offset = 0
    for i,name in enumerate(symbols):
        path = raw/(name+'.csv')
        frame = pd.read_csv(path,usecols=['Time',*recipe.FIELDS])
        opts = {'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        minute = pd.to_datetime(frame.Time,**opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        bars = [frame[field].to_numpy(np.float64) for field in recipe.FIELDS]
        use = np.flatnonzero(product==i)
        at = minute.searchsorted(keys[use]//64)
        np.testing.assert_array_equal(minute[at],keys[use]//64)
        np.testing.assert_array_equal(minute[at+30],end[use])
        np.testing.assert_array_equal((bars[3][at+30]/bars[3][at]-1.).astype(y.dtype),y[use])
        block,transaction = tokens(minute,bars)
        x,sigma = recipe.features(minute,bars,at)
        own[use,:-1],risk[use] = x[:,COLUMNS],sigma
        own[use,-1] = np.log1p((minute[at]-minute[np.maximum(at-1,0)]).clip(0,1440))
        rows[use],seen[use] = at+offset,at>=WINDOW
        if i<2:
            end_prefix = minute.searchsorted(int(np.datetime64('2019-01','m').astype(np.int64)))
            pre = tokens(minute[:end_prefix],[bar[:end_prefix] for bar in bars])
            for v,known in zip((block,transaction),pre):
                np.testing.assert_array_equal(v[:end_prefix],known)
            use_before = (at<end_prefix)&(at>=WINDOW)
            for v,prefix in zip(window_frame(minute,block,transaction,at[use_before],keys[use[use_before]]),
                                window_frame(minute[:end_prefix],pre[0],pre[1],at[use_before],keys[use[use_before]])):
                np.testing.assert_array_equal(v,prefix)
        times.append(minute)
        streams.append(block)
        volumes.append(transaction)
        files.append(str(path))
        offset += len(minute)
        print('SEQUENCE CLOCK INPUT',name,len(at),int(seen[use].sum()),flush=True)
    return (np.concatenate(times),np.concatenate(streams),np.concatenate(volumes)),rows,own,risk,seen,sorted(files)


def tensorize(archives,positions,keys,rows,context,product,device):
    s,a = window_frame(*archives,positions[rows],keys[rows])
    return tuple(torch.as_tensor(x,device=device) for x in (s,a,context[rows],product[rows]))


def walk(keys,y,end,state,base,archives,positions,own,risk,supported,device):
    minute = keys//64
    dates = minute.astype('datetime64[m]').astype('datetime64[M]')
    product = keys%64
    group = product*4+state%4
    angle = 2.*np.pi*(minute%1440)/1440.
    anchor = base/risk
    context = np.column_stack((own,np.sin(angle),np.cos(angle),anchor.clip(-8.,8.))).astype(np.float32)
    context = np.nan_to_num(context,nan=0.,posinf=0.,neginf=0.).clip(-8.,8.)
    sample = ((hash_keys(keys)>>32)%32==0)&supported
    prediction = np.zeros((len(keys),len(NAMES)),np.float32)
    rows_done = np.zeros(len(keys),dtype=bool)
    folds = {}
    for month in np.unique(dates)[6::3]:
        cutoff = int((month-1).astype('datetime64[m]').astype(np.int64))
        train = np.flatnonzero((dates>=month-16)&(dates<month-1)&(end<cutoff)&sample)
        score = np.flatnonzero((dates>=month)&(dates<month+3)&supported)
        p = base[train]
        beta = (p@y[train])/(p@p)
        assert beta>.05 and len(train)>15000
        weight = (risk[train]/np.median(risk[train])).clip(.4,3.)
        residual = ((y[train]/beta-p)/risk[train]).clip(-3.,3.)
        remove,_,_ = projection(anchor[train],group[train],weight,120)
        target = torch.as_tensor((residual-remove(residual)).astype(np.float32),device=device)
        cost = torch.as_tensor(weight.astype(np.float32),device=device)
        s,a,c,g = tensorize(archives,positions,keys,train,context,product,device)
        models = []
        for i in range(len(NAMES)):
            torch.manual_seed(SEED)
            model = SequenceClock(context.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.03)
            for _ in range(EPOCHS):
                for rows in torch.randperm(len(train),device=device).split(1024):
                    opt.zero_grad(set_to_none=True)
                    pred = model(s[rows],a[rows,i],c[rows],g[rows])
                    loss = (cost[rows]*(pred-target[rows]).square()).mean()
                    loss.backward()
                    opt.step()
            models.append(model.eval())
        del s,a,c,g
        with torch.no_grad():
            for start in range(0,len(score),4096):
                rows = score[start:start+4096]
                s,a,c,g = tensorize(archives,positions,keys,rows,context,product,device)
                for i,model in enumerate(models):
                    value = model(s,a[:,i],c,g).clamp(-2.,2.).cpu().numpy()
                    prediction[rows,i] = .2*risk[rows]*value
        rows_done[score] = True
        folds[str(month)] = dict(cutoff=cutoff,latest=int(end[train].max()),rows=len(train),scored=len(score),
                                timescales=[m.log_rate.detach().exp().cpu().numpy().tolist() for m in models])
        print('SEQUENCE CLOCK FIT',month,folds[str(month)],device.type,flush=True)
    return dates,prediction,folds,rows_done


def verify():
    t = np.r_[np.arange(45),np.arange(65,115)] + 100
    q = np.arange(len(t),dtype=np.float32)%9
    seq = np.broadcast_to(q[:,None],(len(t),8)).copy()
    rows = np.array([44,47,61])
    key = t[rows]*64+22
    block,age = window_frame(t,seq,q,rows,key)
    np.testing.assert_array_equal(block[:,0,0],q[rows-WINDOW])
    np.testing.assert_array_equal(age[:,:,-1],0.)
    np.testing.assert_array_equal(age[0,0],age[0,1])
    assert age[1,1,0]>age[1,0,0]
    np.testing.assert_array_equal(age[:,3],cumulative_age(q[rows[:,None]+np.arange(-WINDOW,0)]))
    for old,new in zip((block,age),window_frame(t[:62],seq[:62],q[:62],rows,key)):
        np.testing.assert_array_equal(old,new)


def main(raw,logs,out):
    verify()
    keys,y,end,state,symbols,_ = anchor_data(logs)
    base,identity,upstream,archive = incumbent(logs,keys,y)
    recipe = module_at('p304_native_sequence_clocks',P304)
    archives,positions,own,risk,available,files = collect(raw,keys,y,end,symbols,recipe)
    assert files==archive['inputs']
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dates,prediction,folds,coverage = walk(keys,y,end,state,base,archives,positions,own,risk,available,device)
    assert not np.any(prediction[~coverage])
    del archives,positions,own,risk,available
    library = logs/'futures_p407_native_library_transfer_v1'/'results.json'
    record = read(library)
    assert record['key_sha256']==identity and record['inputs']==files
    monthly,names = join(raw,logs,out,dates,prediction,library)
    for month,item in monthly.items():
        use = (dates==np.datetime64(month))&coverage
        item['covered_rows'] = int(use.sum())
        item['covered_energy'] = float(np.square(y[use].astype(np.float64)).sum())
    save(out/'results.json',dict(names=names[:-1]+list(NAMES)+['target'],monthly=monthly,folds=folds,
                               inputs=files,key_sha256=identity,p386_sha256=upstream,p407_sha256=sha(library),
                               seed=SEED,epochs=EPOCHS,window=WINDOW,device=device.type,
                               source_sha256=sha(Path(__file__))))
    print('COMPLETE NATIVE SEQUENCE CLOCKS',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

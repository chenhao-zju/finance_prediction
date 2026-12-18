"""Exclusive training fork. No development scores and no post-2015 rows in the optimizer."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from steadygru_embed import models,segments,archived,PROJECT,hx,start,ROOT,get,sha,Path,FLIP
from nnpatch_roster import record
from bridgegru_plan import *
import torch,time,pandas as pd
from torch import nn
D=Path('/tmp/dec17_bridgegru')
def code():
    return {n:sha(ROOT/n) for n in 'bridgegru_train.py bridgegru_plan.py bridgegru_review.py carry24_review.py carry24_nominate.py steadygru_embed.py steadygru_compare.json memory_source.py memory_archive.json parity_source.py lagmix_recipe.py'.split()}
def setup():
    assert __debug__ and torch.cuda.is_available()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.manual_seed(17);np.random.seed(17)
class Fork(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(37,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,4))
    def forward(self,x):return self.head(self.gru(x)[1][-1])
def training(net):
    a=get(ROOT/'memory_archive.json');proof=get(ROOT/'steadygru_compare.json')
    assert sha(PROJECT/'train.py')==a['train'] and sha(PROJECT/'prepare.py')==a['transform']
    assert sha(ROOT/'memory_archive.json')==proof['source']
    d=archived.load_partition('2013-01-01','2016-01-01',True,stride=1,max_rows=2000000)
    h=proof['weights']['2016'];assert all(hx(d[n])==v for n,v in h['train'].items())
    assert d['end'].max()==h['last']<start('2016') and len(d['t'])==2000000
    assert h['weights']==net['proof']['weights'] and all(sha(Path(f))==q for f,q in h['weights'].items())
    assert d['symbols']==net['audit']['symbols']
    ixs=[];xs=[];ls=[];early=[];clocks=[];raw={};offset=0;missing=0
    for i,s in enumerate(d['symbols']):
        j=np.flatnonzero(d['sid']==i)
        if not len(j):continue
        p=archived.CACHE/s;idx=d['offset'][j];end=int(idx[-1]+31)
        assert sha(p/'meta.json')==net['audit']['cache_meta'][s] and get(p/'meta.json')['features'][10]=='rv_30'
        f=Path('/mnt/datasets/minDataSum')/(s+'.csv');assert sha(f)==proof['inputs'][s]['source']
        data=pd.read_csv(f,nrows=end,usecols=['Time','Close'])
        t=data.Time.str[:16].to_numpy('datetime64[m]').astype('i8')
        c=data.Close.to_numpy(float)
        np.testing.assert_array_equal(t,np.load(p/'t.npy',mmap_mode='r')[:end])
        assert np.all(np.diff(t)>0) and t[-1]<start('2016')
        X=np.load(p/'x.npy',mmap_mode='r')[:end]
        np.testing.assert_array_equal(X[idx],d['x'][j])
        left=segments(t,np.full(end,i))
        assert (left[idx+30]==left[idx]).all()
        ts=t[idx[:,None]+[0,1,3,8,30]]
        np.testing.assert_array_equal(ts[:,0],d['t'][j]);np.testing.assert_array_equal(ts[:,-1],d['end'][j])
        r=c[idx+30]/c[idx]-1.
        np.testing.assert_array_equal(r.astype('f4'),d['y'][j])
        z=c[idx[:,None]+[1,3,8]]
        bad=~np.isfinite(z)|(z<=0);missing+=int(bad.sum())
        avg=(np.where(bad,c[idx+30,None],z)/c[idx,None]-1.).mean(1)
        clocks.append(ts);early.append(avg);xs.append(X)
        ixs.append(idx+offset);ls.append(left[idx]+offset)
        raw[s]=dict(n=len(j),source=sha(f),end=end,clock=hx(ts),prices=hx(c),target=hx(avg),inputs=hx(X))
        offset+=end
    ts=np.concatenate(clocks);positions=np.concatenate(ixs);left=np.concatenate(ls);X=np.concatenate(xs)
    np.testing.assert_array_equal(ts[:,0],d['t']);np.testing.assert_array_equal(X[positions],d['x'])
    assert (np.diff(ts,axis=1)>0).all() and (ts[:,-1]-ts[:,0]).max()<512
    groups=ts[:,0].copy()
    for step in (1,2,3,4):groups=groups*512+ts[:,step]-ts[:,0]
    _,index=np.unique(groups,return_inverse=True)
    assert len(np.unique(index*64+d['sid']))==len(ts)
    count=np.bincount(index)[index]-1
    r=scale(d['x']);T=np.column_stack([np.concatenate(early),d['y']])/r[:,None]
    H=T.clip(-6.,6.);peer=(np.column_stack([np.bincount(index,weights=h)[index] for h in H.T])-H)/(count[:,None]+3.)
    assert np.all(peer[count==0]==0.)
    Y=np.column_stack([T,T-peer]).astype('f4')
    w=(2**((ts[:,0]-start('2016'))/(365.25*1440.)));w=(w/w.mean()).astype('f4')
    assert np.isfinite(Y).all() and (w>0).all()
    memo=dict(raw=raw,archived=h,scale=hx(r),labels=hx(Y),peer=hx(peer),weights=hx(w),timestamps=hx(ts),rows=len(ts),
      missing=missing,alone=int((count==0).sum()),mean_others=float(count.mean()),last=int(ts[:,-1].max()),context=hx(left),location=hx(positions))
    return X,positions,left,Y,w,memo
def mirror(x,net):
    a=archived.normalize(x,net['mean'],net['std'])
    raw=x.copy();raw[:,FLIP]*=-1
    b=archived.normalize(raw,net['mean'],net['std'])
    return a,b
def run():
    setup();t=time.time()
    D.mkdir();pin=record(D/'policy.json',dict(code=code(),plan=plan()))
    print('plan',pin,os.getpid(),flush=True)
    net=models(2016)
    x,pos,left,y,w,memo=training(net)
    inputs=record(D/'inputs.json',memo)
    print('setup',len(x),len(y),inputs,round(time.time()-t,1),flush=True)
    torch.manual_seed(17);model=Fork().cuda()
    model.gru.load_state_dict(net['net'][1].gru.state_dict());model.head[0].load_state_dict(net['net'][1].head[0].state_dict())
    nn.init.zeros_(model.head[2].weight);nn.init.zeros_(model.head[2].bias)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.006)
    a,b=mirror(x,net);del x
    A,B,I,L,Y,W=[torch.as_tensor(v,device='cuda') for v in (a,b,pos,left,y,w)]
    del a,b
    lag=torch.arange(31,-1,-1,device='cuda')
    history=[];models_out={};gen=torch.Generator(device='cuda').manual_seed(17)
    for epoch in range(1,9):
        order=torch.randperm(len(Y),generator=gen,device='cuda')
        sign=torch.rand(len(Y),generator=gen,device='cuda')<.5
        total=torch.zeros(4,dtype=torch.float64,device='cuda');steps=0
        for rows in order.split(2048):
            idx=I[rows,None]-lag;mask=idx<L[rows,None];idx=idx.clamp_min(0)
            flip=sign[rows]
            seq=torch.where(flip[:,None,None],B[idx],A[idx]);seq[mask]=0.
            label=Y[rows]*torch.where(flip,-1.,1.)[:,None]
            opt.zero_grad(set_to_none=True)
            pred=model(seq)
            loss=nn.functional.huber_loss(pred,label,delta=2.5,reduction='none')*W[rows,None]
            loss.mean().backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            total+=loss.detach().sum(0);steps+=1
        costs=(total/len(Y)).tolist();assert np.isfinite(costs).all() and steps==977
        history.append(dict(epoch=epoch,steps=steps,loss=costs,order=hx(order.cpu().numpy()),mirror=hx(sign.cpu().numpy())))
        if epoch in (2,8):
            f=D/('network%d.pt'%epoch)
            state={n:q.detach().cpu() for n,q in model.state_dict().items()}
            assert all(torch.isfinite(q).all() for q in state.values())
            with f.open('xb') as fp:torch.save(dict(state=state,epoch=epoch,history=history,inputs=inputs,pin=pin),fp)
            f.chmod(0o444);models_out[f.name]=sha(f)
        print('epoch',epoch,steps,costs,round(time.time()-t,1),flush=True)
    assert get(D/'policy.json')['code']==code() and all(sha(Path(f))==q for f,q in memo['archived']['weights'].items())
    print(record(D/'trained.json',dict(plan=pin,inputs=inputs,weights=models_out,epochs=history,last=memo['last'])))
if __name__=='__main__':run()


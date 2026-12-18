"""Historical-only development, frozen selection and monthly forward prediction."""
import argparse, json, time, os, random, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

CACHE=Path(os.environ.get('FUTURES_CACHE','/mnt/datasets/futures_cache'))
LOG=Path('/mnt/logs/futures_project'); MODEL=Path('/mnt/models/futures_project'); OUT=Path('/mnt/predictions')

def minute(s):return pd.Timestamp(s).value//60000000000

def metrics(a,y):
    valid=np.isfinite(y);a=np.asarray(a[valid],dtype=np.float64);y=np.asarray(y[valid],dtype=np.float64)
    if not np.isfinite(a).all():raise ValueError('nonfinite prediction')
    aa=np.dot(a,a);yy=np.dot(y,y);ay=np.dot(a,y)
    mse=float(np.mean((a-y)**2)) if len(y) else None
    denom=yy-len(y)*float(y.mean())**2 if len(y) else 0
    return dict(n=len(y),ic=float(ay/np.sqrt(aa*yy)) if aa*yy>0 else None,mse=mse,r2=float(1-np.sum((a-y)**2)/denom) if denom>0 else None,zero_fraction=float(np.mean(a==0)) if len(y) else None,aa=float(aa),yy=float(yy),ay=float(ay))

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def load_partition(start,end,training=False,stride=5,max_rows=2000000):
    xs=[];ys=[];ss=[];ts=[];ends=[];offsets=[];validclose=[]
    symbols=sorted(p.name for p in CACHE.iterdir() if (p/'meta.json').exists())
    for sid,sym in enumerate(symbols):
        p=CACHE/sym;t=np.load(p/'t.npy',mmap_mode='r');y=np.load(p/'y.npy',mmap_mode='r');e=np.load(p/'end.npy',mmap_mode='r')
        mask=(t>=minute(start))&(t<minute(end))
        if training:mask &= np.isfinite(y)&(e<minute(end))&(e>=0)
        idx=np.flatnonzero(mask)
        if training:idx=idx[::stride]
        if not len(idx):continue
        x=np.load(p/'x.npy',mmap_mode='r')[idx]
        xs.append(np.asarray(x,dtype=np.float32));ys.append(np.asarray(y[idx]));ss.append(np.full(len(idx),sid,dtype=np.int64));ts.append(t[idx]);ends.append(e[idx]);offsets.append(idx);validclose.append(np.load(p/'close_valid.npy',mmap_mode='r')[idx])
    if not xs:raise ValueError('No rows in requested partition')
    d=dict(x=np.concatenate(xs),y=np.concatenate(ys),sid=np.concatenate(ss),t=np.concatenate(ts),end=np.concatenate(ends),offset=np.concatenate(offsets),close_valid=np.concatenate(validclose),symbols=symbols)
    if training and len(d['y'])>max_rows:
        rng=np.random.RandomState(913);keep=np.sort(rng.choice(len(d['y']),max_rows,replace=False))
        for k in ['x','y','sid','t','end','offset','close_valid']:d[k]=d[k][keep]
    return d

class Net(nn.Module):
    def __init__(self,features,width=128,depth=2,embedding=True):
        super().__init__();self.embedding=embedding
        self.embed=nn.Embedding(52,8) if embedding else None
        layers=[];n=features+(8 if embedding else 0)
        for _ in range(depth):layers.extend([nn.Linear(n,width),nn.SiLU()]);n=width
        layers.append(nn.Linear(n,1));self.layers=nn.Sequential(*layers)
    def forward(self,x,s):
        if self.embedding:x=torch.cat([x,self.embed(s)],dim=-1)
        return self.layers(x).squeeze(-1)

def scaler(x):
    mean=np.nanmean(x,axis=0);std=np.nanstd(x,axis=0)
    mean=np.nan_to_num(mean).astype(np.float32);std=np.where(np.isfinite(std)&(std>1e-8),std,1).astype(np.float32)
    return mean,std

def normalize(x,mean,std,indices=None):
    a=np.nan_to_num((x-mean)/std,nan=0,posinf=8,neginf=-8).clip(-8,8).astype(np.float32)
    return a if indices is None else a[:,indices]

def fit(d,cfg,epochs,seed=17,feature_indices=None):
    seed_all(seed);mean,std=scaler(d['x']);x=normalize(d['x'],mean,std,feature_indices)
    # Symbols without training labels map to a shared, trained fallback embedding.
    counts=np.bincount(d['sid'],minlength=52);known=counts>0
    sid=d['sid'].copy();sid[~known[sid]]=51
    if cfg.get('embedding',True):
        rng=np.random.RandomState(seed);sid[rng.rand(len(sid))<.05]=51
    xt=torch.from_numpy(x).cuda();st=torch.from_numpy(sid).cuda();yt=torch.from_numpy(d['y']*1000).cuda()
    net=Net(x.shape[1],cfg.get('width',128),cfg.get('depth',2),cfg.get('embedding',True)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=cfg.get('lr',.001),weight_decay=cfg.get('weight_decay',.001))
    batch=cfg.get('batch',8192);started=time.time();history=[]
    for epoch in range(epochs):
        net.train();perm=torch.randperm(len(yt),device='cuda');total=0
        for idx in perm.split(batch):
            opt.zero_grad(set_to_none=True);p=net(xt[idx],st[idx])
            loss=nn.functional.smooth_l1_loss(p,yt[idx],beta=cfg.get('beta',1.0)) if cfg.get('loss')=='huber' else nn.functional.mse_loss(p,yt[idx])
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();total+=loss.item()*len(idx)
        history.append(dict(epoch=epoch+1,loss=total/len(yt),elapsed=time.time()-started))
        print('TRAIN',json.dumps(history[-1]),flush=True)
    del xt,st,yt;torch.cuda.empty_cache()
    return net,dict(mean=mean,std=std,known=known,feature_indices=feature_indices),history

@torch.no_grad()
def predict(net,d,sc,batch=16384):
    net.eval();a=np.zeros(len(d['y']),np.float32)
    for start in range(0,len(a),batch):
        stop=min(start+batch,len(a));x=normalize(d['x'][start:stop],sc['mean'],sc['std'],sc.get('feature_indices'))
        s=d['sid'][start:stop].copy();s[~sc['known'][s]]=51
        a[start:stop]=net(torch.from_numpy(x).cuda(),torch.from_numpy(s).cuda()).cpu().numpy()/1000
    a[~d['close_valid']]=0
    return a

def save_checkpoint(path,net,sc,cfg,extra):
    torch.save(dict(state=net.state_dict(),scaler=sc,config=cfg,extra=extra,feature_count=net.layers[0].in_features-(8 if net.embedding else 0)),path)

def monthly(a,d):
    dates=pd.to_datetime(d['t'],unit='m');months=dates.strftime('%Y-%m');return {m:metrics(a[months==m],d['y'][months==m]) for m in sorted(set(months))}

def develop():
    torch.set_num_threads(3);LOG.mkdir(exist_ok=True,parents=True);MODEL.mkdir(exist_ok=True,parents=True)
    tr=load_partition('2013-01-01','2017-01-01',True)
    va=load_partition('2017-01-01','2018-01-01')
    va['y'][va['end']>=minute('2018-01-01')]=np.nan
    assert (tr['end']<minute('2017-01-01')).all()
    names=json.load(open(LOG/'data_manifest.json'))['features']
    # Control: standardized ridge regression fit on historical labels, no symbol parameters.
    mean,std=scaler(tr['x']);x=normalize(tr['x'],mean,std);xx=np.column_stack([x,np.ones(len(x),np.float32)])
    gram=xx.T.astype(np.float64)@xx;rhs=xx.T.astype(np.float64)@(tr['y'].astype(np.float64)*1000);penalty=np.eye(gram.shape[0])*1000;penalty[-1,-1]=0
    coef=np.linalg.solve(gram+penalty,rhs);vx=normalize(va['x'],mean,std);ridge=(vx@coef[:-1]+coef[-1])/1000;ridge[~va['close_valid']]=0
    results=[dict(name='ridge_control',metrics=metrics(ridge,va['y']),monthly=monthly(ridge,va))]
    np.savez_compressed(MODEL/'ridge_control.npz',mean=mean,std=std,coef=coef)
    experiments=[('mlp_shared_mse',dict(width=128,depth=2,embedding=True,loss='mse',lr=.001)),('mlp_no_symbol_mse',dict(width=128,depth=2,embedding=False,loss='mse',lr=.001)),('mlp_shared_huber',dict(width=128,depth=2,embedding=True,loss='huber',beta=1.,lr=.001))]
    for name,cfg in experiments:
        net,sc,hist=fit(tr,cfg,epochs=8)
        a=predict(net,va,sc);m=metrics(a,va['y']);entry=dict(name=name,config=cfg,epochs=8,seed=17,train_rows=len(tr['y']),metrics=m,monthly=monthly(a,va),history=hist)
        results.append(entry);save_checkpoint(MODEL/(name+'.pt'),net,sc,cfg,entry)
        (LOG/'development_results.json').write_text(json.dumps(results,indent=2));print('VALIDATION',json.dumps(entry),flush=True)
        del net;torch.cuda.empty_cache()
    eligible=[r for r in results if r['name']!='ridge_control']
    best=max(eligible,key=lambda r:r['metrics']['ic'] if r['metrics']['ic'] is not None else -1)
    ck=torch.load(MODEL/(best['name']+'.pt'));net=Net(ck['feature_count'],**{k:ck['config'][k] for k in ['width','depth','embedding']}).cuda();net.load_state_dict(ck['state'])
    a=predict(net,va,ck['scaler']);cal=max(0.,float(np.dot(a.astype(float),np.nan_to_num(va['y']).astype(float))/max(np.dot(a[np.isfinite(va['y'])].astype(float),a[np.isfinite(va['y'])].astype(float)),1e-30)))
    selection=dict(selected=best['name'],config=best['config'],epochs=8,seed=17,train_start='2013-01-01',training_stride=5,max_train_rows=2000000,history_years=4,calibration_2017=cal,validation_metrics=best['metrics'],validation_calibrated=metrics(a*cal,va['y']),selection_period='2017 only',development_train_label_end_before='2017-01-01',freeze_utc=pd.Timestamp.utcnow().isoformat(),feature_version='v1-causal-session-30obs')
    (LOG/'frozen_selection.json').write_text(json.dumps(selection,indent=2));print('SELECTION_FROZEN',json.dumps(selection),flush=True)

def rolling(start,end):
    torch.set_num_threads(3);selection=json.load(open(LOG/'frozen_selection.json'));cfg=selection['config'];months=pd.date_range(pd.Timestamp(start).to_period('M').start_time,pd.Timestamp(end),freq='MS')
    manifests=[]
    selection_hash=hashlib.sha256((LOG/'frozen_selection.json').read_bytes()).hexdigest()
    OUT.mkdir(parents=True,exist_ok=True)
    for begin in months:
        stop=min(begin+pd.offsets.MonthBegin(1),pd.Timestamp(end))
        if stop<=begin:continue
        tag=begin.strftime('%Y-%m');file=OUT/(tag+'.npz');mfile=LOG/('rolling_'+tag+'.json')
        if file.exists() and mfile.exists():
            existing=json.load(open(mfile))
            expected_start=str(max(begin,pd.Timestamp(start)))
            if existing.get('selection_sha256')!=selection_hash or existing.get('predict_start')!=expected_start or existing.get('predict_end_exclusive')!=str(stop):
                raise ValueError('Existing month has different frozen configuration/date range: '+tag)
            if existing.get('prediction_sha256')!=hashlib.sha256(file.read_bytes()).hexdigest():
                raise ValueError('Existing prediction checksum mismatch: '+tag)
            if not (MODEL/('rolling_'+tag+'.pt')).exists():
                raise ValueError('Existing month lacks model checkpoint: '+tag)
            manifests.append(existing);print('SKIP_VERIFIED_EXISTING',tag,flush=True);continue
        started=time.time();train_start=begin-pd.DateOffset(years=selection['history_years'])
        tr=load_partition(str(train_start),str(begin),True,stride=selection['training_stride'],max_rows=selection['max_train_rows'])
        assert (tr['end']<minute(begin)).all();assert (tr['t']<minute(begin)).all()
        net,sc,hist=fit(tr,cfg,selection['epochs'],seed=selection['seed'],feature_indices=selection.get('feature_indices'));max_end=int(tr['end'].max());ntrain=len(tr['y']);del tr
        va=load_partition(str(max(begin,pd.Timestamp(start))),str(stop))
        # Future label values are not supplied to inference; retained only for subsequent scoring.
        inference=dict(va);inference['y']=np.full(len(va['y']),np.nan,dtype=np.float32);inference['end']=np.full(len(va['end']),-1,dtype=np.int64)
        a=predict(net,inference,sc)*selection['calibration_2017']
        np.savez_compressed(file,symbol_id=va['sid'].astype(np.uint8),timestamp_minute=va['t'],prediction=a.astype(np.float32),symbols=np.array(va['symbols']),quality=np.concatenate([np.load(CACHE/s/'quality.npy',mmap_mode='r')[va['offset'][va['sid']==i]] for i,s in enumerate(va['symbols']) if (va['sid']==i).any()]))
        result=dict(month=tag,predict_start=str(max(begin,pd.Timestamp(start))),predict_end_exclusive=str(stop),train_start=str(train_start),train_cutoff_exclusive=str(begin),max_train_label_end_minute=max_end,train_rows=ntrain,prediction_rows=len(a),metrics=metrics(a,va['y']),seconds=time.time()-started,peak_gpu_bytes=int(torch.cuda.max_memory_allocated()),history=hist,selection_sha256=hashlib.sha256((LOG/'frozen_selection.json').read_bytes()).hexdigest(),prediction_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        save_checkpoint(MODEL/('rolling_'+tag+'.pt'),net,sc,cfg,result);mfile.write_text(json.dumps(result,indent=2));manifests.append(result)
        (LOG/'rolling_manifest.json').write_text(json.dumps(manifests,indent=2));print('MONTH_COMPLETE',json.dumps(result),flush=True)
        del va,net;torch.cuda.empty_cache()
    print('ROLLING_COMPLETE',len(manifests),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['develop','rolling']);a.add_argument('--start',default='2018-01-01');a.add_argument('--end',default='2021-02-03');args=a.parse_args()
    if args.mode=='develop':develop()
    else:rolling(args.start,args.end)

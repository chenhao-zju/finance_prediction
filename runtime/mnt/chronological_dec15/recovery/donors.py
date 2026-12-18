"""Rebuild auxiliary opinions from original bars and time-qualified saved weights."""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from forward import np,sha,get,pack,lock,verify,start
from bars import read
C=Path('/mnt/codes')
sys.path[:0]=[str(C/x) for x in ('futures_tabm_official_v1','futures_project','futures_microstructure_v1')]
from prepare import transform,session_keys
from market_inputs import build
import historical_tabm as tab,torch
from train import Net,normalize
tab.K=8
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
@torch.no_grad()
def predict(net,x,mu,sd,peer=False):
    x=normalize(x,mu,sd);out=[]
    for i in range(0,len(x),4096):
        z=torch.from_numpy(x[i:i+4096]).cuda()
        h=net(z,torch.zeros(len(z),device='cuda',dtype=torch.long)) if peer else net(z).mean(1).flatten()
        out.append(h.cpu().numpy())
    return np.concatenate(out)/1000
def models(m):
    year=min(m[:4],'2021');tag=min(m,'2021-02')
    a=Path('/mnt/logs/futures_tabm_delivery_v1')/year/'plain_8.pt'
    b=Path('/mnt/logs/futures_monthly_selected_v1')/tag/'peer_delay1_training_audit.json'
    meta=get(b)
    ar=torch.load(a,map_location='cpu')
    last=ar['audit']['max_train_label_end']
    assert last<start(year+'-01')<=start(m) and ar['plan']['model']=='plain_8'
    assert meta['max_label_end']<start(tag)<=start(m) and meta['training_label_end_before']==tag+'-01'
    assert meta['kind']=='peer_delay1' and meta['symbol_count']==51
    details={str(a):[sha(a),last],str(b):[sha(b),meta['max_label_end']]}
    annual=tab.make_model(ar['bins']).cuda().eval();annual.load_state_dict(ar['state'])
    nets=[]
    for seed in (17,29):
        path=Path('/mnt/models/futures_monthly_selected_v1')/tag/('peer_delay1_s%d_e12.pt'%seed)
        v=torch.load(path,map_location='cpu')
        assert v['kind']=='peer_delay1' and v['seed']==seed and v['epoch']==12
        assert v['plan']['train_end']==tag+'-01' and v['plan']['epochs']==[12]
        details[str(path)]=[sha(path),meta['max_label_end']]
        nn=Net(46,128,2,False).cuda().eval();nn.load_state_dict(v['state'])
        nets.append((nn,v['scaler']))
    if (ROOT/'inventory.json').exists():
        known=get(ROOT/'inventory.json')['weights']
        for f,v in details.items():assert v==known[f]
    return annual,ar,nets,details
def build_all(raw,work,baseline,basework,until,archived=True):
    verify(baseline)
    names=get(baseline/'heads.json')['symbols']
    months=get(baseline/'policy.json')['months']
    lower=get(baseline/(months[0]+'.json'))
    with np.load(baseline/(months[0]+'.npz')) as f:begin=int(f['key'][0]//64)
    end=int((np.datetime64(until,'D')+1).astype('datetime64[m]').astype(int))
    raw_index=get(ROOT.parent/'raw_manifest.json')
    work.mkdir(exist_ok=True,parents=True)
    files={};weights={};blocks=[];pre=[]
    for m in months:
        w=models(m)[-1];weights.update(w)
    print('verified',len(weights),flush=True)
    for sid,name in enumerate(names):
        file=raw/(name+'.csv')
        if archived:assert sha(file)==raw_index[name]['sha256']
        d,t=read(file,end)
        close=d.Close.to_numpy('f8')
        if archived:
            early=(t>=start('2014-01'))&(t<begin)
            pre.append((t[early]*64+sid,close[early]))
        j=t.searchsorted(begin-1)
        if j==len(t):continue
        ta,z=build(d,session_keys)
        np.testing.assert_array_equal(ta,t)
        # The lagged peer net uses the previous minute, with an explicit gap check.
        if archived and t[j]>=begin and (basework/(name+'.npz')).exists():
            with np.load(basework/(name+'.npz')) as f:
                np.testing.assert_array_equal(f['k'],t[j:]*64+sid);x=f['x']
        else:
            x=transform(d)[0]['x'][j:]
        cut=(j+len(t))//2+1
        np.testing.assert_array_equal(build(d.iloc[:cut],session_keys)[1][-32:],z[:cut][-32:])
        blocks.append((t[j:]*64+sid,close[j:],x,z[j:]))
        print(name,len(x),flush=True)
    def arrange(parts):
        arr=[np.concatenate(a) for a in zip(*parts)]
        ix=arr[0].argsort()
        return [a[ix] for a in arr]
    if archived:
        k,c=arrange(pre)
        np.savez(work/'warm.npz',key=k,close=c)
    k,c,x,z=arrange(blocks)
    del blocks
    assert np.all(np.diff(k)>0)
    t=k//64;ids=k%64
    unique,slot=np.unique(t,return_inverse=True)
    peer=np.empty((len(k),3,3),'f4')
    for j,col in enumerate([0,2,5]):
        v=x[:,col].astype(float);ok=np.isfinite(v)
        v[~ok]=0
        n=np.bincount(slot,weights=ok)[slot]-ok;den=np.maximum(n,1)
        avg=(np.bincount(slot,weights=v)[slot]-v)/den
        rms=np.sqrt(np.maximum(0,np.bincount(slot,weights=v*v)[slot]-v*v)/den)
        peer[:,j]=np.column_stack((np.where(n>0,avg,np.nan),np.where(n>0,rms,np.nan),np.log1p(n)))
    prev=k.searchsorted(k-64);valid=(k[prev]==k-64)
    peer=peer.reshape(len(k),9)[prev];peer[~valid]=np.nan
    for m in months:
        path=basework/(m+'.npz')
        assert sha(path)==get(baseline/(m+'.json'))['head_sha']
        with np.load(path) as f:
            keys=f['key'];i=k.searchsorted(keys)
            np.testing.assert_array_equal(k[i],keys)
            np.testing.assert_array_equal(c[i],f['close'])
        net,ar,nets,details=models(m)
        a=predict(net,np.column_stack((x[i],z[i])),ar['mean'],ar['std'])
        b=[predict(nn,np.column_stack((x[i],peer[i])),sc['mean'],sc['std'],True) for nn,sc in nets]
        out=np.column_stack([a,*b]);assert np.isfinite(out).all()
        path=work/(m+'.npz')
        np.savez(path,key=keys,close=c[i],opinion=out)
        files[m]=dict(rows=len(i),sha=sha(path),models=details)
        print('ready',m,len(i),flush=True)
    lock(work/'ready.json',dict(files=files,weights=weights))
if __name__=='__main__':
    build_all(Path('/mnt/datasets/minDataSum'),Path('/tmp/recover_dec15'),ROOT.parent/'ledger',Path('/tmp/dec15_raw_only'),'2021-02-02')

"""Rebuild the 2017 validation inputs and audit original network checkpoints, no fitting."""
from speed_fit import *
from responses import Net
import torch.nn as nn
import importlib.util
import pandas as pd
MICRO=Path('/mnt/codes/futures_microstructure_v1')
PROJECT=Path('/mnt/codes/futures_project')
ORIGINAL=Path('/mnt/logs/futures_prior_session_v1')
FLOW=Path('/mnt/logs/futures_microstructure_v1')
SCACHE=Path('/mnt/datasets/futures_cache')
SFILES=Path('/tmp/previous_session_dec15')
def module(p):
    spec=importlib.util.spec_from_file_location(p.stem,p)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
def functions():
    assert get(ORIGINAL/'features/manifest.json')['source_sha256']==sha(MICRO/'prior_session.py')
    assert get(FLOW/'feature_manifest.json')['source_sha256']==sha(MICRO/'market_inputs.py')
    return module(MICRO/'market_inputs.py').build,module(MICRO/'prior_session.py').build,module(PROJECT/'prepare.py').session_keys
def sources():
    return {str(p):sha(p) for p in [MICRO/'market_inputs.py',MICRO/'prior_session.py',PROJECT/'prepare.py',MICRO/'historical_prior_session.py',ORIGINAL/'features/manifest.json',FLOW/'feature_manifest.json',ORIGINAL/'plan.json']}
def networks():
    folder=ORIGINAL/'y2017';audit=get(folder/'data_audit.json')
    assert audit['cutoff']=='2017-01-01' and audit['max_train_label_end']<start('2017-01')
    assert get(ORIGINAL/'plan.json')['source_sha256']==sha(MICRO/'historical_prior_session.py')
    result=[];records={}
    for kind,seed in product(['open_flow','open_flow_prior'],[17,29]):
        tag=kind+'_s%d_e12'%seed;f=Path('/mnt/models/futures_prior_session_v1/y2017')/(tag+'.pt')
        assert sha(f)==get(folder/(tag+'.json'))['checkpoint_sha256']
        ck=torch.load(f,map_location='cpu')
        assert ck['audit']==audit and ck['plan']==get(ORIGINAL/'plan.json')
        assert ck['seed']==seed and ck['kind']==kind and ck['year']==2017
        d=46 if kind=='open_flow' else 58
        np.testing.assert_array_equal(ck['feature_indices'],np.arange(d))
        net=Net();net.layers[0]=nn.Linear(d,128)
        net.load_state_dict(ck['state']);net.cuda().eval().requires_grad_(False)
        result.append((net,d,ck['scaler']))
        records[str(f)]=dict(sha=sha(f),cut=audit['max_train_label_end'],train=audit['train_key_sha256'])
    return result,records
@torch.no_grad()
def forward(models,x):
    vals=[]
    for net,d,sc in models:
        z=np.nan_to_num((x[:,:d]-sc['mean'][:d])/sc['std'][:d],nan=0.,posinf=8.,neginf=-8.).clip(-8,8).astype('f4')
        vals.append(np.concatenate([(net.layers(torch.as_tensor(z[i:i+16384],device='cuda'))[:,0]/1000).cpu().numpy() for i in range(0,len(z),16384)]))
    a=np.column_stack(vals)
    assert np.isfinite(a).all()
    return a
def build(d,routines):
    f,g,blocks=routines
    t,x=f(d,blocks);u=g(d,blocks)
    return t,np.column_stack((x,u))
def run():
    models,info=networks();routines=functions();SFILES.mkdir()
    cat,_=verify_cache(CACHE);names=cat['names']
    history=get(ORIGINAL/'features/manifest.json')['entries'];opening=get(FLOW/'feature_manifest.json')['symbols']
    keys=[];rows=[];valid=[];times=[];ids=[];pairs={};prefix=0
    for sid,name in enumerate(sorted(names)):
        src=SCACHE/name;raw=RAW/(name+'.csv')
        assert cat['raw'][name]['sha']==get(src/'meta.json')['source_sha256']==sha(raw)
        t,e,y=[np.load(src/(n+'.npy'),mmap_mode='r') for n in ['t','end','y']]
        i,j=t.searchsorted([start('2017-01'),start('2018-01')]);assert j==history[name]['rows']==opening[name]['rows']
        if not j:continue
        ok=(t[:i]>=start('2013-01'))&(e[:i]>=0)&(e[:i]<start('2017-01'))&np.isfinite(y[:i])
        times.append(t[:i][ok]);ids.append(np.full(int(ok.sum()),sid,'int64'))
        d=pd.read_csv(raw,nrows=int(j));ts,ext=build(d,routines)
        np.testing.assert_array_equal(ts,t[:j])
        n=(i+j)//2
        if n:
            np.testing.assert_allclose(build(d.iloc[:n],routines)[1],ext[:n],rtol=1.e-6,atol=1.e-8,equal_nan=True)
            prefix+=int(n)
        for place,spec,sl in [(FLOW,opening,slice(0,9)),(ORIGINAL,history,slice(9,None))]:
            f=place/'features'/(name+'.npy');assert sha(f)==spec[name]['sha256']
            np.testing.assert_allclose(ext[:,sl],np.load(f),rtol=1.e-6,atol=1.e-8,equal_nan=True)
        x=np.load(src/'x.npy',mmap_mode='r')[i:j]
        rows.append(np.column_stack((x,ext[i:j])));keys.append(ts[i:j]*64+names.index(name))
        valid.append(np.load(src/'close_valid.npy',mmap_mode='r')[i:j])
        print(name,len(rows[-1]),flush=True)
    t=np.concatenate(times);a=get(ORIGINAL/'y2017/data_audit.json')
    assert len(t)==a['train_rows'] and hashlib.sha256(t.tobytes()+np.concatenate(ids).tobytes()).hexdigest()==a['train_key_sha256']
    k=np.concatenate(keys);X=np.concatenate(rows);ok=np.concatenate(valid)
    assert X.shape==(3133153,58) and k.max()//64<start('2018-01')
    p=forward(models,X);diff=[]
    for j,path in enumerate(info):
        saved=np.load(path.replace('.pt','_validation.npy'))
        err=float(np.max(abs(saved-np.where(ok,p[:,j],0.))));assert err<1.e-8,err
        diff.append(err)
    ix=k.argsort();k=k[ix];p=p[ix]
    for mo in np.arange(np.datetime64('2017-01'),np.datetime64('2018-01')):
        m=str(mo);l,h=k.searchsorted([start(m)*64,start(str(mo+1))*64])
        np.testing.assert_array_equal(k[l:h],load_month(CACHE,m)['k'])
        pairs[m]=save(SFILES/(m+'.npz'),key=k[l:h],p=p[l:h])
    lock(ROOT/'previous_audit.json',dict(script=sha(Path(__file__)),models=info,source=sources(),pairs=pairs,
              rows=len(k),prefix=prefix,errors=diff,train=len(t)))
    print('complete',len(k),diff)
if __name__=='__main__':run()

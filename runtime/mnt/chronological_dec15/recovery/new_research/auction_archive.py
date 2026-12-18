"""Historical microstructure checks. The time range is strictly before 2018."""
from previous_session import *
from lagged_archive import apply
from concurrent.futures import ThreadPoolExecutor
FAMILIES=['constrained_vwap','tick_state','clock_activity']
DEPTH=[11,12,11]
DATES=Path('/tmp/dec15_auction_development')
LOG=[Path('/mnt/logs')/('futures_'+v+'_v1') for v in FAMILIES]
def routines():
    fn,_,blocks=functions()
    return fn,blocks,[module(MICRO/(v+'.py')).transform for v in FAMILIES]
def raw_features(d,tools):
    fn,blocks,builders=tools
    t,op=fn(d,blocks)
    return t,np.column_stack((op,*[f(d,blocks) for f in builders]))
def models():
    audit=get(ROOT/'previous_audit.json');weights={};nets=[]
    assert audit['source']==sources() and audit['script']==sha(ROOT/'previous_session.py')
    for i,(v,path) in enumerate(zip(FAMILIES,LOG)):
        spec=get(path/'gpu_plan.json');man=path/'features/manifest.json';a=get(path/'gpu_logs/y2017/data_audit.json')
        assert spec['feature_manifest_sha']==sha(man) and spec['columns']==get(man)['features']
        assert sha(MICRO/(v+'.py'))==get(man)['code_sha256']
        assert a['cutoff']=='2017-01-01' and a['max_train_label_end']<start('2017-01') and a['train_rows']==audit['train']
        assert all(w['train']==a['train_key_sha256'] and w['cut']==a['max_train_label_end'] for w in audit['models'].values())
        for kind in ['open_flow','open_flow_'+('tick' if i==1 else v)]:
            tag=kind+'_s17_e8';f=Path('/mnt/models')/path.name/'y2017'/(tag+'.pt')
            assert sha(f)==get(path/'gpu_logs/y2017'/(tag+'.json'))['checkpoint_sha256']
            ck=torch.load(f,map_location='cpu')
            assert ck['plan']==spec and ck['audit']==a and ck['year']==2017 and ck['seed']==17 and ck['kind']==kind
            d=46 if kind=='open_flow' else 46+DEPTH[i]
            np.testing.assert_array_equal(ck['feature_indices'],np.arange(d))
            net=Net();net.layers[0]=nn.Linear(d,128);net.load_state_dict(ck['state'])
            offset=46+sum(DEPTH[:i]);ci=list(range(46))+list(range(offset,offset+d-46))
            sc=ck['scaler']
            nets.append((net.eval().requires_grad_(False).cuda(),ci,{k:sc[k][:d] for k in ['mean','std']}))
            weights[str(f)]=dict(sha=sha(f),manifest=sha(man),last=a['max_train_label_end'],train=a['train_key_sha256'],columns=ci)
    return nets,weights
def predict(nets,X):
    pred=np.column_stack([apply([(model,list(range(len(ci))),sc)],X[:,ci])[:,0] for model,ci,sc in nets])
    for j in (2,4):np.testing.assert_allclose(pred[:,0],pred[:,j],atol=1.e-8,rtol=1.e-6)
    return pred
def run():
    nets,weights=models();cat,_=verify_cache(CACHE);names=cat['names']
    assert names==sorted(names)
    manifests=[get(FLOW/'feature_manifest.json')['symbols']]+[get(r/'features/manifest.json')['entries'] for r in LOG]
    K=[];P=[];ok=[];digest={};errors=[]
    for sid,name in enumerate(names):
        root=SCACHE/name;meta=get(root/'meta.json')
        assert sha(RAW/(name+'.csv'))==cat['raw'][name]['sha']==meta['source_sha256']
        t=np.load(root/'t.npy',mmap_mode='r');i,j=t.searchsorted([start('2017-01'),start('2018-01')])
        if i==j:continue
        x=[np.load(root/'x.npy',mmap_mode='r')[i:j]]
        for spec,path in zip(manifests,[FLOW]+LOG):
            f=path/'features'/(name+'.npy')
            assert sha(f)==spec[name]['sha256'] and spec[name]['rows']==j
            x.append(np.load(f,mmap_mode='r')[i:j])
        v=np.column_stack(x);assert v.shape==(j-i,80)
        digest[name]=hashlib.sha256(v[:,37:].tobytes()).hexdigest()
        K.append(t[i:j]*64+sid);P.append(predict(nets,v))
        ok.append(np.load(root/'close_valid.npy',mmap_mode='r')[i:j])
    k,p,valid=map(np.concatenate,(K,P,ok))
    assert len(k)==3133153 and k.max()//64<start('2018-01')
    for j,f in enumerate(weights):
        ref=np.load(f.replace('.pt','_validation.npy'))
        diff=float(np.max(abs(ref-np.where(valid,p[:,j],0.))))
        assert diff<2.e-8,diff
        errors.append(diff)
    ix=k.argsort();k=k[ix];p=p[ix][:,[0,1,3,5]]
    DATES.mkdir();files={}
    for mo in np.arange(np.datetime64('2017-01'),np.datetime64('2018-01')):
        m=str(mo);a,b=k.searchsorted([start(m)*64,start(str(mo+1))*64])
        np.testing.assert_array_equal(k[a:b],load_month(CACHE,m)['k'])
        files[m]=save(DATES/(m+'.npz'),key=k[a:b],p=p[a:b])
    lock(ROOT/'auction_evidence.json',dict(script=sha(Path(__file__)),weights=weights,errors=errors,rows=len(k),files=files,
          history=sha(ROOT/'previous_audit.json'),digest=digest))
    print('verified',len(k),errors,flush=True)
if __name__=='__main__':run()

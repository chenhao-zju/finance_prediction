"""Rebuild network responses from cumulative raw-bar features, without test targets."""
from trajectory_source import *
from amplitude_source import COLUMNS,FACTORS,scaled
@torch.no_grad()
def response(models,x,ok):
    nobs=len(x)
    vals=np.empty((nobs,2,2,12),'f4')
    for i in range(0,nobs,16384):
        j=min(i+16384,nobs)
        for f,factor in enumerate(FACTORS):
            z=x[i:j].copy();z[:,COLUMNS]*=factor
            for b in [0,1]:
                if b:z[:,FLIP+[37,40,43]]*=-1
                for off in [0,6]:
                    _,mu,sd,n=models[off]
                    a=torch.as_tensor(archived.normalize(z[:,:n],mu,sd),device='cuda')
                    group=models[off:off+6]
                    if i==0:
                        for net,mean,std,size in group:
                            assert n==size and np.array_equal(mean,mu) and np.array_equal(std,sd)
                    vals[i:j,f,b,off:off+6]=torch.stack([net(a,None) for net,_,_,_ in group],dim=1).cpu().numpy()/1000.
    vals[~ok]=0
    a=vals.astype(float).reshape(nobs,2,2,6,2).mean(4).mean(2)
    return (a[:,1]-a[:,0]).clip(-.02,.02).astype('f4')
def reference(models,x,ok):
    z=np.column_stack([scaled(models,x,ok,f) for f in FACTORS]).astype(float)
    g=z.reshape(len(x),2,2,6,2).mean(4).mean(2)
    return (g[:,1]-g[:,0]).clip(-.02,.02).astype('f4')
from signals import verify_cache
INPUT=Path('/tmp/dec16_ampfit_inputs')
BODY=Path('/tmp/dec15_raw_only')
def prepare(body,cache,out,previous=None):
    if not __debug__:raise RuntimeError('enable assertions')
    evidence=get(ROOT/'trajectory_binding.json')
    assert evidence['code']==sha(ROOT/'trajectory_bind.py') and evidence['weights']==sha(ROOT/'trajectory_weights.json')
    assert evidence['choice']==sha(ROOT/'trajectory_validation.json')
    assert get(ROOT/'trajectory_archive.json')['code']==sha(ROOT/'trajectory_source.py')
    v=get(ROOT/'ampfit_validation.json')
    assert v['approved']==[146] and v['code']==sha(ROOT/'ampfit_dev.py')
    assert all(sha(ROOT/k)==d for k,d in v['modules'].items())
    assert v['report']['2017']['tested']['146']['rule']==['asymmetry',0,.3,'mix',1.]
    catalog=get(ROOT/'trajectory_weights.json')['years']
    cat,_=verify_cache(cache);bars=get(body/'bars.json')
    assert bars['symbols']==cat['names']
    out.mkdir(parents=True,exist_ok=False)
    pieces=[];seam=None;raw={}
    for sid,name in enumerate(cat['names']):
        if name not in bars['files']:continue
        meta=bars['files'][name];assert cat['raw'][name]['sha']==meta['sha']
        with np.load(body/(name+'.npz')) as f:k,x,c=f['k'],f['x'],f['close']
        assert np.all(k%64==sid) and len(k)==meta['rows'] and k[0]//64==meta['first'] and k[-1]//64==meta['last']
        assert k[0]//64>=start('2018-01')
        pieces.append((k,x,np.isfinite(c)&(c>0)))
        raw[name]=hashlib.sha256(k.tobytes()+x.tobytes()+c.tobytes()).hexdigest()
    k,x,c=map(np.concatenate,zip(*pieces));del pieces
    order=k.argsort();k=k[order];x=x[order];c=c[order];t=k//64
    assert np.all(np.diff(k)>0)
    ctx=context(k,x[:,[0,2,5]])
    if previous is None:
        assert len(k)==11571174 and t[0]==start('2018-01-02T08:59')
        past=lag(k,ctx)
    else:
        r=get(previous/'ready.json');seam=sha(previous/'ready.json')
        assert r['script']==sha(Path(__file__)) and r['evidence']==sha(ROOT/'trajectory_binding.json')
        assert r['tail']==sha(previous/'context.npz');old=restore(previous/'context.npz')
        assert t[0]>r['end'] and (old['k']//64==r['end']).all()
        past=lag(np.r_[old['k'],k],np.vstack([old['ctx'],ctx]))[len(old['k']):]
    j=int(t.searchsorted(t[len(t)//2],side='right'))
    if j<len(k):
        lo=int(t.searchsorted(t[j-1]))
        np.testing.assert_array_equal(lag(k[lo:],context(k[lo:],x[lo:,[0,2,5]]))[j-lo:],past[j:])
    tail=save(out/'context.npz',k=k[t==t[-1]],ctx=ctx[t==t[-1]])
    manifest={};previous_year=None;cutoffs={};checks={}
    if previous is None:
        assert raw==get(Path('/tmp/dec15_forest_inputs/ready.json'))['source']
    for mo in np.unique(t.astype('datetime64[m]').astype('datetime64[M]')):
        m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
        year=min(2021,int(m[:4]))
        if previous_year!=year:
            models,proof,_=nets(year)
            assert proof==catalog[str(year)]
            previous_year=year
        cutoffs[m]=proof['last'];assert cutoffs[m]<start(m)
        block=np.column_stack((x[i:j],past[i:j]))
        p=response(models,block,c[i:j])
        split=min(3071,len(block))
        prefix=reference(models,block[:split],c[i:i+split])
        np.testing.assert_allclose(prefix,p[:split],rtol=3.e-4,atol=1.e-7)
        checks[m]=float(abs(prefix-p[:split]).max())
        manifest[m]=save(out/(m+'.npz'),key=k[i:j],a=p)
        print('inferred',m,len(p),flush=True)
    lock(out/'ready.json',dict(script=sha(Path(__file__)),selection=sha(ROOT/'ampfit_validation.json'),evidence=sha(ROOT/'trajectory_binding.json'),files=manifest,source=raw,
          rows=len(k),end=int(t[-1]),body=sha(body/'bars.json'),cache=sha(cache/'catalog.json'),cutoffs=cutoffs,checks=checks,
          previous=seam,tail=tail))
    print('ready',len(k))
if __name__=='__main__':prepare(BODY,CACHE,INPUT)




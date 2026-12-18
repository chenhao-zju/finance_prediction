"""Forward pass from causally rebuilt raw-bar features, carrying 31 rows across boundaries."""
from memory_source import *
from parity_source import embed
from signals import verify_cache
INPUT=Path('/tmp/dec15_parity_inputs')
BODY=Path('/tmp/dec15_raw_only')
def infer(net,k,x,c):
    assert np.all(np.diff(k)>0) and (k%64==k[0]%64).all()
    left=segments(k//64,k%64)
    return np.ascontiguousarray(embed(net,x,left,np.isfinite(c)&(c>0))[0][:,128:192])
def prepare(body,cache,out,previous=None):
    if not __debug__:raise RuntimeError('enable Python assertions')
    net=models(2017);a=get(ROOT/'memory_archive.json')
    assert a['code']==sha(ROOT/'memory_source.py') and a['train']==sha(PROJECT/'train.py')
    assert a['transform']==sha(PROJECT/'prepare.py')
    assert all(a['years']['2017'][n]==v for n,v in net['proof'].items())
    arch=get(ROOT/'parity_archive.json');dev=get(ROOT/'parity_validation.json')
    assert arch['code']==sha(ROOT/'parity_source.py') and arch['original']==sha(ROOT/'memory_archive.json')
    assert dev['archive']==sha(ROOT/'parity_archive.json') and dev['grid'][dev['winner']]==['memory',0,.3]
    cat,_=verify_cache(cache);bars=get(body/'bars.json')
    assert bars['symbols']==cat['names']==net['audit']['symbols']
    out.mkdir(parents=True,exist_ok=False)
    pieces=[];tails=[];past=None;seam=None;split={};raw={}
    if previous is not None:
        r=get(previous/'ready.json');seam=sha(previous/'ready.json')
        assert r['script']==sha(Path(__file__)) and r['evidence']==sha(ROOT/'parity_archive.json')
        assert r['tail']==sha(previous/'parity.npz');past=restore(previous/'parity.npz')
    for sid,name in enumerate(cat['names']):
        if past is None:old=None
        else:
            mask=past['k']%64==sid
            old=[past[n][mask] for n in ['k','x','c']]
        if name not in bars['files']:
            if old is not None:tails.append(old)
            continue
        meta=bars['files'][name];assert cat['raw'][name]['sha']==meta['sha']
        with np.load(body/(name+'.npz')) as f:k,x,c=f['k'],f['x'],f['close']
        assert np.all(k%64==sid) and len(k)==meta['rows'] and k[0]//64==meta['first'] and k[-1]//64==meta['last']
        assert k[0]//64>net['proof']['last']
        if past is not None:assert k[0]//64>r['end']
        raw[name]=dict(k=digest(k),x=digest(x),close=digest(c))
        n=len(k)
        if old is not None:k,x,c=[np.concatenate(z) for z in zip(old,[k,x,c])]
        p=infer(net,k,x,c)
        # Restart inside a live session using only the preceding 31 records.
        if len(k)>100:
            j=len(k)//2
            lo=max(0,j-31);hi=min(len(k),j+96)
            q=infer(net,k[lo:hi],x[lo:hi],c[lo:hi])[j-lo:]
            err=float(np.max(abs(p[j:hi]-q)))
            assert err<1.e-5
            split[name]=err
        pieces.append((k[-n:],p[-n:]));tails.append([k[-31:],x[-31:],c[-31:]])
        print('emitted',name,n,flush=True)
    k,p=map(np.concatenate,zip(*pieces));order=np.argsort(k);k=k[order];p=p[order]
    assert np.all(np.diff(k)>0) and np.isfinite(p).all()
    if previous is None:assert len(k)==11571174 and k[0]//64==start('2018-01-02T08:59')
    months=np.unique((k//64).astype('datetime64[m]').astype('datetime64[M]'))
    manifest={}
    for mo in months:
        m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
        manifest[m]=save(out/(m+'.npz'),key=k[i:j],a=p[i:j])
    t,b,c=map(np.concatenate,zip(*tails))
    tail=save(out/'parity.npz',k=t,x=b,c=c)
    lock(out/'ready.json',dict(script=sha(Path(__file__)),evidence=sha(ROOT/'parity_archive.json'),files=manifest,source=raw,
          rows=len(k),end=int(k[-1]//64),body=sha(body/'bars.json'),cache=sha(cache/'catalog.json'),cut=net['proof']['last'],
          split=split,previous=seam,tail=tail))
    print('ready',len(k),max(split.values(),default=0.))
if __name__=='__main__':prepare(BODY,CACHE,INPUT)



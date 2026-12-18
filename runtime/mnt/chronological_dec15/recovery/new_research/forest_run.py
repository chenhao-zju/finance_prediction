"""Frozen tree trajectories, delayed by exactly one minute for all other-instrument features."""
from forest_source import *
from signals import verify_cache
INPUT=Path('/tmp/dec15_forest_inputs')
BODY=Path('/tmp/dec15_raw_only')
def prepare(body,cache,out,previous=None):
    if not __debug__:raise RuntimeError('enable assertions')
    nets,path,proof=models(2017);a=get(ROOT/'forest_archive.json')
    assert a['code']==sha(ROOT/'forest_source.py') and a['context']==sha(ROOT/'lagged_archive.py')
    assert all(a['years']['2017'][n]==v for n,v in proof.items())
    cat,_=verify_cache(cache);bars=get(body/'bars.json')
    assert bars['symbols']==cat['names']
    out.mkdir(parents=True,exist_ok=False)
    pieces=[];seam=None;raw={}
    for sid,name in enumerate(cat['names']):
        if name not in bars['files']:continue
        meta=bars['files'][name];assert cat['raw'][name]['sha']==meta['sha']
        with np.load(body/(name+'.npz')) as f:k,x,c=f['k'],f['x'],f['close']
        assert np.all(k%64==sid) and len(k)==meta['rows'] and k[0]//64==meta['first'] and k[-1]//64==meta['last']
        assert k[0]//64>proof['last']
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
        assert r['script']==sha(Path(__file__)) and r['evidence']==sha(ROOT/'forest_archive.json')
        assert r['tail']==sha(previous/'forest.npz');old=restore(previous/'forest.npz')
        assert t[0]>r['end'] and (old['k']//64==r['end']).all()
        past=lag(np.r_[old['k'],k],np.vstack([old['ctx'],ctx]))[len(old['k']):]
    j=int(t.searchsorted(t[len(t)//2],side='right'))
    if j<len(k):
        lo=int(t.searchsorted(t[j-1]))
        np.testing.assert_array_equal(lag(k[lo:],context(k[lo:],x[lo:,[0,2,5]]))[j-lo:],past[j:])
    tail=save(out/'forest.npz',k=k[t==t[-1]],ctx=ctx[t==t[-1]])
    manifest={}
    for mo in np.unique(t.astype('datetime64[m]').astype('datetime64[M]')):
        m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
        p=apply(nets,np.column_stack((x[i:j],past[i:j])),c[i:j])
        manifest[m]=save(out/(m+'.npz'),key=k[i:j],a=p)
        print('inferred',m,len(p),flush=True)
    lock(out/'ready.json',dict(script=sha(Path(__file__)),evidence=sha(ROOT/'forest_archive.json'),files=manifest,source=raw,
          rows=len(k),end=int(t[-1]),body=sha(body/'bars.json'),cache=sha(cache/'catalog.json'),cut=proof['last'],
          previous=seam,tail=tail))
    print('ready',len(k))
if __name__=='__main__':prepare(BODY,CACHE,INPUT)


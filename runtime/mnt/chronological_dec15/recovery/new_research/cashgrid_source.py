"""Causal unit conversion from a price grid and observed notional bounds. No labels."""
from tape import *
import pandas as pd
from numba import njit
from synchronous_dev import read,save,CACHE
from liquidity import infer
HIST=Path('/tmp/dec16_cashgrid_archive')
RAW=Path('/mnt/datasets/minDataSum')
STOCK=Path('/mnt/datasets/futures_cache')
@njit
def constrain(hi,lo,c,qty,amount,tick):
    out=np.zeros((len(c),8),np.float32)
    left=0.;right=1.e50;confirmed=0.;count=0
    for i in range(len(c)):
        h=hi[i];l=lo[i];p=c[i];q=qty[i];amt=amount[i];t=tick[i]
        if not (h>=p>=l>0. and q>0. and amt>0. and t>1.e-7):continue
        unit=amt/q
        a=unit/h;b=unit/l
        eps=max(1.e-9,.0002*t)
        ok=(b>=left*(1.-eps) and a<=right*(1.+eps))
        if not ok:
            left=a;right=b;count=0;confirmed=0.
        else:
            left=max(left,a);right=min(right,b)
            if right<left:left=right=(left+right)*.5
        count+=1
        # A single-price trade identifies the conversion. Otherwise intersect all observed ranges.
        if h==l:confirmed=unit/p
        mid=np.sqrt(h*l)
        bound=max(l,min(h,unit/((left+right)*.5)))
        gap=np.log(p/bound)
        out[i,0]=gap
        out[i,1]=min(8.,(right-left)/max(left,1.e-10)/t)
        out[i,2]=min(1.,count/60.)
        out[i,3]=1. if confirmed>0. else 0.
        # Only use a notional tick if it agrees with the observed range and the attainable total.
        raw=unit*(t*p)/mid
        candidate=np.rint(10.*raw)*.1
        trusted=False
        if candidate>0.:
            scale=candidate/(p*t)
            px=unit/scale
            ratio=amt/candidate
            relevant=(abs(ratio-np.rint(ratio))<.002 and abs(1./t-np.rint(1./t))<.003)
            trusted=(relevant and l*(1.-eps)<=px<=h*(1.+eps) and left*(1.-eps)<=scale<=right*(1.+eps))
            if trusted:bound=max(l,min(h,px))
        out[i,4]=np.log(p/bound)
        out[i,5]=1. if trusted else 0.
        out[i,6]=0. if ok else 1.
        out[i,7]=np.log(bound/mid)
    return out
def derive(t,d):
    u=infer(t,d)
    a=[d[col].to_numpy('f8') for col in ['High','Low','Close','Volume','Amount']]
    return constrain(*a,u[:,0].astype(float))
def build(raw,cache,dest,lo,hi,dev=False):
    assert lo<hi
    cat=get(cache/'catalog.json')
    assert len(cat['names'])==51
    if dev:assert hi==start('2018-01') and lo==start('2016-01')
    dest.mkdir(parents=True,exist_ok=dev);parts=[];prefix={};n=0
    for sid,name in enumerate(cat['names']):
        file=raw/(name+'.csv')
        if dev:
            # The timestamp index bounds CSV parsing. Only the earlier prefix is processed.
            path=STOCK/name
            assert get(path/'meta.json')['source_sha256']==cat['raw'][name]['sha']
            count=int(np.load(path/'t.npy',mmap_mode='r').searchsorted(hi))
            if count==0:continue
        else:count=None
        assert sha(file)==cat['raw'][name]['sha']
        d=pd.read_csv(file,nrows=count)
        t=d.Time.str[:16].to_numpy('datetime64[m]').astype('i8')
        assert np.all(np.diff(t)>0)
        if dev:assert t[-1]<hi and len(t)==count
        l,r=t.searchsorted([lo,hi])
        if l==r:continue
        d=d.iloc[:r];t=t[:r]
        val=derive(t,d);assert np.isfinite(val).all()
        cut=l+(r-l)//2
        np.testing.assert_array_equal(val[:cut],derive(t[:cut],d.iloc[:cut]))
        n+=r-l;prefix[name]=[int(t[r-1]),int(cut)]
        parts.append((t[l:]*64+sid,val[l:]))
        print(name,r-l,int(val[l:,5].sum()),flush=True)
    k,v=map(np.concatenate,zip(*parts));del parts
    ix=k.argsort();k=k[ix];v=v[ix];assert (np.diff(k)>0).all()
    months=(k//64).astype('datetime64[m]').astype('datetime64[M]')
    hashes={}
    for mo in np.unique(months):
        m=str(mo);sl=months==mo
        file=dest/(m+'.npz')
        if file.exists() and dev:
            hashes[m]=sha(file)
            with np.load(file) as h:
                np.testing.assert_array_equal(k[sl],h['key']);np.testing.assert_array_equal(v[sl],h['value'])
        else:hashes[m]=save(file,key=k[sl],value=v[sl])
    if dev:assert n==6214577 and len(hashes)==24
    lock(dest/'conversion.json',dict(code=sha(Path(__file__)),liquidity=sha(ROOT/'liquidity.py'),catalog=sha(cache/'catalog.json'),lo=int(lo),hi=int(hi),files=hashes,prefix=prefix,rows=int(n),exact=int(v[:,5].sum()),anchored=int(v[:,3].sum())))
    print('ready',n,len(hashes),int(v[:,5].sum()),flush=True)
if __name__=='__main__':
    build(RAW,CACHE,HIST,start('2016-01'),start('2018-01'),True)

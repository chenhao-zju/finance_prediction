"""Monthly raw observation regressions. The fitted trees and neural nets remain read-only."""
from contextual import *
import torch
from scipy.linalg import solve
from itertools import product
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
NAMES=['earned','geometry','shape','trade','season']
WIDTH=[207,380,25,342,336]
WINDOW=[6,24,0]
RIDGE=[.03,.3,3.,30.]
OPTIONS=list(product(WINDOW,RIDGE))
def verify_cache(work):
    catalog=get(work/'catalog.json')
    ctx=get(work/'context.json')
    assert ctx['catalog']==sha(work/'catalog.json') and ctx['program']==sha(ROOT/'contextual.py')
    assert all(sha(ROOT/k)==v for k,v in catalog['program'].items())
    return catalog,ctx
def load_month(work,m):
    catalog,ctx=verify_cache(work)
    a=work/(m+'.npz');b=work/(m+'-context.npz')
    assert sha(a)==catalog['files'][m]['sha'] and sha(b)==ctx['files'][m]['sha'] and ctx['files'][m]['cut']<start(m)
    with np.load(a) as u,np.load(b) as v:
        result={i:z[i] for z in (u,v) for i in z.files}
    assert start(m)<=result['k'][0]//64<=result['k'][-1]//64<start(str(np.datetime64(m,'M')+1))
    return result
def make(z):
    result={}
    # Bound peak memory. Every split is at a complete minute.
    k=z['k'];t=k//64
    pos=0
    while pos<len(k):
        end=t.searchsorted(t[min(pos+50000,len(k)-1)],side='right')
        left=t.searchsorted(t[pos]-1)
        rows=slice(left,end)
        for key,x in families(k[rows],z['h'][rows],z['u'][rows],z['micro'][rows],z['g1'],z['g2']):
            assert np.isfinite(x).all()
            if key not in result:result[key]=np.empty((len(k),x.shape[1]),'f4')
            result[key][pos:end]=x[pos-left:]
        pos=end
    assert [result[n].shape[1] for n in NAMES]==WIDTH
    return result
def multiply(a,w):
    t=torch.as_tensor(a,device='cuda',dtype=torch.float64)
    return (t@torch.as_tensor(w,device='cuda',dtype=torch.float64)).cpu().numpy()
def products(x,y,base,ok):
    # Last two columns are the matured target and baseline. Form moments only at next month.
    g=np.zeros((x.shape[1]+2,)*2)
    for lo in range(0,len(x),65536):
        j=slice(lo,lo+65536)
        a=np.column_stack((x[j],y[j],base[j]))[ok[j]]
        if len(a):
            t=torch.as_tensor(a,device='cuda',dtype=torch.float64)
            g+=(t.T@t).cpu().numpy()
    return g
def mature(k,c,cut):
    assert k[-1]//64<cut
    y,e=truth(k,c);ok=np.isfinite(y)
    assert (e[ok]<cut).all() and np.all(e[ok]>k[ok]//64)
    return y,ok,int(e.max())
def summary(m,z,x,base,cut):
    y,ok,last=mature(z['k'],z['c'],cut)
    stats={n:products(x[n],y,base,ok) for n in NAMES}
    return dict(m=m,last=last,n=int(ok.sum()),**stats)
def fit(g,r,center):
    d=np.sqrt(np.maximum(g.diagonal()[:-2],1.e-16))
    cov=g[:-2,:-2]/np.outer(d,d)
    b=g[:-2,-2]-center*g[:-2,-1]
    return solve(cov+r*np.eye(len(d)),b/d,assume_a='pos',check_finite=False)/d
def weights(book,m):
    assert all(q['m']<m and q['last']<start(m) for q in book)
    assert len(book)>0
    w={}
    for n in NAMES:
        series=[]
        for subset,center in [(book,0),([q for q in book if q['m']>='2018-01'],1)]:
            for h in WINDOW:
                if subset:
                    g=sum(q[n] for q in subset[-h:])
                    series.extend(fit(g,r,center) for r in RIDGE)
                else:series.extend([np.zeros(WIDTH[NAMES.index(n)])]*len(RIDGE))
        w[n]=np.column_stack(series)
    return w
def transform(x,w):
    return np.column_stack([multiply(x[n],w[n]) for n in NAMES]).astype('f4')
def save(file,**z):
    with file.open('xb') as f:np.savez(f,**z)
    file.chmod(0o444);return sha(file)
def restore(file):
    with np.load(file) as z:return {k:(z[k].item() if not z[k].ndim else z[k]) for k in z.files}
def warm(work):
    catalog,_=verify_cache(work)
    source=sha(Path(__file__))
    dest=work/'warm_valid';dest.mkdir(exist_ok=False)
    files={}
    for m in sorted(catalog['files']):
        if m>='2018-01':break
        z=load_month(work,m);x=make(z)
        rec=summary(m,z,x,np.zeros(len(z['k']),'f4'),start(str(np.datetime64(m,'M')+1)))
        files[m]=save(dest/(m+'.npz'),**rec)
        print('warm',m,rec['n'],flush=True)
        del x
    assert source==sha(Path(__file__))
    lock(dest/'warm.json',dict(files=files,script=source,catalog=sha(work/'catalog.json')))
if __name__=='__main__':warm(CACHE)


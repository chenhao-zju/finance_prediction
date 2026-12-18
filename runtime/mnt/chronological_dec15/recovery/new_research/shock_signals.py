"""Isolated two-family research protocol. Reuse only primitive causal computations."""
from impact import impact,lead
from signals import *
NAMES=['impact','lead']
WIDTH=[435,398]
def make(z):
    x=dict(impact=impact(z),lead=lead(z))
    assert [x[n].shape[1] for n in NAMES]==WIDTH and all(np.isfinite(a).all() for a in x.values())
    return x
def summary(m,z,x,base,cut):
    y,ok,last=mature(z['k'],z['c'],cut)
    return dict(m=m,last=last,n=int(ok.sum()),**{n:products(x[n],y,base,ok) for n in NAMES})
def weights(book,m):
    assert all(q['m']<m and q['last']<start(m) for q in book)
    w={}
    for n,d in zip(NAMES,WIDTH):
        series=[]
        for subset,center in [(book,0),([q for q in book if q['m']>='2018-01'],1)]:
            for h in WINDOW:
                if subset:
                    g=sum(q[n] for q in subset[-h:])
                    series.extend(fit(g,r,center) for r in RIDGE)
                else:series.extend([np.zeros(d)]*len(RIDGE))
        w[n]=np.column_stack(series)
    return w
def transform(x,w):
    return np.column_stack([multiply(x[n],w[n]) for n in NAMES]).astype('f4')
def warm(work):
    cat,_=verify_cache(work)
    dest=work/'warm_shock';dest.mkdir(exist_ok=False)
    files={}
    for m in sorted(cat['files']):
        if m<'2016-01':continue
        if m>='2018-01':break
        z=load_month(work,m);x=make(z)
        rec=summary(m,z,x,np.zeros(len(z['k']),'f4'),start(str(np.datetime64(m,'M')+1)))
        files[m]=save(dest/(m+'.npz'),**rec)
        print('warm',m,rec['n'],flush=True)
        del x
    lock(dest/'warm.json',dict(files=files,script=sha(Path(__file__)),catalog=sha(work/'catalog.json'),impact=sha(ROOT/'impact.py')))
if __name__=='__main__':warm(CACHE)


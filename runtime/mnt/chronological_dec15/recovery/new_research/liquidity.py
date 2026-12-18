"""Observable execution proxies. Prices, quantities and quote units are all inferred from bars."""
from market import *
DEPOT=Path('/tmp/value_observations')
def infer(t,d):
    o,h,l,c,q,amt,oi=[d[name].to_numpy('f8') for name in ['Open','High','Low','Close','Volume','Amount','Open Interest']]
    def log(p):return np.log(np.maximum(1.e-12,p))
    def prev(x):return np.r_[x[0],x[:-1]]
    def mean(x,n):return pd.Series(x).rolling(n,min_periods=1).mean().to_numpy()
    def lagmed(x,n):return pd.Series(x).rolling(n,min_periods=1).median().shift().to_numpy()
    valid=(q>0)&(amt>0)&(l>0)&(h>=l)&(c>=l)&(c<=h)
    low=log(l);high=log(h);mid=(low+high)/2;last=log(c)
    span=high-low;midgap=last-mid
    # Empirical smallest non-zero change in adjusted price, evaluated at the bar close.
    delta=np.column_stack([abs(c-o),h-c,c-l,h-o,o-l,h-l,abs(c-prev(c))])
    increment=np.min(np.where(delta>np.maximum(c,1.e-5)[:,None]*1.e-7,delta,np.inf),axis=1)
    tick=pd.Series(np.where(np.isfinite(increment),increment,np.nan)).rolling(120,min_periods=1).min().to_numpy()
    tick=np.where((tick>0)&(c>0),tick/np.maximum(c,1.e-12),0).clip(0,.02)
    eps=np.maximum(tick,1.e-7)
    cash=log(amt)-log(q)
    estimate=np.where(valid,cash-mid,np.nan)
    anchor=pd.Series(np.where(valid&(span<1.e-10),estimate,np.nan)).ffill(limit=480).shift().to_numpy()
    smooth=lagmed(estimate,60)
    # A preceding single-price bar identifies the notional conversion when compatible.
    def inside(v):return valid&(v>=low-.04*eps)&(v<=high+.04*eps)
    flat=cash-anchor
    slow=cash-smooth
    useflat=inside(flat);useslow=inside(slow)
    avg=np.where(useflat,flat,np.where(useslow,slow,mid))
    avg=np.clip(avg,low,high)
    avg=np.where(valid,avg,last)
    gap=last-avg
    side=gap/eps
    lastmove=last-prev(last);first=log(o)-prev(last)
    inst=np.maximum(q,0)
    size=np.log1p(inst);active=(inst>0).astype(float)
    interest=np.log1p(np.maximum(oi,0))
    turnover=inst/np.maximum(oi,1)
    staleness=np.arange(len(t))-np.maximum.accumulate(np.where((inst>0)|(t-prev(t)>1),np.arange(len(t)),0))
    amtflow=log(np.maximum(1.,amt))
    spread=2*np.sqrt(np.maximum(0.,-mean(lastmove*prev(lastmove)*(t-prev(t)==1),60)))
    cost=mean(abs(lastmove)*(t-prev(t)==1),60)
    # Use integer-tick tolerance to identify last trades; no hard-coded product conventions.
    out=np.column_stack((tick,gap,midgap,span,last-log(o),lastmove,first,
        gap/np.maximum(span,eps),midgap/np.maximum(span,eps),
        np.tanh(side),np.sign(side)*(abs(side)>.025),np.clip(span/eps,0,12),
        useflat,useslow,valid,inst>0,np.log1p(staleness),size,
        size-mean(size,120),mean(size,10)-mean(size,240),mean(active,60),
        interest-mean(interest,240),np.log1p(1000*turnover),spread,cost,
        amtflow-mean(amtflow,30),np.clip((oi-prev(oi))/np.maximum(1,inst),-1,1),
        np.sign(lastmove)*(abs(lastmove)>.02*eps),np.sign(midgap)*(abs(midgap)>.01*eps),
        np.sign(avg-mid)*(abs(avg-mid)>.01*eps),np.abs(gap)<.01*eps))
    out[:,:7]=out[:,:7].clip(-.05,.05);out[:,23:25]=out[:,23:25].clip(0,.025)
    return np.nan_to_num(out,nan=0.,posinf=0.,neginf=0.).astype('f4')
def build_raw(raw,cache,place,stop,first='2015-01'):
    place.mkdir(parents=True,exist_ok=False)
    catalog=get(cache/'catalog.json');top=start(stop)+1440
    arrays=[];tested=0;src={}
    for sid,name in enumerate(catalog['names']):
        path=raw/(name+'.csv');digest=sha(path)
        assert digest==catalog['raw'][name]['sha']
        d=pd.read_csv(path);t=d.Time.str[:16].to_numpy('datetime64[m]').astype('i8')
        n=t.searchsorted(top);t=t[:n];d=d.iloc[:n]
        if n==0:continue
        a=infer(t,d)
        ix=max(1,n//2)
        np.testing.assert_allclose(a[:ix],infer(t[:ix],d.iloc[:ix]),rtol=1.e-6,atol=1.e-9)
        assert np.isfinite(a).all()
        tested+=ix;src[name]=digest
        j=t.searchsorted(start(first));arrays.append((t[j:]*64+sid,a[j:]))
        print(name,n,flush=True)
    k,x=map(np.concatenate,zip(*arrays));del arrays
    order=k.argsort();k=k[order];x=x[order]
    files={};allrows=0
    for m,rec in catalog['files'].items():
        if m<first or start(m)>=top:continue
        lo,hi=k.searchsorted([start(m)*64,start(str(np.datetime64(m,'M')+1))*64])
        srcfile=cache/(m+'.npz');assert sha(srcfile)==rec['sha']
        with np.load(srcfile) as z:np.testing.assert_array_equal(k[lo:hi],z['k'])
        f=place/(m+'.npy')
        with f.open('xb') as stream:np.save(stream,x[lo:hi])
        files[m]=sha(f);allrows+=int(hi-lo)
    assert allrows==len(k)
    lock(place/'manifest.json',dict(script=sha(Path(__file__)),inputs=src,cache=sha(cache/'catalog.json'),
        files=files,prefix=int(tested),rows=allrows))
    print('finished',allrows,tested,flush=True)
if __name__=='__main__':build_raw(RAW,CACHE,DEPOT,'2021-02-02')


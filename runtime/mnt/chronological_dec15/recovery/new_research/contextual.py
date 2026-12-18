"""Only closed periods or contemporaneously observable trades reach a design row."""
from market import *
def cycles(t,r):
    # The return carried at t is earned over the preceding 30 observed bars.
    # Match past observations by the ending clock, never the starting time.
    sess=(t-360)//720
    start_ix=np.r_[0,np.flatnonzero(np.diff(sess))+1,len(t)]
    si=np.repeat(np.arange(len(start_ix)-1),np.diff(start_ix))
    age=np.arange(len(t))-start_ix[si]
    available=age>=30
    r=np.clip(r.astype(float),-.03,.03)
    total=np.r_[0.,np.cumsum(np.rint(r*2**36).astype('i8'))]
    def avg(a,b):return ((total[b]-total[a])/np.maximum(b-a,1)/2**36).astype('f4')
    a,b=start_ix[:-1],start_ix[1:]
    a=np.minimum(a+30,b)
    mid=(a+b)//2
    vals=np.column_stack([avg(a,b),avg(a,mid),avg(mid,b),avg(a,np.minimum(a+30,b)),avg(np.maximum(a,b-30),b)])
    v=np.vstack((np.zeros((48,5),'f4'),vals))
    hist=[v[si+48-h,0] for h in range(1,17)]
    features=[*hist,v[si+47,1:],v[si+46,1:]]
    for n in (4,12,24,48):
        cum=np.r_[0.,np.cumsum(v[:,0],dtype=float)]
        features.append((cum[si+48]-cum[si+48-n])/n)
    sort=(t%1440).argsort(kind='stable')
    u=t[sort]%1440
    pos=np.arange(len(t))
    left=np.maximum.accumulate(np.where(np.r_[True,np.diff(u)!=0],pos,0))
    c=np.r_[0,np.cumsum(available[sort])]
    z=np.r_[0,np.cumsum(np.rint(r[sort]*2**36).astype('i8'))]
    for h in (1,2,5,10,20,60,120,240):
        low=np.maximum(left,pos-h);f=np.empty(len(t),'f4')
        f[sort]=(z[pos]-z[low])/np.maximum(1,c[pos]-c[low])/2**36
        features.append(f)
    return np.column_stack(features).astype('f4')
def support(work):
    manifest=get(work/'catalog.json')
    assert manifest['program']=={q:sha(ROOT/q) for q in manifest['program']}
    pieces=[]
    for m,v in manifest['files'].items():
        f=work/(m+'.npz');assert sha(f)==v['sha']
        with np.load(f) as z:pieces.append([z[n] for n in ('k','r','u')])
    k,r,u=[np.concatenate(a) for a in zip(*pieces)];del pieces
    assert np.all(np.diff(k)>0)
    order=(k%64).argsort(kind='stable')
    out=np.empty((len(k),84),'f4')
    for sid,ix in enumerate(np.split(order,np.cumsum(np.bincount(k%64,minlength=51))[:-1])):
        if not len(ix):continue
        def make(a):
            t=k[a]//64;return np.column_stack((past(t,r[a]),per_symbol(t,r[a],u[a]),cycles(t,r[a])))
        out[ix]=make(ix)
        cut=len(ix)*2//3
        if cut>40:np.testing.assert_allclose(out[ix[:cut]],make(ix[:cut]),rtol=1e-6,atol=1e-8)
    assert np.isfinite(out).all()
    offset=0;result={}
    g1=np.zeros((3,51,51));g2=g1.copy()
    for m,v in manifest['files'].items():
        sl=slice(offset,offset+v['rows']);offset=sl.stop
        f=work/(m+'-context.npz')
        with f.open('xb') as stream:np.savez(stream,h=out[sl],g1=g1,g2=g2)
        result[m]=dict(sha=sha(f),cut=int(k[sl.start-1]//64) if sl.start else -1)
        assert result[m]['cut']<start(m)
        g1+=graph_stats(k[sl],r[sl])
        g2+=graph_stats(k[sl],u[sl,0])
    lock(work/'context.json',dict(files=result,catalog=sha(work/'catalog.json'),program=sha(Path(__file__))))
    print('contexts complete',len(out),flush=True)
def micro_design(k,x,m,g):
    sd,(broad,near,partial)=graphs(g)
    t=k//64;minute=t%1440;ids=k%64;age=x[:,22]
    v=np.maximum(m[:,11],1e-5)
    loc=m[:,9];ticket=m[:,10];side=m[:,19]
    price=np.column_stack((m[:,:8],loc,ticket,m[:,17:22],m[:,17:20]*v[:,None]))
    price[:,10:13]*=v[:,None]
    src=price[:,[0,1,2,3,4,6,7,8,9,10,11,12,13,14]]
    a,b,c=[peers(k,src,sd,w) for w in (broad,near,partial)]
    state=np.column_stack((src,a,b,c,src-b))
    tick=np.minimum(4,m[:,14]/v)
    spread=np.minimum(6,m[:,8]/v)
    opening=age<30;night=(minute>=1080)|(minute<360)
    pulse=np.column_stack((src[:,[0,2,4,6,7,8,9,13]],b[:,[0,2,4,6,7,8,9,13]]))
    regimes=[opening,night,opening&night,age<5,age==0,age==1,
             (minute>=660)&(minute<690),(minute>=810)&(minute<840),
             np.clip(m[:,12],-3,3),m[:,13],tick,spread,m[:,15]>0,m[:,16]>1,
             np.sign(ticket*loc),np.sign(b[:,0]*src[:,0]),np.minimum(abs(m[:,7])/v,6)]
    return np.column_stack((state,*[pulse*j[:,None] for j in regimes])).astype('f4')
def session_design(k,x,h,g):
    sd,(market,near,partial)=graphs(g)
    n=peers(k,h,sd,near);q=peers(k,h,sd,partial);b=peers(k,h,sd,market)
    p=np.column_stack((h,n,q,b))
    night=(((k//64-360)//720)%2).astype('f4')
    a=np.column_stack((h[:,:8],h[:,16:24],h[:,28:],q[:,:8],q[:,16:24],q[:,28:]))
    return np.column_stack((p,p*night[:,None],a*(x[:,22]<30)[:,None])).astype('f4')
def families(k,h,u,micro,g1,g2):
    x=h[:,:23]
    yield 'earned',encode(k,x,g1)
    yield 'geometry',extend_features(k,x,u,g1)
    yield 'shape',h[:,23:48]
    yield 'trade',micro_design(k,x,micro,g2)
    yield 'season',session_design(k,x,h[:,48:],g1)
if __name__=='__main__':support(CACHE)

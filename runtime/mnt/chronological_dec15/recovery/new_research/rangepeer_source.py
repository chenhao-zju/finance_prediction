"""Estimate a within-bar closing location from simultaneous peer candles. No fixed pairs."""
from afterpath_core import *
from pairfilter_source import covariance,environment
from functools import lru_cache
class Graph:
    def __init__(self,hist,m):
        self.rho,self.var=environment(hist,m)
        self.m=m
        self.partners=np.argsort(-np.abs(self.rho),axis=1,kind='stable')[:,:3]
    def __getitem__(self,key):
        # The prior-month graph is independent of the length of the current prefix.
        assert type(key)==slice
        return self
@lru_cache(maxsize=24)
def cov_month(m,h):
    a=load(m,h);k=a['k'];c=a['c']
    assert start(m)<=k[0]//64<=k[-1]//64<start(str(np.datetime64(m)+1))<=start('2018-01')
    return m,int(k[-1]//64),covariance(k,c)
def context(z,m):
    assert '2016-01'<=m<'2018-01'
    archive=get(ROOT/'geogate_history.json')['files']
    return Graph([cov_month(t,h) for t,h in archive.items() if t[:4]==m[:4] and t<m],m)
def locate(k,c,p,u,env,count):
    assert (np.diff(k)>0).all() and start(env.m)<=k[0]//64<=k[-1]//64<start(str(np.datetime64(env.m)+1))
    z=u.astype('f8');q=p.astype('f8')
    gap,mid,width,body=z[:,1:5].T;tick=z[:,0].clip(.000002,.004)
    risk=np.maximum(.6*tick,1.35*z[:,24]).clip(.00008,.003)
    active=(z[:,15]>0)&np.isfinite(c)&(c>0)
    scale=np.maximum(width,tick);fair=mid+q
    out=np.zeros((len(k),12));den=np.zeros(len(k))
    sid=k%64
    for rank in range(count):
        other=env.partners[sid,rank];match=k//64*64+other
        ix=k.searchsorted(match).clip(0,len(k)-1)
        r=env.rho[sid,other]
        keep=(k[ix]==match)&active[ix]&(sid!=other)&(abs(r)>.03)
        a=np.flatnonzero(keep);b=ix[a]
        if not len(a):continue
        assert np.all(k[a]//64==k[b]//64) and np.all(sid[a]!=sid[b])
        corr=r[a];beta=corr*np.sqrt(env.var[sid[a]]/env.var[sid[b]])
        beta=beta.clip(-3,3)
        # Project the peer's last price relative to its open, amount-weighted price and midrange.
        # A reversed relation exchanges the high and low via the absolute range multiplier.
        w=scale[a];bound=.5*width[a]
        move=beta*fair[b]
        upper=move-abs(beta)*.5*width[b]+bound-mid[a]
        lower=move+abs(beta)*.5*width[b]-bound-mid[a]
        norm=np.sign(corr)*w*fair[b]/scale[b]
        open_hat=beta*(body[b]+q[b])-body[a]
        cash_hat=beta*(gap[b]+q[b])-gap[a]
        mid_hat=move-mid[a]
        # Estimate the endpoint within the local interval, and the part outside it.
        loc=(cash_hat+open_hat+mid_hat)/3.+mid[a]
        inside=loc.clip(-bound,bound)-mid[a]
        beyond=loc-inside-mid[a]
        edge=np.where(move>=0,upper,lower)
        far=np.where(move>=0,lower,upper)
        agreement=np.sign((body[b]+q[b])*beta*body[a])
        val=np.column_stack([beta*mid[b],move,beta*(gap[b]+q[b]),beta*(body[b]+q[b]),norm,
             inside-q[a],beyond,edge-q[a],far-q[a],cash_hat-q[a],open_hat-q[a],(mid_hat-q[a])*agreement])
        weight=corr**2
        out[a]+=weight[:,None]*val
        den[a]+=weight
    score=out/(.15+den[:,None])
    band=risk[:,None]*3
    score=np.tanh(score/band)*band
    return score
def build(k,c,p,u,env,count):
    x=locate(k,c,p,u,env,count)
    traded=u[:,15]>0;busy=u[:,20]>.95
    tight=u[:,11]<1.5;edge=2.*np.abs(u[:,2])>=.98*u[:,3]
    gates=[~traded,traded&tight,traded&~tight,busy,~busy,np.tanh(u[:,18]),edge,~edge,np.sign(x[:,1]*p)]
    return np.column_stack([x,*[x*t[:,None] for t in gates]]).clip(-.04,.04).astype('f4')
NAMES=['location','inactive','narrow','wide','liquid','sparse','volume','edge','inside','agreement']
D=len(NAMES)*12
GROUPS={n:range(i*12,i*12+12) for i,n in enumerate(NAMES)}
GROUPS.update({'mapped':range(5),'error':range(5,12),'bar':range(48),'liquidity':range(48,84),'shape':range(84,120),'all':range(D)})
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,DIFF))
INPUTS=['rangepeer_source.py','pairfilter_source.py']


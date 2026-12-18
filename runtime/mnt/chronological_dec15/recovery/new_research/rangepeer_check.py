"""Rebuild month-frozen peer covariance and within-minute transfers without the searchsorted implementation."""
from rangepeer_source import *
def monthly(k,c):
    t=k//64;idx=np.unique(t)
    r=np.zeros((len(idx),51));m=np.zeros_like(r)
    for sid in range(51):
        rows=np.flatnonzero(k%64==sid);s=t[rows];prices=c[rows].astype(float)
        good=np.isfinite(prices)&(prices>0)
        mask=np.convolve(good.astype('i4'),np.ones(6,'i4'),'valid') if len(rows)>=6 else np.array([])
        if not len(mask):continue
        take=np.flatnonzero((s[5:]-s[:-5]==5)&((s[5:]-360)//720==(s[:-5]-360)//720)&(mask==6))+5
        ii=idx.searchsorted(s[take])
        r[ii,sid]=(np.log(prices[take])-np.log(prices[take-5])).clip(-.012,.012);m[ii,sid]=1
    return np.stack((r.T@r,(r*r).T@m,m.T@m))
def direct(k,c,p,u,env,rows):
    _,i=np.unique(k//64,return_inverse=True)
    table=np.full((i[-1]+1,51),-1,int);table[i,k%64]=np.arange(len(k))
    z=u.astype(float);q=p.astype(float)
    result={j:[] for j in [1,3]}
    counts=[0,0]
    for a in rows:
        s=k[a]%64;weights=env.rho[s];v=np.zeros(12);w=.15
        unit=max(.000002,min(z[a,0],.004))
        risk=max(.00008,min(max(.6*unit,1.35*z[a,24]),.003))
        for rank,t in enumerate(sorted(range(51),key=lambda x:-abs(weights[x]))[:3],1):
            b=table[i[a],t];r=weights[t]
            if b>=0 and z[b,15]>0 and np.isfinite(c[b]) and c[b]>0 and t!=s and abs(r)>.03:
                assert k[b]//64==k[a]//64
                counts[0]+=1
                if b>a:counts[1]+=1
                ratio=np.clip(r*np.sqrt(env.var[s]/env.var[t]),-3,3)
                midpoint=ratio*(q[b]+z[b,2])
                projected_open=ratio*(q[b]+z[b,4]);projected_cash=ratio*(q[b]+z[b,1])
                op=projected_open-z[a,4];cash=projected_cash-z[a,1]
                d=midpoint-z[a,2];high=.5*z[a,3]-z[a,2];low=-.5*z[a,3]-z[a,2]
                diff=(d+op+cash)/3.
                clipped=np.clip(diff,low,high)
                close=high+midpoint-.5*abs(ratio)*z[b,3]
                far=low+midpoint+.5*abs(ratio)*z[b,3]
                if midpoint<0:close,far=far,close
                size=max(z[a,3],unit)/max(z[b,3],np.clip(z[b,0],.000002,.004))
                v+=r*r*np.array([ratio*z[b,2],midpoint,projected_cash,projected_open,
                    np.sign(r)*size*(z[b,2]+q[b]),clipped-q[a],diff-clipped,close-q[a],far-q[a],cash-q[a],op-q[a],
                    (d-q[a])*np.sign(projected_open*z[a,4])])
                w+=r*r
            if rank in result:result[rank].append(3*risk*np.tanh(v/w/(3*risk)))
    return result,counts
def run():
    spec=get(ROOT/'geogate_history.json');proof={};rng=np.random.default_rng(18619)
    for year in ['2016','2017']:
        prev=[]
        for m,h in spec['files'].items():
            if not m.startswith(year):continue
            z=load(m,h);k,c,p,u=[z[f] for f in ['k','c','p','u']]
            a=monthly(k,c)
            np.testing.assert_allclose(a,covariance(k,c),rtol=1.e-11,atol=1.e-14)
            assert k[-1]//64<start(str(np.datetime64(m)+1))<=start('2018-01')
            if m[-2:] in ('03','06','09','12'):
                env=context(z,m);manual=Graph(prev,m)
                np.testing.assert_allclose(env.rho,manual.rho,atol=1.e-13,rtol=1.e-10)
                np.testing.assert_array_equal(env.partners,manual.partners)
                rows=rng.choice(len(k),1500,replace=False)
                ref,counts=direct(k,c,p,u,manual,rows);err=[]
                for j in [1,3]:
                    raw=locate(k,c,p,u,env,j)[rows]
                    np.testing.assert_allclose(raw,ref[j],atol=1.e-13,rtol=1.e-9)
                    err.append(float(np.max(np.abs(raw-ref[j]))))
                proof[m]=dict(rows=len(rows),matches=counts,max_error=err,latest=prev[-1][1],earliest=int(k[0]//64))
                print(m,counts,err,flush=True)
            prev.append((m,int(k[-1]//64),a))
    assert len(proof)==8
    lock(ROOT/'rangepeer_check.json',dict(months=proof,code=sha(Path(__file__)),source=sha(ROOT/'rangepeer_source.py'),archive=sha(ROOT/'geogate_history.json')))
if __name__=='__main__':run()

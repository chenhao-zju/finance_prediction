"""Recompute directed monthly moments and projection rows using explicit same-session timestamp matches."""
from timinglead_source import *
from rangepeer_check import monthly
def series(k,c,p,u):
    j=k.searchsorted(k-64);safe=(k[j]==k-64)&((k[j]//64-360)//720==(k//64-360)//720)
    valid=(c>0)&np.isfinite(c);keep=valid&valid[j]&safe
    v=np.log(np.where(valid,c,1.).astype(float));q=p.astype(float);g=u[:,1].astype(float)
    a=np.column_stack([v,v+q,v-g]);x=np.where(keep[:,None],a-a[j],0.)
    return np.column_stack([x,q+g,q+u[:,2],q+u[:,4]])
def stats(k,c,p,u):
    x=series(k,c,p,u)[:,:3].clip(-.005,.005)
    t=k//64;base=t[0];blocks=[*monthly(k,c)]
    # Absolute clock positions provide an independent join, including missing minutes and short breaks.
    for lag in (1,5):
        valid=((t-360)//720==(t-lag-360)//720)
        for j in range(3):
            a=np.zeros((int(t[-1]-base+1),51));a[t-base,k%64]=x[:,j]
            b=a.copy();b[t[~valid]-base]=0.
            blocks.append(b[lag:].T@a[:-lag])
    return np.array(blocks)
def direct(k,c,p,u,env,rows):
    x=series(k,c,p,u);s=k%64
    lookup={int(v):j for j,v in enumerate(k)}
    partner=[sorted(range(51),key=lambda j:-abs(r[j]))[:3] for r in env.r]
    result=np.zeros((2,len(rows),12,6));n=0
    for m,a in enumerate(rows):
        den=.15;f=s[a];tick=np.clip(u[a,0],.000002,.004);scale=3.*np.clip(max(.6*tick,1.35*u[a,24]),.00008,.003)
        if not (np.isfinite(c[a]) and c[a]>0):continue
        for other in partner[f]:
            b=lookup.get(int((k[a]//64)*64+other));r=env.r[f,other]
            if b is None or abs(r)<=.03 or other==f or u[b,15]<=0 or not (np.isfinite(c[b]) and c[b]>0):continue
            assert k[a]//64==k[b]//64
            beta=np.clip(r*np.sqrt(env.var[f]/env.var[other]),-3.,3.)
            z=env.direction[:,f,other,None]*r**2
            result[0,m]+=z*(beta*x[b])
            result[1,m]+=z*(beta*x[b]-x[a])
            n+=1;den+=r**2
        result[:,m]=scale*np.tanh(result[:,m]/den/scale)
    return result.reshape(2,len(rows),72),n
def run():
    base=get(ROOT/'barrevision_history.json');proof={};rng=np.random.default_rng(17034)
    for yr in ('2016','2017'):
        previous=[]
        for m,h in base['files'].items():
            if not m.startswith(yr):continue
            z=load(m,h);k,c,p,u=[z[f] for f in ('k','c','p','u')]
            assert k[-1]//64<start(str(np.datetime64(m)+1))<=start('2018-01')
            a=stats(k,c,p,u);v=observe(k,c,p,u)
            np.testing.assert_allclose(a,v,atol=1.e-13,rtol=1.e-9)
            if m[-2:] in ('03','06','09','12'):
                env=Timing(previous,m);actual=context(z,m)
                np.testing.assert_allclose(actual.direction,env.direction,atol=1.e-9)
                np.testing.assert_array_equal(actual.partners,env.partners)
                rows=rng.choice(len(k),1200,replace=False)
                ref,count=direct(k,c,p,u,env,rows);errors=[]
                t=int(k.searchsorted((k[len(k)//2]//64+1)*64))
                pc=p.copy();pc[t:]=0;uc=u.copy();uc[t:]=0;cc=c.copy();cc[t:]=1.
                for mode in range(2):
                    q=build(k,c,p,u,actual,mode)
                    np.testing.assert_allclose(q[rows],ref[mode],atol=2.e-11,rtol=3.e-7)
                    errors.append(float(abs(q[rows]-ref[mode]).max()))
                    np.testing.assert_array_equal(q[:t],build(k,cc,pc,uc,actual,mode)[:t])
                proof[m]=dict(rows=len(rows),matches=count,largest=errors,unchanged=t,last=previous[-1][1],first=int(k[0]//64))
                print(m,proof[m],flush=True)
            previous.append((m,int(k[-1]//64),a))
    assert len(proof)==8
    lock(ROOT/'timinglead_audit.json',dict(code=sha(Path(__file__)),source=sha(ROOT/'timinglead_source.py'),archive=sha(ROOT/'barrevision_history.json'),proof=proof))
if __name__=='__main__':run()

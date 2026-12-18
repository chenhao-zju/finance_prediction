"""Paired comparison of real historical bars and the same network with normalized lag features set to zero."""
from lagregime_dev import *
INPUTS=INPUTS+['lagregime_dev.py']
WORK=Path('/tmp/dec16_lagpartial_dev')
NAMES=['early','late','diff','renew','clock','gap','light','heavy','peak','edge','again','age']
D=6*len(NAMES)
GROUPS={n:range(i*6,i*6+6) for i,n in enumerate(NAMES)}
GROUPS.update({'first':range(18),'second':range(18,36),'both':range(36),'third':range(36,D),'all':range(D),
    'limited':list(range(6))+list(range(30,36))})
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,DIFF))
def design(k,c,p,u,env):
    a,r,e,s=channels(env)
    o,i,first,v=layout(k,c);z=u[o].astype(float);q=p[o,None].astype(float)
    t=k[o]//64;j=np.maximum(i-1,first)
    act=z[:,15]>0;last=np.maximum.accumulate(np.where(act|(i==first),i,0))
    prev=np.maximum(first,last[j]);d=i-prev
    def pair(x):
        left,right=np.split(x[o,2:4]-x[o,4:6],2,axis=1)
        main=x[o,2:4]-x[o,:2]
        return np.column_stack([left,right,main,x[o,2:4]-q])
    raw=pair(a);odd=pair(r);sym=pair(e)
    early=np.column_stack((raw[:,:2],odd[:,:2],sym[:,:2]))
    lag=odd-odd[prev]
    delayed=(d>=2)&(i>first)
    clock=(t-t[prev]>d)
    tick=z[:,0].clip(.000002,.004)
    vol=np.maximum(tick*.6,1.35*z[:,24]).clip(.00008,.003)
    pressure=np.tanh((v-v[prev]-z[:,1]+z[prev,1])/vol)
    ratio=np.tanh(z[:,17]-z[prev,17])
    edge=np.sign(pressure*np.sign(z[:,2]))
    terms=[early,odd,lag,lag*(delayed&act)[:,None],odd*clock[:,None],lag*ratio[:,None],
        odd*(act&(z[:,11]<1.5))[:,None],odd*(act&(z[:,11]>=1.5))[:,None],
        early*np.tanh(z[:,18:19]),early*edge[:,None],odd[prev]*(act&delayed)[:,None],
        odd[last]*np.tanh((i-last)/5)[:,None]]
    out=np.empty((len(k),D),'f4')
    out[o]=np.column_stack(terms).clip(-.04,.04)
    return out
if __name__=='__main__':run(sys.modules[__name__])

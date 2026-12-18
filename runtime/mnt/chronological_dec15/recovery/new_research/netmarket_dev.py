from overlap_core import *
TRIAL=Path('/tmp/dec16_netmarket_trials')
D=72
GROUPS={key:list(range(i*6,(i+1)*6)) for i,key in enumerate(['level','prior','revision','direction','trend','surprise','conflict','quiet','active','flow','stale','value'])}
GROUPS.update(market=list(range(36)),impact=list(range(36,72)),all=list(range(D)))
def design(k,c,p,u,net):
    o,row,first,v,j=layout2(k,c)
    z=u.astype(float);t=k//64
    prev=np.empty(len(k),int);prev[o]=o[j]
    prev=np.where(t==t[prev]+1,prev,np.arange(len(k)))
    value=np.empty(len(k));value[o]=v;r=value-value[prev]
    a,b,d,e=directions(net)
    scale=np.maximum(.6*z[:,0],1.35*z[:,24]).clip(.00008,.003)
    traded=z[:,15]>0;high=(z[:,20]>.95)&traded
    bucket=np.cumsum(np.r_[True,t[1:]!=t[:-1]])-1
    def peer(x,gate):
        v=np.tanh(x/scale[:,None])*gate[:,None]
        n=np.bincount(bucket,gate.astype(float))[bucket]-gate
        total=np.column_stack([np.bincount(bucket,col) for col in v.T])
        return (total[bucket]-v)/np.maximum(1.,n)[:,None]*scale[:,None]*(n>=3)[:,None]
    now=peer(a,traded);prior=peer(a[prev],traded[prev]&(t!=t[prev]))
    rev=peer(a-a[prev]+r[:,None],high)
    odd=peer(b-b[prev]+r[:,None],high)
    diff=now-prior
    out=np.column_stack([now,prior,rev,odd,peer(b,high),diff,peer(e,traded),rev*(~traded)[:,None],
         rev*high[:,None],rev*np.tanh(z[:,18:19]),diff*(1.-z[:,20:21]),now*np.sign(p*z[:,1])[:,None]])
    return out.clip(-.02,.02).astype('f4')
GRID=[q for q in grid(GROUPS) if q[3] or q[-1]==0.]
if __name__=='__main__':run(sys.modules[__name__])

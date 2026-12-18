from overlap_core import *
TRIAL=Path('/tmp/dec16_netpath_trials')
from independent_sum import independent
D=72
GROUPS={n:list(range(18*i,18*i+18)) for i,n in enumerate(['event','five','quarter','half'])}
GROUPS.update({n:[i for i in range(D) if i%18//6==j] for j,n in enumerate(['terminal','difference','bias'])})
GROUPS.update(fast=list(range(36)),slow=list(range(36,72)),all=list(range(D)))
def design(k,c,p,u,net):
    o,row,first,v,j=layout2(k,c);s=k[o]%64
    z=u[o].astype(float);q=p[o].astype(float)
    a,b,d,e=directions(net[o])
    price=v+np.log1p(q)
    terminal=v[:,None]+np.log1p(np.clip(b,-.1,.1))
    diff=a-q[:,None]
    bias=np.sign(b)*abs(d)
    base=np.column_stack([terminal,diff,bias])
    sums=independent(s,base)
    act=(z[:,15]>0)
    last=np.maximum.accumulate(np.where((row==first)|act,row,0))
    sets=[]
    for h in [0,5,15,30]:
        left=last[j] if h==0 else np.maximum(first,row-h)
        prev=(sums[row]-sums[left])/np.maximum(1,row-left)[:,None]
        if h==0:prev=base[left]
        block=np.column_stack([terminal-prev[:,:6],prev[:,6:12],bias-prev[:,12:]])
        sets.append(block*(row>left)[:,None])
    out=np.empty((len(k),D),'f4')
    out[o]=np.column_stack(sets).clip(-.02,.02)
    return out
GRID=[q for q in grid(GROUPS) if q[3] or q[-1]==0.]
if __name__=='__main__':run(sys.modules[__name__])

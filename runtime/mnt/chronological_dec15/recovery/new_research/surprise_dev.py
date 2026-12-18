"""Same-minute surprise from the other instruments. Pool completed minutes only."""
from innovation_dev import *
TRIAL=Path('/tmp/dec16_surprise_trials')
D=120
GROUPS={name:range(12*i,12*i+12) for i,name in enumerate(['all','continuous','quiet','traded','inactive','elapsed','size','opening','scaled','narrow'])}
GROUPS.update({'joint':range(120),'states':range(12,60),'response':[j for j in range(120) if j%12<6],'previous':[j for j in range(120) if j%12>=6]})
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],STEPS))
def design(k,c,p,u):
    assert (np.diff(k)>0).all()
    s=k%64;t=k//64;phase=(t-360)//720;order=np.argsort(s,kind='stable')
    prev=np.empty(len(k),'i8');prev[order]=np.r_[order[0],order[:-1]]
    good=np.isfinite(c)&(c>0)
    valid=good&good[prev]&(s==s[prev])&(phase==phase[prev])&(t==t[prev]+1)
    v=np.log(np.where(good,c,1.).astype(float))
    tick,gap,mid,span,body,r=u[:,:6].astype(float).T
    q=p.astype(float)
    scale=np.maximum(u[:,24].astype(float)*1.35,tick*.6).clip(.00008,.003)
    innovation=(v-v[prev])+(q-q[prev])
    value=(v-v[prev])-gap+gap[prev]
    response=np.column_stack([innovation,value,v-v[prev],q-q[prev],q,q+gap])/scale[:,None]
    resp=(np.tanh(response)*valid[:,None])
    _,j=np.unique(t,return_inverse=True)
    def pool(active):
        n=np.bincount(j,weights=active.astype(float))[j]-active
        w=resp*active[:,None]
        return np.column_stack([np.bincount(j,weights=a)[j]-a for a in w.T])/np.maximum(n,4)[:,None]
    traded=u[:,15]>0;regular=u[:,20]>.95
    cross=pool(valid&traded&regular)
    earlier=pool(valid&traded)
    core=np.column_stack([cross,earlier[prev]*valid[:,None]])*scale[:,None]
    gates=[np.ones(len(k)),regular,~regular,traded,~traded,np.tanh(u[:,16]/2),np.tanh(u[:,18]),~valid,
           np.tanh(np.log(scale/.0005)),span<tick*1.5]
    return np.column_stack([core*g[:,None] for g in gates]).astype('f4')
if __name__=='__main__':run(sys.modules[__name__])

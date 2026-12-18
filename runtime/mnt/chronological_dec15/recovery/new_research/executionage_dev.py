from weighted_core import *
TRIAL=Path('/tmp/dec16_executionage_trials')
from independent_sum import independent
D=64
GROUPS={n:list(range(i*8,(i+1)*8)) for i,n in enumerate(['fresh','quiet','active','renew','flat','stuck','wide','narrow'])}
GROUPS.update({'life':list(range(32)),'state':list(range(32,64)),'all':list(range(D))})
def design(k,c,p,u):
    order,row,first,v=layout(k,c);j=np.maximum(row-1,first)
    sid=k[order]%64
    z=u[order].astype(float);q=p[order].astype(float)
    unit=z[:,0].clip(.000002,.004)
    gap,mid,span,body=z[:,1:5].T
    act=z[:,15]>0;change=abs(v-v[j])>.15*unit;avg=v-gap
    # First event is always a reset. No time or quote can be inherited across sessions.
    at=np.maximum.accumulate(np.where(act|(row==first),row,0))
    move=np.maximum.accumulate(np.where(change|(row==first),row,0))
    before=np.maximum(at[j],first)
    turnover=np.maximum.accumulate(np.where((span>unit*.5)|(row==first),row,0))
    lag=1.-1./(1.+row-at);age=1.-1./(1.+row-move)
    a=np.column_stack([q,q-q[at],v-avg[at],gap[at],q[at]+v-v[at],v-v[np.maximum(move-1,first)],
                       unit*np.tanh((v-avg[turnover])/unit),q-q[before]+v-v[before]])
    gates=[act,lag,act&(z[:,20]>.95),act&(row-before>1),age,(~act)&(row>move),span>=unit*1.5,act&(span<unit*1.5)]
    out=np.empty((len(k),D),'f4')
    out[order]=np.column_stack([a*g[:,None] for g in gates]).clip(-.02,.02)
    return out
GRID=list(product(GROUPS,[0,3],[.1,1.,10.],LOSS,OUTCOMES))
if __name__=='__main__':run(sys.modules[__name__])

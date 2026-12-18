from cashgrid_core import *
TRIAL=Path('/tmp/dec16_cashpath_trials')
from independent_sum import independent
D=72
GROUPS={n:list(range(i*12,(i+1)*12)) for i,n in enumerate(['one','two','four','eight','fifteen','thirty'])}
GROUPS.update(fast=list(range(36)),slow=list(range(36,72)),joint=list(range(D)),volume=[i for i in range(D) if i%12 in (2,3,4,5)])
def design(k,c,p,u,cash):
    o,row,first,v=layout(k,c);z=u[o].astype(float);q=p[o].astype(float)
    g=cash[o,4].astype(float)
    avg=v-g
    old=v-z[:,1];volume=np.expm1(z[:,17].clip(0,18))
    tick=z[:,0].clip(.000002,.004)
    flow=np.clip((z[:,2]-g)/np.maximum(tick*.5,z[:,3]*.5),-1,1)
    state=np.column_stack([avg,old,volume,volume*avg,volume*old,volume*flow,volume*flow*g,volume*q])
    total=independent(k[o]%64,state);features=[]
    for h in [1,2,4,8,15,30]:
        j=np.maximum(first,row-h);m=np.maximum(row-j,1)
        prev=total[row]-total[j];d=prev[:,2].clip(1.)
        base=np.where(prev[:,2]>0,prev[:,3]/d,avg[j])
        oldbase=np.where(prev[:,2]>0,prev[:,4]/d,old[j])
        block=np.column_stack([avg-avg[j],g-g[j],avg-base,base-oldbase,prev[:,5]/d*tick,
            prev[:,6]/d,v-prev[:,0]/m,old-avg+(prev[:,0]-prev[:,1])/m,prev[:,7]/d+v-base,
            q+g-(q[j]+g[j]),tick*np.tanh((avg-base)/tick),g*np.sign((avg-base)*g)])
        features.append(block*(row>first)[:,None])
    out=np.empty((len(k),D),'f4');out[o]=np.column_stack(features).clip(-.02,.02)
    return out
GRID=list(product(GROUPS,[0,3],[.1,1.,10.],LOSS,OUTCOMES))
if __name__=='__main__':run(sys.modules[__name__])

from weighted_core import *
TRIAL=Path('/tmp/dec16_elasticity_trials')
D=80
GROUPS={n:list(range(i*10,(i+1)*10)) for i,n in enumerate(['base','fixed','varying','size','liquid','rare','tick','risk'])}
GROUPS.update({'spread':list(range(30)),'activity':list(range(30,60)),'all':list(range(D))})
def design(k,c,p,u):
    order,row,first,v=layout(k,c);j=np.maximum(row-1,first)
    z=u[order].astype(float);q=p[order].astype(float)
    unit=z[:,0].clip(.000002,.004);gap,mid,span,body=z[:,1:5].T
    risk=(1.35*z[:,24]).clip(.00008,.003);noise=np.tanh(z[:,23]/unit)
    tr=z[:,15]>0;r=v-v[j];avg=r-gap+gap[j]
    a=np.column_stack([q,gap,mid,r,body,avg,q-q[j]+r,unit*np.tanh(q/unit),unit*z[:,29],unit*z[:,9]])
    gates=[np.ones(len(k)),(span<unit*1.5)&tr,(span>=unit*1.5)&tr,np.tanh(z[:,18]),z[:,20]>.95,~tr,
          np.tanh(np.log(unit/risk)),noise]
    out=np.empty((len(k),D),'f4')
    out[order]=np.column_stack([a*g[:,None] for g in gates]).clip(-.02,.02)
    return out
GRID=list(product(GROUPS,[0,3],[.1,1.,10.],LOSS,OUTCOMES))
if __name__=='__main__':run(sys.modules[__name__])

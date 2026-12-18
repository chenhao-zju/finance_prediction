from weighted_core import *
TRIAL=Path('/tmp/dec16_phasecurve_trials')
D=80
GROUPS={n:list(range(i*8,(i+1)*8)) for i,n in enumerate(['early','late','night','pause','round','settle','deep','first'])}
GROUPS.update({'time':list(range(32)),'clock':list(range(32,64)),'all':list(range(D))})
def design(k,c,p,u):
    order,row,first,v=layout(k,c);j=np.maximum(row-1,first)
    t=k[order]//64;clock=t%1440
    z=u[order].astype(float);q=p[order].astype(float)
    unit=z[:,0].clip(.000002,.004);gap,mid,span,body=z[:,1:5].T
    r=v-v[j];age=row-first
    run=row-np.maximum.accumulate(np.where((row==first)|(t-t[j]>1),row,0))
    b=np.column_stack([q,gap,mid,body,r,q-q[j]+r,unit*z[:,29],r-gap+gap[j]])
    gates=[np.exp(-age/8.),np.tanh(age/80.),(clock<360)|(clock>=1080),
        (age>run)*np.exp(-run/8.),clock%5==0,clock%5==4,age>=90,age==0,
        np.cos(2*np.pi*clock/60),np.sin(2*np.pi*clock/60)]
    out=np.empty((len(k),D),'f4')
    out[order]=np.column_stack([b*g[:,None] for g in gates]).clip(-.02,.02)
    return out
GRID=list(product(GROUPS,[0,3],[.1,1.,10.],LOSS,OUTCOMES))
if __name__=='__main__':run(sys.modules[__name__])

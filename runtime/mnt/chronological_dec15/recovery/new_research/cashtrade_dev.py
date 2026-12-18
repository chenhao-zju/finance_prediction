from cashgrid_core import *
TRIAL=Path('/tmp/dec16_cashtrade_trials')
D=72
GROUPS={n:list(range(i*12,(i+1)*12)) for i,n in enumerate(['balance','distance','side','position','size','depth'])}
GROUPS.update(simple=list(range(36)),scale=list(range(36,72)),all=list(range(72)))
def design(k,c,p,u,cash):
    z=u.astype(float);q=p.astype(float);w=cash.astype(float)
    tick=z[:,0].clip(.000002,.004);span=z[:,3];mid=z[:,2];g=w[:,4]
    side=np.sign(mid);size=np.expm1(z[:,17].clip(0,18))
    mono=(span>=.5*tick)&(span<1.5*tick)&(z[:,15]>0)
    share=(np.abs(g)/np.maximum(span,tick*.5)).clip(0.,1.)
    away=share*size;here=(1.-share)*size
    imbalance=side*(1.-2*share)
    signed=side*tick
    demand=tick*imbalance
    signal=np.column_stack([signed,demand,signed*(here<2.5),signed*(away<2.5),demand*abs(imbalance),
            signed/np.sqrt(1.+here),signed/np.sqrt(1.+away),q,np.sign(q)*tick,g,z[:,4],z[:,5]])
    masks=[mono,mono*w[:,5],mono*(np.abs(z[:,4])<tick*.5),mono*z[:,26],mono*np.tanh(z[:,18]),
         ((span>=1.5*tick)&(np.abs(mid)>.49*span)&(z[:,15]>0))]
    return np.column_stack([signal*f[:,None] for f in masks]).clip(-.02,.02).astype('f4')
GRID=list(product(GROUPS,[0,3],[.1,1.,10.],LOSS,OUTCOMES))
if __name__=='__main__':run(sys.modules[__name__])

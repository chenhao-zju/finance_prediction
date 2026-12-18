"""Frozen multi-horizon term structure in units of expected traded observations."""
from diffcore import *
from tripleread_dev import context,INPUTS as ORIGIN
WORK=Path('/tmp/dec16_survivalcurve_dev')
INPUTS=ORIGIN+['tripleread_dev.py','driftcore.py']
D=64
NAMES=['rise','early','end','slope','scheduled','trade','burst','held']
GROUPS={n:range(i*8,i*8+8) for i,n in enumerate(NAMES)}
GROUPS.update({'smooth':range(32),'hazard':range(32,64),'all':range(D),
   'spread':[i for i in range(D) if i%8 in (1,2,3,4)],'shape':[i for i in range(D) if i%8 in (3,4,5,6)]})
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,DIFF))
def design(k,c,p,u,env):
    # A geometrically distributed waiting time is an approximation. No future activity is observed.
    a,b,h,j=((env[:,:4].astype(float)-env[:,4:])*.5).T
    rate=(u[:,20].astype(float)*60.+.5)/61.
    S=1.-rate
    s5=S**5;s15=S**15;s30=S**30
    d=(1.-s30).clip(.001)
    b5=(1.-s5)/d;b15=(1.-s15)/d
    unit=u[:,0].astype(float).clip(.000002,.004)
    risk=np.maximum(.6*unit,1.35*u[:,24]).clip(.00008,.003)
    curve=np.column_stack([h-j,b-a,h-b,a-b5*h,b-b15*h,a-b*b5/b15,h-p,j-p])
    gates=[np.ones(len(k)),s5,s15-s30,rate,np.sqrt(rate*(1.-rate)),
        (u[:,15]>0)*(u[:,11]<1.5),np.tanh(u[:,18]),np.tanh(u[:,16]/2.)]
    out=np.column_stack([curve*g[:,None] for g in gates])
    return out.clip(-.02,.02).astype('f4')
if __name__=='__main__':run(sys.modules[__name__])


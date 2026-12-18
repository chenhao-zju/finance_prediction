"""Estimate how often the last price was at either side of an earlier trade range."""
from innovation_dev import *
TRIAL=Path('/tmp/dec16_touches_trials')
D=144
GROUPS={name:[b*36+t*12+i for b in blocks for t in times for i in cols] for name,blocks,times,cols in [
 ('short',range(4),[0],range(12)),('medium',range(4),[1],range(12)),('long',range(4),[2],range(12)),
 ('overall',[0],range(3),range(12)),('single',[1],range(3),range(12)),('small',[2],range(3),range(12)),('wide',[3],range(3),range(12)),
 ('range',range(4),range(3),range(4)),('support',range(4),range(3),range(4,8)),('adjust',range(4),range(3),range(8,12)),
 ('split',[1,2,3],range(3),range(12)),('all',range(4),range(3),range(12))]}
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],STEPS))
def design(k,c,p,u):
    order=np.argsort(k%64,kind='stable');s=k[order]%64;t=k[order]//64;phase=(t-360)//720
    v=c[order].astype(float);valid=np.isfinite(v)&(v>0);v=np.log(np.where(valid,v,1.))
    row=np.arange(len(k));reset=np.r_[True,(np.diff(s)!=0)|(np.diff(phase)!=0)|~valid[1:]|~valid[:-1]]
    first=np.maximum.accumulate(np.where(reset,row,0))
    z=u[order].astype(float);tick,gap,mid,span,body,r=z[:,:6].T
    unit=tick.clip(.000002,.004);wide=span/unit
    active=z[:,15]>0
    price=v-mid;lo=price-.5*span;hi=price+.5*span
    volume=np.expm1(z[:,17].clip(0,17));q=p[order]
    a=np.zeros((len(k),9));blocks=[]
    for n in range(1,17):
        j=np.maximum(first,row-n);ok=active[j]&(row-n>=first)
        x=(v-lo[j])/unit;y=(hi[j]-v)/unit
        atlow=(abs(x)<.22);athigh=(abs(y)<.22);atlevel=atlow|athigh
        side=athigh.astype(float)-atlow;sgn=np.sign(mid[j]);direction=np.sign(v-v[j])
        edge=(x>-.22)&(y>-.22)
        size=volume[j];separate=(wide[j]>.5)&(wide[j]<1.5)
        imbalance=(mid[j]-gap[j])/unit
        a+=np.column_stack([ok,side,np.where(~edge,direction,0),np.where(edge,sgn,0),
            side*separate,atlevel,side*np.sqrt(size),np.sqrt(size)*atlevel,imbalance*atlevel*separate])*ok[:,None]
        if n not in [1,4,16]:continue
        den=np.maximum(a[:,0],1);signed=unit*a[:,1]/den
        part=a[:,5]/den;skew=unit*a[:,6]/a[:,7].clip(1.)
        blocks.append(np.column_stack([signed,unit*a[:,2]/den,unit*a[:,3]/den,unit*a[:,4]/den,
                 skew,unit*a[:,8]/den,part*gap,part*mid,q*part,signed*np.sign(q*mid),
                 signed*(z[:,20]>.95),signed*np.tanh(z[:,18])]))
    base=np.column_stack(blocks)
    mask=[np.ones(len(k)),wide<.5,(wide>=.5)&(wide<1.5),wide>=1.5]
    out=np.empty((len(k),D),'f4')
    out[order]=np.column_stack([base*g[:,None] for g in mask]).clip(-.02,.02)
    return out
if __name__=='__main__':run(sys.modules[__name__])

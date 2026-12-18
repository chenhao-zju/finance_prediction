from cashgrid_core import *
TRIAL=Path('/tmp/dec16_notional_trials')
D=64
GROUPS={n:list(range(i*8,(i+1)*8)) for i,n in enumerate(['simple','knot','new','error','checked','middle','wide','thin'])}
GROUPS.update(basic=list(range(32)),limits=list(range(32,64)),all=list(range(64)))
def design(k,c,p,u,cash):
    tick=u[:,0].astype(float).clip(.000002,.004);q=p.astype(float)
    old,mid,span=u[:,1:4].astype(float).T
    g0,unc,age,flat,g,proof,reset,skew=cash.astype(float).T
    narrow=(span<1.5*tick)&(u[:,15]>0)
    flow=np.tanh(u[:,18].astype(float))
    move=old-g;scale=np.maximum(span,tick)
    base=np.column_stack([g,g0,move,g-g0,skew,g-q,-tick*np.tanh(g/tick),tick*np.sign(skew)*(abs(skew)>.01*tick)])
    curve=np.column_stack([tick*np.tanh(4.*skew/scale),tick*skew/scale, tick*move/scale,
        g*abs(skew)/scale,g*np.sign(g*skew),g*(abs(skew)<.03*tick),g*flow,move*flow])
    gates=[1.-flat,unc.clip(0,1),proof,narrow,(span>=1.5*tick),1.-u[:,20].astype(float)]
    return np.column_stack([base,curve,*[base*h[:,None] for h in gates]]).clip(-.02,.02).astype('f4')
GRID=list(product(GROUPS,[0,3],[.1,1.,10.],LOSS,OUTCOMES))
if __name__=='__main__':run(sys.modules[__name__])

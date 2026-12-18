from overlap_core import *
TRIAL=Path('/tmp/dec16_revisionnet_trials')
D=72
GROUPS={key:list(range(i*6,(i+1)*6)) for i,key in enumerate(('raw','direction','even','disagree','price','oddprice','magnitude','signed','narrow','thin','large','balance'))}
GROUPS.update(pair=list(range(12)),level=list(range(24)),innovation=list(range(24,48)),gated=list(range(48,72)),all=list(range(D)))
def design(k,c,p,u,net):
    o,row,first,v,j=layout2(k,c)
    z=u[o].astype(float);q=p[o].astype(float)
    a,b,d,e=directions(net[o])
    r=(v-v[j])[:,None]
    f=a-a[j]+r;g=b-b[j]+r
    tick=z[:,0].clip(.000002,.004);flow=np.tanh(z[:,18]);gap=z[:,1]
    both=(z[:,3]<1.5*tick)&(z[:,15]>0)
    out=np.empty((len(k),D),'f4')
    out[o]=np.column_stack([a,b,d,e,f,g,d-d[j],e-e[j],f*both[:,None],f*(1.-z[:,20:21]),
              f*flow[:,None],g*np.sign(q*gap)[:,None]]).clip(-.02,.02)
    return out
GRID=[q for q in grid(GROUPS) if q[3] or q[-1]==0.]
if __name__=='__main__':run(sys.modules[__name__])

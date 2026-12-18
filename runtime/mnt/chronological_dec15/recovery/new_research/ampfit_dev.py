"""Matched deformation of price magnitudes. No future rows, unchanged neural parameters."""
from warmcore import *
from frontier_dev import layout
WORK=Path('/tmp/dec16_ampfit_dev')
INPUTS=['trajectory_source.py','amplitude_source.py','trajectory_archive.json','amplitude_archive.json','lagged_archive.py','parity_source.py']
NAMES=['low','high','slope','bend','asymmetry','offset','drift','quiet','fast','active','step','conflict','magnitude','peer','variance','slow']
D=len(NAMES)*6
GROUPS={s:range(i*6,i*6+6) for i,s in enumerate(NAMES)}
GROUPS.update({'odd':range(24),'both':range(36),'revisions':range(36,60),'adaptive':range(42,78),
 'all':range(D),'solo':[j for j in range(D) if j%6<3],'delayed':[j for j in range(D) if j%6>=3]})
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],['one','mix','full'],[1.,0.]))
def context(z,m):
    assert '2016-01'<=m<'2018-01'
    expr=get(ROOT/'amplitude_archive.json')
    assert expr['code']==sha(ROOT/'amplitude_source.py') and expr['prior']==sha(ROOT/'trajectory_archive.json')
    blocks=[]
    for tag in ('trajectory','amplitude'):
        a=get(ROOT/(tag+'_archive.json'))
        assert a['code']==sha(ROOT/(tag+'_source.py'))
        src=Path('/tmp/dec16_'+tag+'_history')/(m+'.npz')
        assert sha(src)==a['files'][m]
        with np.load(src) as f:
            np.testing.assert_array_equal(f['k'],z['k'])
            blocks.append(f['signal'])
    return np.column_stack(blocks)
def design(k,c,p,u,env):
    assert env.shape==(len(k),72)
    o,row,first,v=layout(k,c);j=np.maximum(row-1,first)
    f=env[o].astype(float).reshape(len(k),3,2,6,2)
    pos,neg=f.mean(4).transpose(2,0,1,3)
    a,b,d=((pos-neg)*.5).transpose(1,0,2)
    e,g,h=((pos+neg)*.5).transpose(1,0,2)
    low=2*b-a;high=.5*d-a
    slope=high-low;bend=high+low
    u=u[o].astype(float)
    price=u[:,0].clip(.000002,.004)
    risk=np.maximum(.6*price,1.35*u[:,24]).clip(.00008,.003)
    gate=(price/risk).clip(.05,2.)[:,None]
    active=(u[:,20]>.95)[:,None]
    step=np.tanh((v-v[j])/risk)[:,None]
    conf=np.sign(a*p[o,None])
    peer=np.tile(slope[:,3:]-slope[:,:3],(1,2))
    spread=(f[:,:,:, :,0]-f[:,:,:, :,1])*.5
    variance=spread[:,2,0]*.5-2*spread[:,1,0]
    mat=[low,high,slope,bend,h-g,g+h-2*e,slope-slope[j],slope*gate,slope/gate,
          slope*active,step*(h-g),conf*slope,slope*np.tanh(abs(a)/risk[:,None]),peer,variance,
          bend-bend[j]]
    out=np.empty((len(k),D),'f4');out[o]=np.column_stack(mat).clip(-.02,.02)
    return out
if __name__=='__main__':run(sys.modules[__name__])


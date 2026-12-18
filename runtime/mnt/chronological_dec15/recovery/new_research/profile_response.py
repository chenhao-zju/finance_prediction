"""Finite response of a frozen MLP to a single extra feature block. No label in design."""
from amend_core import *
from frontier_dev import layout
def source(z,m,name):
    assert '2016-01'<=m<'2018-01'
    rec=get(ROOT/(name+'_archive.json'))
    assert rec['code']==sha(ROOT/(name+'_source.py')) and rec['prior']==sha(ROOT/'triple_archive.json')
    proof=rec['years'][m[:4]]
    assert rec['rows']==6214577 and proof['last']<start(m[:4]+'-01')<=start(m) and max(proof['error'])<1.e-7
    a=read(Path('/tmp/dec16_'+name+'_history')/(m+'.npz'),rec['files'][m])
    np.testing.assert_array_equal(z['k'],a['k'])
    assert a['signal'].shape==(len(z['k']),12)
    return a['signal']
def build(k,c,p,u,env,odd):
    o,i,first,v=layout(k,c);z=u[o].astype(float);q=p[o].astype(float)
    a=env[o].astype(float);raw=a[:,:6];inv=a[:,6:]
    base,full,neutral,off,small,large=((raw-inv)*.5 if odd else raw).T
    valid=(abs(raw[:,0])+abs(raw[:,1])>0)
    unit=z[:,0].clip(.000002,.004);noise=np.maximum(.6*unit,1.35*z[:,24]).clip(.00008,.003)
    slope=large-small;curve=large+small-2*full
    effect=full-neutral;delta=full-base
    # Baseline, mean replacement and local sensitivity separate retraining and feature contributions.
    level=np.column_stack([delta,effect,full-off,slope,curve,full-q])
    level[~valid]=0.;blocks=[level]
    for lag in [1,5,30]:
        j=np.maximum(first,i-lag);blocks.append((level-level[j])*valid[:,None])
    for g in [z[:,15]==0,(z[:,15]>0)&(z[:,20]<=.95),z[:,20]>.95,z[:,11]<1.5,
              np.tanh(unit/noise),np.tanh(z[:,18]),np.tanh(z[:,16]/2.),np.tanh(abs(slope)/noise)]:
        blocks.append(level*g[:,None])
    blocks.append(np.column_stack([effect,neutral-base,full-off,off-neutral,base-q,neutral-q])*valid[:,None])
    blocks.append(np.column_stack([effect*(delta*effect>0),effect*(slope*effect>0),delta*(slope*delta>0),
                  slope*(slope*q<0),q*np.tanh(curve/noise)**2,delta*np.tanh(2*abs(curve)/noise)])*valid[:,None])
    out=np.empty((len(k),D),'f4');out[o]=np.column_stack(blocks).clip(-.02,.02)
    return out
NAMES=['level','one','five','thirty','idle','thin','active','narrow','tick','flow','wait','sensitivity','mask','consistent']
D=6*len(NAMES)
GROUPS={n:range(i*6,i*6+6) for i,n in enumerate(NAMES)}
GROUPS.update(path=range(24),liquidity=range(24,42),condition=range(24,72),all=range(D),
   matched=list(range(0,72,6)),perturb=[j for j in range(72) if j%6 in (3,4)])
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,DIFF))

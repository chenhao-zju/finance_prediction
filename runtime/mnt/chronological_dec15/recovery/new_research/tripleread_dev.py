"""Full, reflected and horizon-difference responses with a matched 30-observation control."""
from driftcore import *
from frontier_dev import layout
WORK=Path('/tmp/dec16_tripleread_dev')
INPUTS=['triple_source.py','triple_archive.json','parity_source.py','trajectory_archive.json','memory_archive.json']
NAMES=['curve','odd','even','gap','fair','stale','liquid','wide','risk','conflict','endpoint','signed']
D=len(NAMES)*10
GROUPS={g:range(i*10,i*10+10) for i,g in enumerate(NAMES)}
GROUPS.update({'level':range(30),'time':range(30,50),'small':[i for i in range(D) if i%10 in (0,1,5,6)],
  'long':[i for i in range(D) if i%10 in (2,3,4,7,8,9)],'residual':[i for i in range(D) if i%10 in (4,5,6,7)],
  'all':range(D)})
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,[1.]))
def context(z,m):
    assert '2016-01'<=m<'2018-01'
    h=get(ROOT/'triple_archive.json')
    assert h['code']==sha(ROOT/'triple_source.py') and h['prior']==sha(ROOT/'trajectory_archive.json')
    assert max(h['years'][m[:4]]['ends'])<start(m)
    a=read(Path('/tmp/dec16_triple_history')/(m+'.npz'),h['files'][m])
    np.testing.assert_array_equal(a['k'],z['k']);return a['signal']
def design(k,c,p,u,env):
    assert env.shape==(len(k),8)
    o,i,first,v=layout(k,c);j=np.maximum(i-1,first)
    raw=env[o,:4].astype(float);mirror=env[o,4:].astype(float)
    z=u[o].astype(float);q=p[o].astype(float);move=v-v[j]
    def parts(a):
        s,h,f,b=a.T
        return np.column_stack([s,h,f,b,f-b,h-s,f-h,f-2*h+s,s-f/6.,h-f*.5])
    level=parts(raw);odd=parts((raw-mirror)*.5);even=parts((raw+mirror)*.5)
    gap=level-level[j]
    fair=parts(raw-raw[j]+move[:,None])
    unit=z[:,0].clip(.000002,.004)
    risk=np.maximum(.6*unit,1.35*z[:,24]).clip(.00008,.003)
    stale=(z[:,15]==0);liquid=(z[:,20]>.95)
    b=[level,odd,even,gap,fair]
    gates=[stale,liquid,z[:,11]>1.5,np.tanh(unit/risk),
      np.sign(raw[:,0]*(raw[:,2]-raw[:,0])),np.sign(q*raw[:,2]),np.tanh(z[:,18])]
    for gate in gates:b.append(level*gate[:,None])
    out=np.empty((len(k),D),'f4')
    out[o]=np.column_stack(b).clip(-.02,.02)
    return out
if __name__=='__main__':run(sys.modules[__name__])


"""Matched intervention on 40 features, retaining the same network on both sides."""
from quantcore import *
from frontier_dev import layout
INPUTS=['geonet_source.py','geonet_archive.json','triple_source.py','triple_archive.json','memory_source.py','parity_source.py']
def context(z,m):
    assert '2016-01'<=m<'2018-01'
    h=get(ROOT/'geonet_archive.json')
    assert h['code']==sha(ROOT/'geonet_source.py') and h['prior']==sha(ROOT/'triple_archive.json')
    assert h['proof']['last']<start('2016-01')<=start(m)
    a=read(Path('/tmp/dec16_geonet_history')/(m+'.npz'),h['files'][m])
    np.testing.assert_array_equal(a['k'],z['k'])
    assert a['signal'].shape==(len(z['k']),24)
    return a['signal']
def channels(env):
    a=env[:,:12:2].astype(float);b=env[:,12::2].astype(float)
    spread=.5*(env[:,1:12:2].astype(float)+env[:,13::2].astype(float))
    return a,(a-b)*.5,(a+b)*.5,spread

WORK=Path('/tmp/dec16_geodiff_dev')
NAMES=['plain','odd','even','direct','paired','consensus','narrow','single','open','regular','conflict','uptick']
D=len(NAMES)*6
GROUPS={n:range(i*6,i*6+6) for i,n in enumerate(NAMES)}
GROUPS.update({'early':range(18),'lateblock':range(18,36),'pool':range(36),'gates':range(36,D),
    'all':range(D),'shortlong':list(range(6))+list(range(30,36))})
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,DIFF))

def design(k,c,p,u,env):
    raw,odd,even,sd=channels(env)
    def effect(x):
        a,b,d,e,f,g=x.T
        return np.column_stack((d-f,e-g,d-a,e-b,f-a,g-b))
    ro=effect(raw);do=effect(odd);eo=effect(even)
    a,b,d,e,f,g=odd.T
    direct=np.column_stack([d-f,e-g,ro[:,:2],eo[:,:2]])
    both=np.column_stack([a-p,b-p,d-p,e-p,f-p,g-p])
    turn=np.column_stack([d-e,a-b,f-g,(d-f)-(e-g),(d-a)-(e-b),p])
    order,i,start0,_=layout(k,c);age=np.empty(len(k),int);age[order]=i-start0
    gates=[u[:,11]<1.5,u[:,15]>0,age<30,u[:,20]>.95,(d-a)*(e-b)<0,np.tanh(u[:,18])]
    x=np.column_stack([ro,do,eo,direct,both,turn,*[direct*z[:,None] for z in gates]])
    return x.clip(-.04,.04).astype('f4')
if __name__=='__main__':run(sys.modules[__name__])

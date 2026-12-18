"""Measure the effect of passing the observed identity versus the learned unknown symbol, or a separate shared model."""
from identity_core import *
from frontier_dev import layout
INPUTS=['identity_source.py','identity_effect.py','identity_archive.json','triple_source.py','triple_archive.json','memory_source.py','parity_source.py']
def context(z,m):
    assert '2016-01'<=m<'2018-01'
    h=get(ROOT/'identity_archive.json')
    assert h['code']==sha(ROOT/'identity_source.py') and h['prior']==sha(ROOT/'triple_archive.json')
    assert h['rows']==6214577 and h['years'][m[:4]]['last']<start(m[:4]+'-01')<=start(m)
    a=read(Path('/tmp/dec16_identity_history')/(m+'.npz'),h['files'][m])
    np.testing.assert_array_equal(a['k'],z['k'])
    assert a['signal'].shape==(len(z['k']),12)
    return a['signal']
def build(k,c,p,u,env,baseline):
    assert baseline in (0,2)
    o,i,first,v=layout(k,c);q=p[o].astype(float);z=u[o].astype(float);r=env[o].astype(float)
    natural=r[:,1]-r[:,baseline];reverse=r[:,7]-r[:,6+baseline]
    signed=.5*(natural-reverse);bias=.5*(natural+reverse)
    spread=.5*(r[:,5]+r[:,11]) if baseline==2 else .5*(r[:,4]+r[:,10]+r[:,3]+r[:,9])
    unit=z[:,0].clip(.000002,.004)
    price=np.maximum(.6*unit,1.35*z[:,24]).clip(.00008,.003)
    d=spread/np.maximum(1.e-6,spread+abs(signed))
    level=np.column_stack([natural,signed,bias,signed*d,signed*(signed*q>0),q*np.tanh(signed/price)**2])
    blocks=[level]
    previous=np.maximum(i-1,first)
    valid=z[:,15]>0
    event=np.maximum.accumulate(np.where(valid|(first==i),i,0))
    for j in (previous,np.maximum(first,i-5),np.maximum(first,i-30),event[previous]):
        assert np.all((j>=first)&(j<=i))
        blocks.append(level-level[j])
    for mask in (~valid,valid&(z[:,20]<=.95),z[:,20]>.95,z[:,11]<1.5,
                 np.tanh(z[:,18]),np.tanh(z[:,16]/2.),np.sign(z[:,1]*signed),np.tanh(unit/price)):
        blocks.append(level*mask[:,None])
    a=np.column_stack(blocks)
    out=np.empty((len(k),D),'f4')
    out[o]=a.clip(-.02,.02)
    return out
NAMES=['level','minute','five','thirty','last_trade','quiet','thin','active','tight','volume','delay','alignment','tick']
D=len(NAMES)*6
GROUPS={n:range(i*6,i*6+6) for i,n in enumerate(NAMES)}
GROUPS.update(lags=range(6,30),all=range(D),activity=range(30,48),
        odd=[i for i in range(D) if i%6==1],even=[i for i in range(D) if i%6==2],
        confidence=[i for i in range(D) if i%6 in (3,4,5)])
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,DIFF))


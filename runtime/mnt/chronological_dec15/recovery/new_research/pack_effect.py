"""Frozen paired networks with different train-only input maps. Only causal prefix features."""
from revisit_core import *
from frontier_dev import layout
INPUTS=['pack_effect.py','pack_source.py','pack_scale.py','pack_scale.json','pack_archive.json','triple_source.py','triple_archive.json','memory_source.py']
def context(z,m):
    assert '2016-01'<=m<'2018-01'
    card=get(ROOT/'pack_archive.json');spec=get(ROOT/'pack_scale.json')
    assert card['code']==sha(ROOT/'pack_source.py') and card['scale']==sha(ROOT/'pack_scale.json')
    assert spec['code']==sha(ROOT/'pack_scale.py') and card['rows']==6214577
    assert spec['years'][m[:4]]['last']<start(m[:4]+'-01')
    details=card['years'][m[:4]]['checks']
    assert len(details)==4 and all(q['last']<start(m) and q['maximum']<1.e-7 for q in details.values())
    a=read(Path('/tmp/dec16_pairedpack_history')/(m+'.npz'),card['files'][m])
    np.testing.assert_array_equal(a['k'],z['k'])
    assert a['signal'].shape==(len(z['k']),14)
    return a['signal']
def build(k,c,p,u,env,style):
    assert style in ['relative','normalized']
    o,row,first,v=layout(k,c);a=env[o].astype(float);q=p[o].astype(float);z=u[o].astype(float)
    unit=z[:,0].clip(.000002,.004);risk=np.maximum(.6*unit,1.35*z[:,24]).clip(.00008,.003)
    mark=(a[:,1]+a[:,3])*.5;plain=(a[:,0]+a[:,2])*.5
    if style=='relative':
        left=a[:,1]-a[:,0];right=a[:,3]-a[:,2]
        speed=(a[:,5]+a[:,7]-a[:,4]-a[:,6])*.5
        spread=(a[:,12]+a[:,13])*.5
    else:
        left=a[:,1]-q;right=a[:,3]-q
        speed=(a[:,5]+a[:,7])*.5
        spread=(a[:,9]+a[:,11])*.5
    d=(left+right)*.5
    weight=abs(d)/(abs(d)+spread+1.e-7)
    level=np.column_stack([d,speed,d*weight,np.where(left*right>0,d,0.),d*(d*q>0),q*np.tanh(d/risk)**2])
    valid=(np.abs(a[:,:4]).sum(1)>0.)
    level[~valid]=0.
    blocks=[level]
    for lag in (1,5,30):
        prev=np.maximum(first,row-lag)
        blocks.append((level-level[prev])*valid[:,None])
    for gate in [z[:,15]==0,(z[:,15]>0)&(z[:,20]<=.95),z[:,20]>.95,z[:,11]<1.5,
                 np.tanh(unit/risk),np.tanh(z[:,18]),np.tanh(z[:,16]/2.),weight]:
        blocks.append(level*gate[:,None])
    # Treat member step-size sensitivity as uncertainty, never choose individual members by score.
    blocks.append(np.column_stack([d,np.minimum(abs(left),abs(right))*np.sign(d)*(left*right>0),
        mark-plain,mark-q,plain-q,q])*valid[:,None])
    blocks.append(np.column_stack([d*(abs(speed)<abs(d)),d*np.tanh(abs(speed)/risk),
        (d+.5*speed),(d-.5*speed),q*np.tanh(spread/risk),d*np.tanh(spread/risk)])*valid[:,None])
    out=np.empty((len(k),D),'f4');out[o]=np.column_stack(blocks).clip(-.02,.02)
    return out
NAMES=['level','one','five','thirty','quiet','thin','active','tight','tick','volume','delay','confidence','joint','speed']
D=len(NAMES)*6
GROUPS={n:range(i*6,i*6+6) for i,n in enumerate(NAMES)}
GROUPS.update(lags=range(24),activity=range(24,42),condition=range(24,72),all=range(D),
    linear=list(range(0,72,6)),conservative=list(range(2,72,6)))
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,DIFF))

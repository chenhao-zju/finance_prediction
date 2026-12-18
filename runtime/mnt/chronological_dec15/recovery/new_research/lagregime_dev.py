"""Matched intervention on 42 lagged OHLC, volume, interest and time features, retaining the same network on both sides."""
from afterpath_core import *
from frontier_dev import layout
INPUTS=['lagbar_source.py','lagbar_archive.json','triple_source.py','triple_archive.json','memory_source.py','parity_source.py']
def context(z,m):
    assert '2016-01'<=m<'2018-01'
    h=get(ROOT/'lagbar_archive.json')
    assert h['code']==sha(ROOT/'lagbar_source.py') and h['prior']==sha(ROOT/'triple_archive.json')
    assert h['proof']['last']<start('2016-01')<=start(m)
    a=read(Path('/tmp/dec16_lagbar_history')/(m+'.npz'),h['files'][m])
    np.testing.assert_array_equal(a['k'],z['k'])
    assert a['signal'].shape==(len(z['k']),24)
    return a['signal']
def channels(env):
    a=env[:,:12:2].astype(float);b=env[:,12::2].astype(float)
    spread=.5*(env[:,1:12:2].astype(float)+env[:,13::2].astype(float))
    return a,(a-b)*.5,(a+b)*.5,spread

WORK=Path('/tmp/dec16_lagregime_dev')
NAMES=['dormant','single','fresh','heavy','stuck','potential','age','exhaust','late','live','lock','turn']
D=6*len(NAMES)
GROUPS={n:range(i*6,i*6+6) for i,n in enumerate(NAMES)}
GROUPS.update({'first':range(18),'second':range(18,36),'both':range(36),'third':range(36,D),'all':range(D),
    'limited':list(range(6))+list(range(30,36))})
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,DIFF))
def design(k,c,p,u,env):
    raw,odd,even,sd=channels(env)
    tick=u[:,0].astype(float).clip(.000002,.004)
    scale=np.maximum(.6*tick,1.35*u[:,24]).clip(.00008,.003)[:,None]
    q=p.astype(float)[:,None];r=odd-q
    center=np.median(odd,axis=1)[:,None]
    dev=np.median(np.abs(odd-center),axis=1)[:,None]
    # A last-trade quote held through a run of inactive minutes should not accrue repeated independent evidence.
    o,i,first,v=layout(k,c);z=u[o].astype(float)
    event=z[:,15]>0
    j=np.maximum.accumulate(np.where((first==i)|event,i,0))
    stale=(i-j)[:,None]
    forecast=odd[o];base=q[o]
    init=forecast[j]-base[j];latest=forecast-base
    mod=forecast-forecast[j]+(v-v[j])[:,None]
    inactive=(~event)[:,None];active=~inactive
    prob=np.clip((60*z[:,20:21]+.5)/61.,0.,1.)
    expect=(1-prob)**30
    dispersion=sd[o];unit=scale[o]
    strength=(dispersion+unit)/(dispersion+unit+np.abs(mod))
    terms=[init*inactive,latest*inactive,latest*active*(z[:,11:12]<1.5),latest*active*(z[:,11:12]>=1.5),
       init*expect,latest*(expect-(1-prob)**5),init*np.tanh(stale/10),mod*inactive,
       (latest-init)*strength,init*inactive*(dispersion>unit),latest*expect**.5,
       init*inactive*np.sign((base-base[j])*mod)]
    out=np.empty((len(k),D),'f4')
    out[o]=np.column_stack(terms).clip(-.04,.04)
    return out
if __name__=='__main__':run(sys.modules[__name__])


from geodiff_dev import *
INPUTS=INPUTS+['geodiff_dev.py']
WORK=Path('/tmp/dec16_geostate_dev')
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

"""Evaluate chronology and distant-context effects on the original label."""
import numpy as np

from score_entry_cost import geometry, historical_ridge, ic, isolated, moments

YEARS=('2018','2019','2020','2021')
DELTAS=('distant_context','shuffled_context','chronological_order')


def audit(frames,count,months,arms):
    assert frames.shape==(38,10,30,30) and count.sum()==9803226
    full=frames.sum(axis=1)
    u=np.eye(29)
    h,k=.5384410736637347,.49373290686939475
    base=u[17]+(1.-h)*.125*u[18]+h*.5*u[19]+k*(u[22]-u[21])
    directions=np.stack((u[28]-u[26],u[27]-u[26],u[28]-u[27]))
    names=('p406_fixed',*arms,*[n+'_fixed' for n in DELTAS],
           *[n+'_matched' for n in DELTAS],'mature_joint')
    fixed=np.vstack((base,u[25:29],base+.125*directions))
    dates=np.asarray(months,dtype='datetime64[M]')
    output=[]
    for i,date in enumerate(dates):
        before=(dates>=date-13)&(dates<date-1)
        assert not before[max(0,i-1):].any()
        if before.sum()>=6:
            history=full[before].sum(axis=0)
            rms=np.sqrt(moments(history,directions)[:,0]/moments(history,base)[0])
            match=base+(.0625/np.maximum(rms,1.e-12))[:,None]*directions
            learned=historical_ridge(history,base,directions[:2])
        else:
            match=np.broadcast_to(base,directions.shape)
            learned=base
        weights=np.vstack((fixed,match,learned))
        output.append(moments(full[i],weights))
    scores=np.asarray(output)
    annual={}
    rng=np.random.default_rng(459)
    for y in YEARS:
        use=dates.astype('datetime64[Y]')==np.datetime64(y,'Y')
        v=scores[use]
        point=ic(v.sum(axis=0))
        g=full[use].sum(axis=0)
        old=geometry(g,27)
        info=dict(ic=dict(zip(names,point.tolist())),rows=int(count[use].sum()),
                   independent_ic={n:isolated(g,np.r_[d,0.],old) for n,d in zip(DELTAS,directions)})
        if len(v)==12:
            draw=((rng.integers(0,12,(20000,6,1))+np.arange(2))%12).reshape(-1,12)
            boot=ic(v[draw].sum(axis=1))
            info['paired_vs_p406']=dict(zip(names,np.quantile(boot-boot[:,[0]],[.025,.975],axis=0).T.tolist()))
            tests=(('long_ordered','long_common'),('long_ordered','long_rotated'),('long_common','recent_common'),
                   ('distant_context_matched','shuffled_context_matched'))
            info['paired_controls']={}
            for a,b in tests:
                i,j=names.index(a),names.index(b)
                info['paired_controls'][a+'_minus_'+b]=[float(point[i]-point[j]),
                     *np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist()]
        annual[y]=info
    floor={n:min(annual[y]['ic'][n] for y in YEARS[:3]) for n in names}
    return dict(annual=annual,floor=floor,columns=names,total_rows=int(count.sum()),months=months,
                monthly_moments=dict(zip(months,scores.tolist())))

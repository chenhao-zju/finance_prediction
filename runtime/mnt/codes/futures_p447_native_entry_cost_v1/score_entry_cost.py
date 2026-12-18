"""Evaluate native entry-cost forecasts against their matched controls and P406."""
import numpy as np


def moments(gram,weight):
    return np.stack((np.einsum('...i,ij,...j->...',weight,gram[:-1,:-1],weight),
                     weight@gram[:-1,-1],np.broadcast_to(gram[-1,-1],weight.shape[:-1])),axis=-1)


def ic(row):
    power,cross,y=np.moveaxis(row,-1,0)
    return cross/np.sqrt(power*y)


def geometry(gram, width):
    sub=gram[:width,:width]
    valid=sub.diagonal()>0.
    scale=np.sqrt(sub.diagonal()[valid])
    spectrum, axes=np.linalg.eigh(sub[np.ix_(valid,valid)]/np.outer(scale,scale))
    assert spectrum.min()>-1.e-8
    keep=spectrum>1.e-10
    transform=np.zeros((len(gram),keep.sum()))
    transform[np.flatnonzero(valid)]=(axes[:,keep]/scale[:,None])/np.sqrt(spectrum[keep])
    return transform


def isolated(g,direction,space):
    projected=space.T@g@direction
    remain=max(0.,float(direction@g@direction)-projected@projected)
    response=direction@g[:,-1]-projected@(space.T@g[:,-1])
    return float(response/np.sqrt(remain*g[-1,-1])) if remain>0. else 0.


def historical_ridge(g,base,deltas):
    a,b,_=moments(g,base)
    if b<=0.:
        return base
    gram=g[:-1,:-1]
    adjust=deltas-(deltas@gram@base/a)[:,None]*base
    cov=adjust@gram@adjust.T
    size=np.sqrt(np.maximum(a*1.e-12,cov.diagonal()))
    coefficients=np.linalg.solve(cov/np.outer(size,size)+.5*np.eye(len(size)),
                                 (adjust@g[:-1,-1])*a/b/size)
    corr=(coefficients/size)@adjust
    rms=np.sqrt(max(0.,float(corr@gram@corr))/a)
    return base+min(1.,.125/max(rms,1.e-12))*corr


def audit(frames,counts,support,months,arms):
    assert frames.shape==(38,10,31,31) and counts.sum()==9803226
    full=frames.sum(axis=1)
    late=frames[:,6:8].sum(axis=1)
    unit=np.eye(30)
    h,k=.5384410736637347,.49373290686939475
    base=unit[17]+(1.-h)*.125*unit[18]+h*.5*unit[19]+k*(unit[22]-unit[21])
    common,volume,lag,no_retirement,actual=unit[25:30]
    deltas=dict(position_minus_common=actual-common,position_minus_volume=actual-volume,
                position_minus_lag=actual-lag,position_minus_no_retirement=actual-no_retirement)
    fixed={'p406_fixed':base,**dict(zip(arms,unit[25:30]))}
    for name,delta in deltas.items():
        for amount in (.125,.25):
            fixed[f'{name}_{amount:g}']=base+amount*delta
    dates=np.asarray(months,dtype='datetime64[M]')
    names=(*fixed,'mature_ridge')
    joint=np.stack(list(deltas.values()))
    outputs=[[],[]]
    schedule={}
    for i,(g,l) in enumerate(zip(full,late)):
        mature=(dates>=dates[i]-13)&(dates<dates[i]-1)
        weights=historical_ridge(full[mature].sum(axis=0),base,joint) if mature.sum()>=6 else base
        schedule[months[i]]=dates[mature].astype(str).tolist() if mature.sum()>=6 else []
        vectors=np.vstack((*fixed.values(),weights))
        for output,part in zip(outputs,(g,l)):
            output.append(moments(part,vectors))
    full_score,late_score=map(np.asarray,outputs)
    rng=np.random.default_rng(447)
    report={}
    for year in ('2018','2019','2020','2021'):
        select=np.char.startswith(np.asarray(months),year)
        annual=full[select].sum(axis=0)
        prior=geometry(annual,25)
        added=geometry(annual,30)
        baseline_bank=float(np.linalg.norm(prior.T@annual[:,-1])/np.sqrt(annual[-1,-1]))
        updated_bank=float(np.linalg.norm(added.T@annual[:,-1])/np.sqrt(annual[-1,-1]))
        orthogonal={key:isolated(annual,np.r_[d,0.],prior) for key,d in deltas.items()}
        period=full_score[select]
        score=ic(period.sum(axis=0))
        data=dict(ic=dict(zip(names,score.tolist())),late_ic=dict(zip(names,ic(late_score[select].sum(axis=0)).tolist())),
                  p407_global_oracle=baseline_bank,ledger_global_oracle=updated_bank,independent_ic=orthogonal,
                  rows=int(counts[select].sum()),coverage_rows=int(support[select,0].sum()),
                  coverage_label_energy=float(support[select,1].sum()/annual[-1,-1]))
        if len(period)==12:
            picks=((rng.integers(0,12,(20000,6,1))+np.arange(2))%12).reshape(-1,12)
            boot=ic(period[picks].sum(axis=1))
            checks=[(name,'p406_fixed') for name in names[6:]]+[(arms[-1],x) for x in arms[:-1]]
            data['paired']={}
            for a,b in checks:
                i,j=names.index(a),names.index(b)
                data['paired'][a+'_vs_'+b]=[float(score[i]-score[j]),
                                                *np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist()]
        report[year]=data
    floor={name:min(report[y]['ic'][name] for y in ('2018','2019','2020')) for name in names}
    assert np.all(np.isfinite(full_score))
    return dict(annual=report,floor=floor,months=months,columns=names,label_count=int(counts.sum()),
                monthly_moments=dict(zip(months,full_score.tolist())),schedule=schedule)

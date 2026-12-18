"""Candidate families. All boundaries and weights are fixed before any new test score."""
from flow import *
def basis(k,p,aux,h,stat):
    scale,(broad,near,partial)=graphs(stat)
    t=k//64;s=k%64;minute=t%1440
    night=((minute>=1080)|(minute<360)).astype('f4')
    age=h[:,-1]
    phase=np.column_stack((night,age<30,(minute>=810)&(minute<840))).astype('f4')
    # All amplitudes are normalized using lagged prices, never a full-sample standard deviation.
    risk=scale[s].astype('f4')
    relative=np.log(risk/np.median(scale)).clip(-2,2)
    annual=aux[:,0];lagpeer=aux[:,1:].mean(1)
    base=np.column_stack((p,annual,lagpeer))
    amp=np.column_stack((base*relative[:,None],base*np.log1p(abs(base)/risk[:,None]),*(base*u[:,None] for u in phase.T)))
    def lag(minutes):
        ix=k.searchsorted(k-minutes*64)
        valid=(k[ix]==k-minutes*64)&((t[ix]-360)//720==(t-360)//720)
        return (base-base[ix])*valid[:,None]
    moves=np.column_stack((base,lag(1),lag(5),np.sign(p)*risk,h[:,:4]))
    local=np.column_stack((moves[:,3:9],h[:,:4]))
    def project(x,g):return peers(k,np.ascontiguousarray(x,dtype='f4'),scale,g)
    other=np.column_stack([project(moves,g) for g in (broad,near,partial)])
    cal=h[:,4:9]
    session=h[:,9:21]
    slices=h[:,21:31]
    recent=h[:,31:36]
    # Entire lag ladder rather than the old hand-selected indices, signs or contrasts.
    profile=np.column_stack((cal,session,slices,recent))
    context=project(profile,partial)
    aggregate=project(profile,broad)
    day=night[:,None]
    def paired(a,b):
        return np.column_stack((a,b,a*day,b*day))
    market=np.column_stack((other,other*day))
    clock=paired(cal,context[:,:5])
    path=paired(session,context[:,5:17])
    parts=paired(slices,context[:,17:27])
    closed=paired(recent,context[:,27:])
    same=aggregate
    values=[base,amp,local,market,clock,path,parts,closed,same]
    names=['donors','scale','price','graph','clock','sessions','segments','matured','market']
    blocks={};left=0
    for label,x in zip(names,values):
        blocks[label]=list(range(left,left+x.shape[1]));left+=x.shape[1]
    result=np.column_stack(values).astype('f4')
    assert np.isfinite(result).all()
    return result,blocks
def plans(blocks):
    labels=list(blocks)
    # Nested recovery tests plus stand-alone alternatives to the progressively larger models.
    specs=[('anchor',[0])]
    for i in range(1,len(labels)+1):
        specs.append((labels[i-1],sum([blocks[j] for j in labels[:i]],[])))
    for label in labels[2:]:
        specs.append(('only_'+label,blocks['donors']+blocks[label]))
    specs.append(('timing',blocks['donors']+blocks['clock']+blocks['sessions']+blocks['segments']+blocks['matured']))
    return [(g,h,l,cols) for g,cols in specs for h in ([0] if g=='anchor' else [6,12,0])
            for l in ([0] if g=='anchor' else [.03,.3,3.,30.])]
def fit(grams,spec,dim):
    # Ridge on residuals of the already-issued reference. The opinion weights shrink to zero.
    w=np.zeros((len(spec),dim));w[:,0]=1
    if not grams:return w
    for h in [6,12,0]:
        a=sum(grams[-h:])
        d=np.sqrt(np.maximum(a.diagonal()[:-1],1e-18))
        b=(a[:-1,-1]-a[:-1,0])/d
        mat=a[:-1,:-1]/d[:,None]/d[None,:]
        for i,(label,length,r,ix) in enumerate(spec):
            if length!=h or label=='anchor':continue
            w[i,ix]+=np.linalg.solve(mat[np.ix_(ix,ix)]+r*np.eye(len(ix)),b[ix])/d[ix]
    return w
def decide(past,m,spec,dim):
    assert all(z['month']<m and z['last']<start(m) for z in past)
    grams=[z['gram'] for z in past]
    w=fit(grams,spec,dim)
    # Validation forecasts were committed when their own issue month was reached.
    pooled=sum((z['oos'] for z in past[1:]),np.zeros((len(spec),3)))
    merit=pooled[:,0]/np.sqrt(np.maximum(pooled[:,1]*pooled[:,2],1e-25))
    family=list(dict.fromkeys(q[0] for q in spec))
    best={}
    for g in family:
        ids=[i for i,q in enumerate(spec) if q[0]==g]
        best[g]=int(ids[np.argmax(merit[ids])]) if len(past)>=3 else 0
    winner=int(merit.argmax()) if len(past)>=3 else 0
    # A second level compares the past realised record of each family selector, avoiding hindsight.
    hist=sum((z['dynamic'] for z in past[3:]),np.zeros((len(family)+1,3)))
    score=hist[:,0]/np.sqrt(np.maximum(hist[:,1]*hist[:,2],1e-25))
    shortlist=list(best.values())+[winner]
    picked=shortlist[int(score.argmax())] if len(past)>=5 else winner
    return w,shortlist,picked
def observe(m,k,c,x,w,shortlist,cut):
    assert k[-1]//64<cut
    y,e=truth(k,c)
    ok=np.isfinite(y)
    assert (e[ok]<cut).all()
    z=np.column_stack((x[ok],y[ok])).astype('f8')
    a=z.T@z
    oos=np.column_stack((w@a[:-1,-1],((w@a[:-1,:-1])*w).sum(1),np.full(len(w),a[-1,-1])))
    return dict(month=m,last=int(e.max()),n=int(ok.sum()),gram=a,oos=oos,dynamic=oos[shortlist])


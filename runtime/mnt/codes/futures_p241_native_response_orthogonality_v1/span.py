"""Compare old and extended forecast spaces with exact forward group moments."""
import json
from pathlib import Path
import sys

import numpy as np

from capacity import sha


NAMES=('equal','global_old','global_extended','state_old','state_extended',
       'product_state_old','product_state_extended')
ANCHOR=np.eye(7)[0]


def group_gram(group,x):
    cols=x.shape[1]
    out=np.empty((256,cols,cols),dtype=np.float64)
    for j in range(cols):
        for k in range(j+1):
            entries=np.bincount(group,weights=x[:,j]*x[:,k],minlength=256)
            out[:,j,k]=entries
            out[:,k,j]=entries
    return out


def train(g,parent,scale,ridge,limit):
    q,c=g[...,:-1,:-1],g[...,:-1,-1]
    diag=np.diagonal(q,axis1=-2,axis2=-1)
    scale_diag=np.maximum(diag,.003*diag[...,:1]+1e-14)
    correction=np.linalg.solve(q+(ridge*scale_diag)[...,None,:]*np.eye(len(parent[0])),
                              (c/scale-np.einsum('...ij,...j->...i',q,parent))[...,None])[...,0]
    norm=np.sqrt(np.maximum(np.einsum('...i,...ij,...j->...',correction,q,correction),0.))
    bound=limit*np.sqrt(diag[...,0])
    weight=np.divide(bound,norm,out=np.ones_like(norm),where=norm>0.).clip(0.,1.)
    return parent+weight[:,None]*correction


def coefficients(previous,months,which):
    weight=np.broadcast_to(ANCHOR,(len(NAMES),256,7)).copy()
    eligible=(months>=which-13)&(months<which-1)
    if eligible.sum()<6:
        return weight
    history=previous[eligible]
    energy=history[:,:,0,0].sum(axis=1)
    weighted=np.einsum('m,mgij->gij',np.median(energy)/energy,history)
    market=weighted.sum(axis=0,keepdims=True)
    slope=float(market[0,0,-1]/market[0,0,0])
    if slope<=.05:
        return weight
    grouped=weighted.reshape(64,4,8,8).sum(axis=0)
    for k,width in enumerate((5,7)):
        select=np.r_[np.arange(width),7]
        pooled=train(market[:,select][:,:,select],ANCHOR[None,:width],slope,4.,.25)
        state=train(grouped[:,select][:,:,select],np.broadcast_to(pooled,(4,width)),slope,10.,.125)
        inherited=state[np.arange(256)%4]
        product=train(weighted[:,select][:,:,select],inherited,slope,18.,.075)
        weight[k+1,:,:width]=pooled
        weight[k+3,:,:width]=inherited
        weight[k+5,:,:width]=product
    return weight


def score(g,coef):
    q,c=g[:,:-1,:-1],g[:,:-1,-1]
    xx=np.einsum('sgi,gij,sgj->s',coef,q,coef)
    xy=np.einsum('sgi,gi->s',coef,c)
    yy=np.full_like(xy,g[:,-1,-1].sum())
    return np.column_stack((xx,xy,yy))


def ic(g):
    xx,xy,yy=np.moveaxis(g,-1,0)
    return xy/np.sqrt(xx*yy)


def upper(g,width):
    q,c=g[:,:width,:width],g[:,:width,-1]
    eig,v=np.linalg.eigh(q)
    reference=np.maximum(eig[:,-1,None],1e-25)
    assert (eig>=-1e-10*reference).all()
    dot=np.einsum('gji,gj->gi',v,c)
    power=np.divide(dot**2,eig,out=np.zeros_like(eig),where=eig>1e-12*reference)
    return float(np.sqrt(power.sum()/g[:,-1,-1].sum()))


def main():
    base,response,verified,target=map(Path,sys.argv[1:])
    proof=json.loads(verified.read_text())
    a,b=sha(base),sha(response)
    assert (a,b)==(proof['source_archive_sha256'],proof['archive_sha256'])
    with np.load(base,allow_pickle=False) as old,np.load(response,allow_pickle=False) as new:
        keys,y,p,state=old['keys'],old['y'],old['forecasts'],old['state']
        np.testing.assert_array_equal(keys,new['keys'])
        np.testing.assert_array_equal(y,new['labels'])
        s=new['predictions']
    t=(keys//64).astype('datetime64[m]').astype('datetime64[M]')
    usable=np.isfinite(y)
    months=np.unique(t)
    values=[]
    for month in months:
        idx=(t==month)&usable
        old,new=p[idx],s[idx]
        equal=.5*(old[:,1]+old[:,2])
        np.testing.assert_array_equal(equal,new[:,3])
        x=np.column_stack((equal,old[:,2]-old[:,1],old[:,0]-equal,
                           old[:,4]-old[:,1],old[:,5]-old[:,2],
                           new[:,4]-equal,new[:,5]-new[:,4],y[idx]))
        values.append(group_gram(state[idx],x))
    monthly=np.asarray(values)
    tests=np.stack([score(g,coefficients(monthly,months,m)) for m,g in zip(months,monthly)])
    annual={}
    rng=np.random.default_rng(241)
    for year in np.unique(t.astype('datetime64[Y]')).astype(str):
        idx=months.astype('datetime64[Y]')==np.datetime64(year,'Y')
        pooled=monthly[idx].sum(axis=0)
        group=pooled.reshape(64,4,8,8).sum(axis=0)
        minimum=tests[idx]
        observed=ic(minimum.sum(axis=0))
        np.testing.assert_allclose(observed[0],proof['annual'][year]['ic'][0],atol=2e-12)
        item=dict(ic=dict(zip(NAMES,observed.tolist())),
                  capacity={key:[upper(g,5),upper(g,7)] for key,g in
                    (('global',pooled.sum(axis=0,keepdims=True)),('state',group),('product_state',pooled))})
        if len(minimum)==12:
            boot=((rng.integers(0,12,(20000,6,1))+np.arange(2))%12).reshape(-1,12)
            scores=ic(minimum[boot].sum(axis=1))
            item['paired_extended_vs_old']={NAMES[k]:dict(delta=float(observed[k]-observed[k-1]),
                  interval=np.quantile(scores[:,k]-scores[:,k-1],[.025,.975]).tolist()) for k in (2,4,6)}
        annual[year]=item
        print('SPAN',year,{n:round(v,8) for n,v in item['ic'].items()},item['capacity']['global'],flush=True)
    record=dict(annual=annual,labels=int(usable.sum()),rows=len(keys),base_sha256=a,response_sha256=b,
                witness_sha256=sha(verified),source_sha256=sha(Path(__file__)))
    assert record['labels']==9803226 and record['rows']==11571174
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    tmp.replace(target)


if __name__=='__main__':
    main()

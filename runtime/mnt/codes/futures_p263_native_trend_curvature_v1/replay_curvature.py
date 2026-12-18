"""Match linear and nonlinear multi-scale trend features on original 30-step labels."""
import json
from pathlib import Path
import sys

from numba import njit
import numpy as np
import pandas as pd

from replay_latent_price import sha
from replay_covariance import recent_weights


SCALES = (4., 12., 36., 108.)
NAMES = ('p261','linear','cubic','cubic_step','cubic_difference')
BOUNDARY = int(np.datetime64('2020-01-01','m').astype(np.int64))


@njit
def trend_path(log, reset, scales):
    grade=np.zeros((len(log),len(scales)))
    kernel=np.exp(-2./scales)
    recent=np.zeros(len(scales))
    trend=np.zeros(len(scales))
    square=np.zeros((3,len(scales)))
    variance=1e-8
    last_move=0.
    age=0
    for i in range(len(log)):
        if reset[i]:
            recent[:]=0.
            trend[:]=0.
            square[:]=0.
            last_move=0.
            age=0
            continue
        variance=.982*variance+.018*min(last_move**2,25.*variance+1e-10)
        move=log[i]-log[i-1]
        norm=np.sqrt(max(variance,1e-11))
        standardized=max(-10.,min(10.,move/norm))
        for j in range(len(scales)):
            a=kernel[j]
            a2=a*a
            trend[j]=a*(trend[j]+recent[j])
            recent[j]=a*recent[j]+standardized
            square[2,j]=a2*(square[2,j]+2.*square[1,j]+square[0,j])
            square[1,j]=a2*(square[1,j]+square[0,j])
            square[0,j]=a2*square[0,j]+1.
            if age>=max(3.,scales[j]/3.):
                grade[i,j]=max(-2.5,min(2.5,trend[j]/np.sqrt(square[2,j])))
        last_move=move
        age+=1
    return grade


def signal(time,close):
    clock=time%1440
    block=np.where((clock>=1080)|(clock<480),((time-720)//1440)*2+1,(time//1440)*2)
    valid=np.isfinite(close)&(close>0.)
    reset=np.r_[True,(np.diff(time)!=1)|(np.diff(block)!=0)|~valid[:-1]|~valid[1:]
               |((time[1:]>=BOUNDARY)!=(time[:-1]>=BOUNDARY))]
    x=trend_path(np.log(np.where(valid,close,1.)),reset,np.asarray(SCALES))
    return np.column_stack((x,x**3,np.sign(x)))


def read_panel(root, keys, symbols):
    x=np.empty((len(keys),12),dtype=np.float64)
    inputs=[]
    for i,s in enumerate(symbols):
        path=root/(s+'.csv')
        inputs.append(str(path))
        bars=pd.read_csv(path,usecols=['Time','Close'])
        parse={'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        time=pd.to_datetime(bars.Time,**parse).to_numpy(dtype='datetime64[m]').view(np.int64)
        close=bars.Close.to_numpy(np.float64)
        use=np.flatnonzero(keys%64==i)
        at=time.searchsorted(keys[use]//64)
        np.testing.assert_array_equal(time[at],keys[use]//64)
        fields=signal(time,close)
        if i<2:
            cut=time.searchsorted(int(np.datetime64('2019-01-01','m').astype(np.int64)))
            np.testing.assert_array_equal(fields[:cut],signal(time[:cut],close[:cut]))
        x[use]=fields[at]
        print('CURVATURE RAW',s,len(use),flush=True)
    return x,inputs


def weight_direction(g, width, anchor_slope):
    q=g[:,1:width+1,1:width+1]
    c=g[:,1:width+1,-1]/anchor_slope-g[:,1:width+1,0]
    energy=g[:,0,0]
    diagonal=np.maximum(np.diagonal(q,axis1=1,axis2=2),1e-14)
    ridge=5.*np.eye(width)*diagonal[:,None,:]
    weight=np.linalg.solve(q+ridge,c[:,:,None])[:,:,0]
    move=np.sqrt(np.maximum(np.einsum('gi,gij,gj->g',weight,q,weight),0.))
    cap=.12*np.sqrt(energy)
    weight*=np.divide(cap,move,out=np.ones_like(move),where=move>0.).clip(0.,1.)[:,None]
    return weight


def monthly_scores(sample, state, base, y, features):
    months,starts,counts=np.unique(sample,return_index=True,return_counts=True)
    supports=[]
    monthly={}
    grams=[]
    take=np.isfinite(y)
    for m,start,n in zip(months,starts,counts):
        q=slice(start,start+n)
        local=take[q]
        group=state[q][local]%4
        x=np.column_stack((base[q][local],features[q][local],y[q][local]))
        local_rows = [x[group==i] for i in range(4)]
        grams.append([a.T @ a for a in local_rows])
        supports.append((group,x,n,int(np.sum((features[q][local,:4]!=0).any(axis=1)))))
    grams=np.asarray(grams)
    for m,(g,x,n,is_active) in zip(months,supports):
        anchor=x[:,0]
        correction=np.zeros((len(x),3))
        idx=np.flatnonzero((months>=m-13)&(months<m-1))
        if len(idx)>=6:
            hist=grams[idx]
            energy=hist[:,:,0,0].sum(axis=1)
            h=np.einsum('m,mgij->gij',np.median(energy)*recent_weights(idx)/energy,hist)
            total=h.sum(axis=0)
            slope=total[0,-1]/total[0,0]
            family_q=h+.25*(h[:,0,0]/total[0,0])[:,None,None]*total
            if slope>.05:
                for j,w in enumerate((4,8,12)):
                    local=weight_direction(family_q,w,slope)[g]
                    correction[:,j]=np.einsum('ij,ij->i',x[:,1:w+1],local)
        lin,cub,step=correction.T
        z=np.column_stack((anchor,anchor+lin,anchor+cub,anchor+step,anchor+.5*(cub-lin),x[:,-1]))
        monthly[str(m)]=dict(rows=int(n),labels=len(z),active=is_active,gram=(z.T@z).tolist())
    return monthly


def main():
    raw,logs,out=map(Path,sys.argv[1:])
    src=logs/'futures_p231_native_extrema_fusion_v1'
    cur=logs/'futures_p261_native_recency_filter_v1'
    original=src/'row_forecasts.npz'
    final=cur/'row_forecasts.npz'
    proof=json.loads((src/'archive_verification.json').read_text())
    export=json.loads(final.with_suffix('.json').read_text())
    hashes=[sha(original),sha(final)]
    assert hashes==[proof['archive_sha256'],export['output_sha256']]
    with np.load(original,allow_pickle=False) as a,np.load(final,allow_pickle=False) as b:
        keys,y,state,symbols=(a[k] for k in ('keys','y','state','symbols'))
        np.testing.assert_array_equal(keys,b['keys'])
        base=b['prediction']
    native,inputs=read_panel(raw,keys,symbols)
    time=(keys//64).astype('datetime64[m]').astype('datetime64[M]')
    result=monthly_scores(time,state,base,y,native)
    report=dict(names=NAMES,monthly=result,inputs=sorted(inputs),archive_sha256=hashes,
                source_sha256=sha(Path(__file__)),p261_sha256=sha(cur/'results.json'))
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)
    print('COMPLETE',len(result),int(np.isfinite(y).sum()),flush=True)


if __name__=='__main__':
    main()

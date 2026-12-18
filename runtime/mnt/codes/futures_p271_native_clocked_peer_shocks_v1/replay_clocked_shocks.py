"""Compare lagged and timestamp-available cross-product price shocks."""
import json
from pathlib import Path
import sys

from numba import njit
import numpy as np
import pandas as pd

from replay_attribution import grouped_gram
from replay_covariance import recent_weights
from replay_curvature import BOUNDARY, weight_direction
from replay_latent_price import sha
from replay_peers import sector_ids


NAMES=('p266','lagged','strict_timestamp','equal_timestamp','lagged_half','strict_increment','equal_increment')


@njit
def peer_snapshot(clock, stamp, product, region, own):
    """For each peer use at most one observation, with a three-way clock policy."""
    n=len(clock)
    output=np.zeros((n,3,8),np.float32)
    fresh=np.zeros((n,2),np.bool_)
    prior=np.full(64,-1,np.int64)
    current=np.full(64,-1,np.int64)
    begin=0
    while begin<n:
        end=begin+1
        while end<n and clock[end]==clock[begin]:
            end+=1
        current[:]=-1
        for i in range(begin,end):
            current[product[i]]=i
        for i in range(begin,end):
            sid=product[i]
            for mode in range(3):
                for h in range(2):
                    all_sum=0.
                    sector_sum=0.
                    all_sign=0.
                    sector_sign=0.
                    all_count=0
                    sector_count=0
                    new_count=0
                    for j in range(len(region)):
                        if j==sid:
                            continue
                        row=current[j]
                        new=row>=0 and (mode>0 and (stamp[row]<stamp[i] or (mode==2 and stamp[row]==stamp[i])))
                        if not new or not np.isfinite(own[row,h]):
                            row=prior[j]
                            if row<0 or clock[row]!=clock[i]-1 or not np.isfinite(own[row,h]):
                                continue
                            new=False
                        val=own[row,h]
                        sign=np.sign(val)
                        all_sum+=val
                        all_sign+=sign
                        all_count+=1
                        if region[j]==region[sid]:
                            sector_sum+=val
                            sector_sign+=sign
                            sector_count+=1
                        if new:
                            new_count+=1
                    if all_count>=5:
                        output[i,mode,h]=all_sum/all_count
                        output[i,mode,h+2]=all_sign/all_count
                        if mode>0 and new_count:
                            fresh[i,mode-1]=True
                    if sector_count>=2:
                        output[i,mode,h+4]=sector_sum/sector_count
                        output[i,mode,h+6]=sector_sign/sector_count
        prior,current=current,prior
        begin=end
    return output,fresh


def own_shocks(time,close):
    now=time.astype('datetime64[m]').astype(np.int64)
    minute=now%1440
    block=np.where((minute>=1080)|(minute<480),((now-720)//1440)*2+1,(now//1440)*2)
    positive=np.isfinite(close)&(close>0.)
    usable=np.r_[False,(np.diff(now)==1)&(np.diff(block)==0)&positive[1:]&positive[:-1]
                 &((now[1:]>=BOUNDARY)==(now[:-1]>=BOUNDARY))]
    safe=np.log(np.where(positive,close,1.))
    change=np.r_[0.,np.diff(safe)]
    past=pd.Series(np.where(usable,change**2,0.)).shift().rolling(60,min_periods=15).mean().to_numpy()
    sigma=np.sqrt(np.where(np.isfinite(past),past,1e-7)).clip(1e-5,.015)
    valid=np.cumsum(~usable)
    q=np.arange(len(time))
    fields=[]
    for h in (1,5):
        origin=(q-h).clip(min=0)
        keep=(q>=h)&(valid==valid[origin])
        fields.append(np.where(keep,((safe-safe[origin])/sigma/np.sqrt(h)).clip(-6.,6.),np.nan))
    return np.column_stack(fields).astype(np.float32)


def collect(raw,keys,symbols):
    signal=np.empty((len(keys),2),np.float32)
    exact=np.empty(len(keys),np.int64)
    inputs=[]
    for i,s in enumerate(symbols):
        p=raw/(s+'.csv')
        inputs.append(str(p))
        subset=np.flatnonzero(keys%64==i)
        bars=pd.read_csv(p,usecols=['Time','Close'])
        parse={'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        t=pd.to_datetime(bars.Time,**parse).to_numpy(dtype='datetime64[ns]')
        minute=t.astype('datetime64[m]').astype(np.int64)
        loc=minute.searchsorted(keys[subset]//64)
        np.testing.assert_array_equal(minute[loc],keys[subset]//64)
        prices=bars.Close.to_numpy(np.float64)
        x=own_shocks(t,prices)
        if i<2:
            k=minute.searchsorted(int(np.datetime64('2019-01-01','m').astype(np.int64)))
            np.testing.assert_array_equal(own_shocks(t[:k],prices[:k]),x[:k])
        signal[subset]=x[loc]
        exact[subset]=t[loc].astype(np.int64)
        print('PEER CLOCK RAW',s,len(subset),flush=True)
    return signal,exact,inputs


def score(keys,y,base,state,own,peers,new):
    month=(keys//64).astype('datetime64[m]').astype('datetime64[M]')
    dates,starts,counts=np.unique(month,return_index=True,return_counts=True)
    store=[]
    training=[]
    for lo,n in zip(starts,counts):
        s=slice(lo,lo+n)
        good=np.isfinite(y[s])
        active=state[s][good]%4
        o=np.nan_to_num(own[s][good])
        con=np.column_stack((o,o*abs(o)))
        peer=peers[s][good]
        base_m=base[s][good]
        target=y[s][good]
        blocks=[]
        for j in range(3):
            f=peer[:,j]
            relative=o-f[:,:2]
            block=np.column_stack((base_m,con,f,relative*abs(relative),target))
            blocks.append(block)
        training.append([grouped_gram(x,active,4) for x in blocks])
        store.append((blocks,active,n,new[s][good]))
    training=np.array(training)
    monthly={}
    for m,(design,g,n,fresh) in zip(dates,store):
        p,y=design[0][:,0],design[0][:,-1]
        active=np.flatnonzero((dates>=m-13)&(dates<m-1))
        forecast=np.zeros((len(p),3))
        if len(active)>=6:
            for i,(x,stock) in enumerate(zip(design,np.moveaxis(training,1,0))):
                h=stock[active]
                energy=h[:,:,0,0].sum(axis=1)
                matrix=np.einsum('m,mgij->gij',np.median(energy)*recent_weights(active)/energy,h)
                total=matrix.sum(axis=0)
                slope=total[0,-1]/total[0,0]
                recent=matrix+.25*(matrix[:,0,0]/total[0,0])[:,None,None]*total
                if slope>.05:
                    w=weight_direction(recent,14,slope)
                    forecast[:,i]=np.einsum('ij,ij->i',w[g],x[:,1:15])
        old,strict,equal=forecast.T
        z=np.column_stack((p,p+old,p+strict,p+equal,p+.5*old,p+.5*(strict-old),p+.5*(equal-old),y))
        eg=np.square(y)@fresh
        monthly[str(m)]=dict(rows=int(n),labels=len(y),gram=(z.T@z).tolist(),fresh_energy=eg.tolist())
    return monthly


def main():
    raw,logs,out=map(Path,sys.argv[1:])
    src=logs/'futures_p231_native_extrema_fusion_v1'/'row_forecasts.npz'
    latest=logs/'futures_p266_native_trend_horizon_v1'/'row_forecasts.npz'
    proof=json.loads(src.with_name('archive_verification.json').read_text())
    export=json.loads(latest.with_suffix('.json').read_text())
    hashes=[sha(src),sha(latest)]
    assert hashes==[proof['archive_sha256'],export['output_sha256']]
    with np.load(src,allow_pickle=False) as a,np.load(latest,allow_pickle=False) as b:
        keys,y,state,symbols=(a[k] for k in ('keys','y','state','symbols'))
        np.testing.assert_array_equal(keys,b['keys'])
        p=b['prediction']
    own,event,paths=collect(raw,keys,symbols)
    consensus,new=peer_snapshot(keys//64,event,keys%64,sector_ids(symbols),own)
    month=score(keys,y,p,state,own,consensus,new)
    record=dict(monthly=month,names=NAMES,inputs=sorted(paths),archive_sha256=hashes,
                source_sha256=sha(Path(__file__)))
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)
    print('COMPLETE',len(month),int(np.isfinite(y).sum()),flush=True)


if __name__=='__main__':
    main()

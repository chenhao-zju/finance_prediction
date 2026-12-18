"""Test distant multiscale sequence shape with real pre-2018 native supervision."""
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np

import export_library_union as bank
import replay_robust_history as historical
from replay_daily_peers import incumbent
from replay_eras import hash_keys
from replay_joint import module_at
from replay_joint_position import P304
from replay_latent_price import sha
from replay_projection_loss import anchor_data
from replay_sequence_clocks import tokens
from score_long_history import audit

WINDOWS=((32,64),(64,128),(128,256),(256,512),(512,1024))
NAMES=('recent_common','long_common','long_rotated','long_ordered')
WIDTH=13


def pack(clock,bars,at,boundary):
    sequence,_=tokens(clock,bars)
    channels=sequence[:,[0,1,4,5]].astype(np.float64)
    sums=np.vstack((np.zeros((1,4)),np.cumsum(channels,axis=0)))
    energy=np.vstack((np.zeros((1,4)),np.cumsum(channels**2,axis=0)))
    output=np.full((len(at),len(WINDOWS),WIDTH),np.nan,np.float16)
    phase=clock>=boundary
    past=np.maximum(at-1,0)
    for i,(lo,hi) in enumerate(WINDOWS):
        ready=at>=hi
        begin=(at-hi).clip(min=0)
        half=(at-(lo+hi)//2).clip(min=0)
        end=(at-lo).clip(min=0)
        age=clock[past]-clock[begin]
        ready &= (age<=7*1440)&(phase[begin]==phase[past])
        l,m,r=begin[ready],half[ready],end[ready]
        total=(sums[r]-sums[l])/(hi-lo)
        rms=np.sqrt(np.maximum(0.,energy[r]-energy[l])/(hi-lo))
        order=(sums[r]-2.*sums[m]+sums[l])/(.5*(hi-lo))
        values=np.column_stack((total,rms,np.log1p(age[ready])/9.,order))
        output[ready,i]=values.astype(np.float16)
    return output


def turn(table,keys):
    # Keep the complete patch statistics and the magnitude of every half-window contrast.
    result=table.copy()
    for i in range(len(WINDOWS)):
        reverse=(hash_keys(keys ^ np.int64(45901+727*i))>>np.uint64(63)).astype(bool)
        result[reverse,i,9:]*=-1.
    return result


def verify():
    rng=np.random.default_rng(459)
    t=np.arange(1700,dtype=np.int64)+25246080
    close=100.*np.exp(np.cumsum(rng.normal(0.,.0002,len(t))))
    quantity=np.full(len(t),10.)
    interest=1000.+np.cumsum(np.where(t%3==0,4.,-1.))
    values=(close,close,close,close,quantity,interest)
    at=np.array([80,129,822,1300,1551],np.int64)
    boundary=t[-1]+1
    result=pack(t,values,at,boundary)
    assert np.isnan(result[0,1:]).all() and np.isfinite(result[-1]).all()
    rotated=turn(result,t[at]*64+3)
    np.testing.assert_array_equal(result[:,:,:9],rotated[:,:,:9])
    np.testing.assert_array_equal(np.abs(result[:,:,9:]),np.abs(rotated[:,:,9:]))
    cutoff=1400
    prefix=pack(t[:cutoff],tuple(a[:cutoff] for a in values),at[at<cutoff],boundary)
    np.testing.assert_array_equal(result[at<cutoff],prefix)
    assert np.isnan(pack(t,values,at,t[1250])[3]).all()


def collect(raw,keys,y,end,symbols,recipe):
    output=np.empty((len(keys),len(WINDOWS),WIDTH),np.float16)
    history=[]
    first=recipe.features
    product=keys%64
    date=int(np.datetime64('2021-02-01','m').astype(np.int64))
    reference=None

    def measure(clock,bars,at):
        nonlocal reference
        board=pack(clock,bars,at,recipe.BOUNDARY)
        if clock[-1]>=date:
            sid=len(history)
            here=np.flatnonzero(product==sid)
            loc=np.searchsorted(clock[at],keys[here]//64)
            np.testing.assert_array_equal(clock[at[loc]],keys[here]//64)
            output[here]=board[loc]
            full_keys=clock[at]*64+sid
            sampled=(hash_keys(full_keys)>>np.uint64(32))%historical.SAMPLE==0
            history.append((full_keys[sampled],board[sampled]))
            if sid<2:
                reference=board,at
        else:
            previous,indices=reference
            np.testing.assert_array_equal(board,previous[np.searchsorted(indices,at)])
            reference=None
        return first(clock,bars,at)

    recipe.features=measure
    try:
        past,score,scale,files=historical.history(raw,keys,y,end,symbols,recipe)
    finally:
        recipe.features=first
    assert len(history)==len(symbols)
    candidate,panels=(np.concatenate(x) for x in zip(*history))
    order=np.argsort(candidate,kind='stable')
    keep=order[np.searchsorted(candidate[order],past[0])]
    np.testing.assert_array_equal(candidate[keep],past[0])
    return past,score,scale,panels[keep],output,files


def extended(common,patch,keys,arm):
    x=patch if arm==3 else turn(patch,keys)
    return np.column_stack((common,x.reshape(len(x),-1)))


def fit(past,score,scale,old_patch,score_patch,keys):
    hkeys,target,end,risk,raw=past
    history=(hkeys//64).astype('datetime64[m]').astype('datetime64[M]')
    dates=(keys//64).astype('datetime64[m]').astype('datetime64[M]')
    settings=dict(objective='none',learning_rate=.045,num_leaves=27,min_data_in_leaf=380,
                  lambda_l2=25.,verbosity=-1,num_threads=4,force_col_wise=True,
                  deterministic=True,seed=404,boost_from_average=False)
    predictions=np.empty((len(keys),len(NAMES)),np.float64)
    folds={}
    for month in np.unique(dates)[::3]:
        cutoff=int((month-1).astype('datetime64[m]').astype(np.int64))
        mature=end<cutoff
        recent,long=(np.flatnonzero(mature&(history>=month-window-1)) for window in historical.WINDOWS)
        assert len(long)>=len(recent)>20000
        test=np.flatnonzero((dates>=month)&(dates<month+3))
        reference=np.median(risk[recent])
        for arm,rows in enumerate((recent,long,long,long)):
            target_scaled=(target[rows].astype(np.float64)/risk[rows]).clip(-3.,3.)
            weight=(risk[rows].astype(np.float64)/reference).clip(.5,3.)
            f=historical.loss_parts(target_scaled,weight,np.zeros(len(rows),int),0.)
            common=raw[rows]
            x=common if arm<2 else extended(common,old_patch[rows],hkeys[rows],arm)

            def objective(prediction, _):
                stats=f(prediction)
                return stats[1],stats[2]

            subset=lgb.Dataset(x,label=target_scaled,categorical_feature=[0,1])
            model=lgb.train(settings,subset,fobj=objective,num_boost_round=historical.ROUNDS)
            for start in range(0,len(test),65000):
                part=test[start:start+65000]
                common=score[part]
                x=common if arm<2 else extended(common,score_patch[part],keys[part],arm)
                predictions[part,arm]=scale[part]*model.predict(x,raw_score=True,num_threads=4)
        folds[str(month)]=dict(cutoff=cutoff,recent_rows=len(recent),long_rows=len(long),
            long_before_2018=int((history[long]<np.datetime64('2018-01','M')).sum()),
            long_latest=int(end[long].max()),scored=len(test),
            patch_rows=int(np.count_nonzero(np.isfinite(score_patch[test,0,0]))),
            oldest_patch_rows=int(np.count_nonzero(np.isfinite(score_patch[test,-1,0]))))
        print('LONG MULTISCALE FIT',month,len(recent),len(long),folds[str(month)]['oldest_patch_rows'],flush=True)
    assert np.isfinite(predictions).all()
    return dates,predictions,folds


def join(raw,logs,out,dates,forecast):
    previous=logs/'futures_p404_native_long_history_robust_v1'/'results.json'
    proof=json.loads(previous.read_text())
    baseline=logs/'futures_p407_native_library_transfer_v1'/'results.json'
    index=json.loads(baseline.read_text())
    archive=baseline.with_name('library.npz')
    assert sha(archive)==index['library_sha256']
    with np.load(archive,allow_pickle=False) as z:
        original,counts=z['grams'],z['counts']
    months=iter(enumerate(index['months']))
    old=bank.summarize
    keep=np.r_[np.arange(25),29]
    bridge=np.array((17,25,26,29))
    remote=np.array((0,1,2,5))
    matrices=[]

    def summarize(rows,groups,size):
        i,m=next(months)
        valid=dates==np.datetime64(m,'M')
        archive_rows=np.column_stack((rows[:,:-1],forecast[valid],rows[:,-1]))
        g,n=old(archive_rows,groups,size)
        previous_g=np.asarray(proof['monthly'][m]['gram'])
        np.testing.assert_allclose(g.sum(axis=0)[np.ix_(bridge,bridge)],previous_g[np.ix_(remote,remote)],
                                   atol=3.e-12,rtol=4.e-11)
        common=g[:,keep[:,None],keep]
        np.testing.assert_allclose(common,original[i],atol=3.e-12,rtol=4.e-11)
        np.testing.assert_array_equal(n,counts[i])
        matrices.append(g)
        return common,n

    run=out/'union_replay'
    run.mkdir(exist_ok=True)
    bank.summarize=summarize
    try:
        bank.main(raw,logs,run)
    finally:
        bank.summarize=old
    assert next(months,None) is None and proof['key_sha256']==index['key_sha256']
    return np.asarray(matrices),counts,index,sha(previous),sha(baseline)


def main(raw,logs,out):
    verify()
    keys,y,end,_,symbols,_=anchor_data(logs)
    _,identity,_,manifest=incumbent(logs,keys,y)
    recipe=module_at('p304_long_multiscale',P304)
    old,score,scale,old_patch,score_patch,files=collect(raw,keys,y,end,symbols,recipe)
    dates,forecast,folds=fit(old,score,scale,old_patch,score_patch,keys)
    del old,score,scale,old_patch,score_patch
    assert manifest['inputs']==files
    frames,count,index,p404,p407=join(raw,logs,out,dates,forecast)
    assert index['inputs']==files and index['key_sha256']==identity
    result=audit(frames,count,index['months'],NAMES)
    archive=out/'long_multiscale_moments.npz'
    np.savez_compressed(archive,grams=frames,counts=count)
    result.update(folds=folds,p404_sha256=p404,p407_sha256=p407,key_sha256=identity,inputs=files,
                  source_sha256=sha(Path(__file__)),audit_sha256=sha(Path(__file__).with_name('score_long_history.py')),
                  archive_sha256=sha(archive))
    target=out/'results.json'
    staged=target.with_suffix('.tmp')
    staged.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    staged.replace(target)
    print('COMPLETE NATIVE LONG MULTISCALE',result['floor'],flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

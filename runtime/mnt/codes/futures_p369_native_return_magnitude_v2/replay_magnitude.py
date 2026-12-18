"""Measure whether endogenous magnitude forecasts improve the frozen P360 direction."""
from pathlib import Path
import sys

import numpy as np

from replay_joint import module_at, paths, read
from replay_joint_position import P304
from replay_joint_recent import key_digest, save
from replay_latent_price import sha
from replay_overlap_projection import COLUMNS, overlap_weights
from replay_projection_loss import anchor_data


POWERS = (-1.,-.5,-.25,.25,.5,1.)
MODELS = ('permuted','observed')
NAMES = ('p360',)+tuple(f'{arm}_{p:+g}' for arm in MODELS for p in POWERS)


def permute_by_month_group(target, months, group, seed):
    rng = np.random.default_rng(seed)
    identifier = (months.astype(np.int64)-months.min().astype(np.int64))*256+group
    order = np.argsort(identifier,kind='stable')
    edges = np.r_[0,np.flatnonzero(np.diff(identifier[order]))+1,len(target)]
    result = target.copy()
    changed = 0
    for a,b in zip(edges[:-1],edges[1:]):
        take = order[a:b]
        shuffled = rng.permutation(take)
        result[take] = target[shuffled]
        changed += int(np.sum(take!=shuffled))
    return result,changed


def amplitude(base, score, reference):
    adjustment = (score-reference[:,None]).clip(-1.,1.)
    scale = np.exp(adjustment[:,:,None]*np.asarray(POWERS)).clip(.75,1.25)
    forecasts = np.column_stack((base,(base[:,None,None]*scale).reshape(len(base),-1)))
    np.testing.assert_array_equal(np.sign(forecasts),np.broadcast_to(np.sign(base[:,None]),forecasts.shape))
    return forecasts


def verify():
    x = np.arange(120,dtype=np.float64)
    m = np.repeat(np.arange(4),30).astype('datetime64[M]')
    g = np.tile(np.repeat(np.arange(3),10),4)
    y,n = permute_by_month_group(x,m,g,369)
    assert n>90 and not np.array_equal(x,y)
    for month in np.unique(m):
        for group in np.unique(g):
            where = (m==month)&(g==group)
            np.testing.assert_array_equal(np.sort(x[where]),np.sort(y[where]))
    p = np.array([-2.,0.,.5])
    r = amplitude(p,np.full((3,2),2.),np.ones(3))
    assert r.shape==(len(p),len(NAMES))
    np.testing.assert_array_equal(r[:,0],p)
    np.testing.assert_allclose(r[[0,2],1]/p[[0,2]],.75,atol=0.,rtol=0.)
    np.testing.assert_allclose(r[[0,2],6]/p[[0,2]],1.25,atol=0.,rtol=0.)


def load_p360(logs, keys, target):
    parent = paths(logs,'p357_native_joint_recent')
    area = paths(logs,'p360_native_price_flow_loops')
    prior = read(parent/'results.json')
    area_proof = read(area/'p360_manifest.json')
    overlay = read(area/'overlay.json')
    incumbent_sha = sha(area/'overlay.json')
    assert area_proof['source_sha256']==sha(area/'results.json')==overlay['study_sha256']
    assert sha(parent/'results.json')==overlay['archive_sha256']
    identity = key_digest(keys)
    assert overlay['key_sha256']==identity
    archives = {arm:(parent,prior['provenance'][arm]) for arm in ('p345','p352','p353')}
    archives['p360'] = (area,area_proof)
    forecasts = {}
    for model,(folder,proof) in archives.items():
        path = folder/(model+'_predictions.npy')
        assert proof['key_sha256']==identity and sha(path)==proof['predictions_sha256']
        forecasts[model] = np.load(path,mmap_mode='r',allow_pickle=False)
        assert len(forecasts[model])==len(keys)
    dates = (keys//64).astype('datetime64[m]').astype('datetime64[M]')
    result = np.empty(len(keys))
    q = np.eye(4)[0]+.125*np.eye(4)[2]
    for date in np.unique(dates):
        use = dates==date
        p = forecasts['p345'][use]
        a = forecasts['p352'][use]
        b = forecasts['p353'][use]
        c = forecasts['p360'][use]
        incumbent = p+.25*(a[:,2]-a[:,1])+.125*(b[:,2]-b[:,0])+.125*(c[:,2]-c[:,1])
        result[use] = incumbent
        y = target[use].astype(np.float64)
        archive = overlay['monthly'][str(date)]
        g = np.asarray(archive['gram'])
        assert len(y)==archive['labels']
        np.testing.assert_allclose([incumbent@incumbent,incumbent@y,y@y],
                                   [q@g@q,q@g[:,-1],g[-1,-1]],atol=3.e-12,rtol=4.e-11)
    return dates,result,identity,incumbent_sha


def fit(keys, target, end, dates, baseline, state, own, risk, index, uniqueness):
    import lightgbm as lgb

    symbol = keys%64
    state = state%4
    group = symbol*4+state
    clock = keys//64
    angle = (2.*np.pi/1440.)*(clock%1440)
    context = np.column_stack((symbol,state,np.sin(angle),np.cos(angle),np.log(risk),
                               np.log1p(abs(baseline/risk)))).astype(np.float32)
    hashed = (keys.astype(np.uint64)*np.uint64(0xd6e8feb86659fd93))>>32
    sampled = hashed%32==0
    truth = np.log1p(np.abs(target).astype(np.float64)/risk)
    risk_forecasts = np.zeros((len(truth),3),np.float32)
    params = dict(objective='regression',learning_rate=.05,num_leaves=20,min_data_in_leaf=400,
                  lambda_l2=24.,deterministic=True,force_col_wise=True,num_threads=4,seed=369,verbosity=-1)
    columns = np.asarray(COLUMNS)

    def data(rows):
        return np.column_stack((context[rows],own[np.ix_(rows,columns)]))

    folds = {}
    for date in np.unique(dates)[6::3]:
        cutoff = int((date-1).astype('datetime64[m]').astype(np.int64))
        mature = (dates>=date-16)&(dates<date-1)&(end<cutoff)
        full = np.flatnonzero(mature)
        rows = np.flatnonzero(mature&sampled)
        scoring = np.flatnonzero((dates>=date)&(dates<date+3))
        assert len(rows)>20000 and end[full].max()<cutoff
        weights, _ = overlap_weights(index,symbol,full,rows,np.ones(len(rows)),uniqueness)
        ground_truth = truth[rows]
        control,changed = permute_by_month_group(ground_truth,dates[rows],group[rows],int(date.astype(np.int64))+369)
        denom = np.bincount(group[rows],weights=weights,minlength=256)
        nom = np.bincount(group[rows],weights=weights*ground_truth,minlength=256)
        prior_weight = 40.
        center = (nom+prior_weight*np.average(ground_truth,weights=weights))/(denom+prior_weight)
        x = data(rows)
        models = [lgb.train(params,lgb.Dataset(x,label=label,weight=weights,categorical_feature=[0,1]),
                            num_boost_round=64) for label in (control,ground_truth)]
        risks = center[group[scoring]]
        risk_forecasts[scoring,0] = risks
        for j in range(0,len(scoring),64000):
            chosen = scoring[j:j+64000]
            x = data(chosen)
            for arm,model in enumerate(models,1):
                risk_forecasts[chosen,arm] = model.predict(x,num_threads=4)
        folds[str(date)] = dict(rows=len(rows),full_rows=len(full),cutoff=cutoff,last=int(end[rows].max()),
                                latest_full=int(end[full].max()),scored=len(scoring),trees=[m.num_trees() for m in models],
                                permuted_examples=changed)
        print('REALIZED MAGNITUDE FIT',date,len(rows),len(scoring),flush=True)
    return truth,risk_forecasts,folds


def main(raw, logs, directory):
    verify()
    keys,y,end,state,symbols,_ = anchor_data(logs)
    dates,baseline,identity,incumbent_sha = load_p360(logs,keys,y)
    recipe = module_at('p304_magnitude_features',P304)
    own,risk,index,inputs = recipe.collect(raw,keys,y,end,symbols)
    p324 = paths(logs,'p324_native_overlap_projection')/'results.json'
    assert inputs==read(p324)['inputs']
    truth,scores,folds = fit(keys,y,end,dates,baseline,state,own,risk,index,recipe.uniqueness)
    monthly = {}
    for i,date in enumerate(np.unique(dates)):
        use = dates==date
        m,s = truth[use],scores[use].astype(np.float64)
        values = np.column_stack((amplitude(baseline[use],s[:,1:],s[:,0]),y[use]))
        g = values.T@values
        residuals = (s-m[:,None]).T if i>=6 else np.empty((3,0))
        monthly[str(date)] = dict(labels=len(m),gram=g.tolist(),diagnostic_labels=residuals.shape[1],
                                  magnitude_loss=np.square(residuals).sum(axis=1).tolist())
    save(directory/'results.json',dict(names=list(NAMES),monthly=monthly,folds=folds,inputs=inputs,
              key_sha256=identity,incumbent_overlay_sha256=incumbent_sha,p324_sha256=sha(p324),
              source_sha256=sha(Path(__file__))))
    print('COMPLETE REALIZED MAGNITUDE',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

"""Reduce duplication of the annual anchor with a projected boosting objective."""
import json
from pathlib import Path
import sys

import numpy as np

from replay_joint import load_data, module_at, paths, read
from replay_joint_position import P304
from replay_latent_price import sha


NAMES = ('p322','direct','orthogonal_target','orthogonal_penalty',
         'target_increment','penalty_increment','penalty_half')
PENALTY = 4.
GROUPS = 256


def anchor_data(logs):
    keys,y,end,state,symbols,p = load_data(logs)
    good = np.isfinite(y)
    keys,y,end,state,p = (v[good] for v in (keys,y,end,state,p))
    for study,names,weights in (
        ('p316_native_peer_factor_exact',('factor','peer'),(.5,1.)),
        ('p322_native_spread_regime_exact',('spread','regime'),(.5,1.)),
    ):
        folder = paths(logs,study)
        reference = read(folder/'results.json')
        files = [folder/(m+'_increment.npz') for m in names]
        assert [sha(f) for f in files]==reference['exports_sha256']
        for path,weight in zip(files,weights):
            with np.load(path,allow_pickle=False) as stored:
                np.testing.assert_array_equal(keys,stored['keys'])
                p += weight*stored['increment']
    return keys,y,end,state,symbols,p


def projection(anchor,group,weight,min_count):
    """Return a weighted projection onto disjoint group-by-anchor vectors."""
    frequency = np.bincount(group,minlength=GROUPS)
    energy = np.bincount(group,weights=weight*anchor**2,minlength=GROUPS)
    enabled = (frequency>=min_count)&(energy>1.e-10)
    inverse = np.divide(1.,energy,out=np.zeros_like(energy),where=enabled)
    leverage = (weight*anchor**2)*inverse[group]
    def project(values):
        slope = np.bincount(group,weights=weight*anchor*values,minlength=GROUPS)*inverse
        return anchor*slope[group]
    return project,leverage,enabled[group]


def loss_function(labels,weights,project,leverage,penalty):
    def loss(prediction,dataset):
        gradient = weights*(prediction-labels)
        if penalty:
            gradient += penalty*weights*project(prediction)
        return gradient,weights*(1.+penalty*leverage)
    return loss


def verify():
    random = np.random.default_rng(323)
    anchor,weights = random.normal(size=24),random.uniform(.5,2.,24)
    y,prediction = random.normal(size=(2,24))
    g = np.repeat(np.arange(4),6)
    project,diag,known = projection(anchor,g,weights,4)
    assert known.all() and np.all(diag>=0.)
    np.testing.assert_allclose(project(project(y)),project(y),atol=1.e-12)
    np.testing.assert_allclose(project(y-project(y)),0.,atol=1.e-12)
    gradient,hessian = loss_function(y,weights,project,diag,PENALTY)(prediction,None)
    def objective(value):
        residual = value-y
        penalty = project(value)
        return .5*(weights@residual**2+PENALTY*(weights@penalty**2))
    step = np.eye(len(y))*1.e-5
    derivative = np.array([(objective(prediction+t)-objective(prediction-t))/2.e-5 for t in step])
    np.testing.assert_allclose(gradient,derivative,rtol=2.e-7,atol=1.e-9)
    analytic_diagonal = np.array([
        (loss_function(y,weights,project,diag,PENALTY)(prediction+t,None)[0][i]-gradient[i])/1.e-5
        for i,t in enumerate(step)
    ])
    np.testing.assert_allclose(hessian,analytic_diagonal,rtol=2.e-7,atol=1.e-9)


def fit(keys,y,end,state,base,own,risk):
    import lightgbm as lgb

    clock = keys//64
    dates = clock.astype('datetime64[m]').astype('datetime64[M]')
    phase = (2.*np.pi*(clock%1440))/1440.
    symbol = keys%64
    state = state%4
    group = symbol*4+state
    anchor = base/risk
    context = np.column_stack((symbol,state,np.sin(phase),np.cos(phase),anchor.clip(-12.,12.))).astype(np.float32)
    hashed = (keys.astype(np.uint64)*np.uint64(0xd6e8feb86659fd93)) >> 32
    sampled = hashed%32==0
    corr = np.zeros((len(keys),3))
    params = dict(objective='none',learning_rate=.045,num_leaves=18,min_data_in_leaf=450,
                  lambda_l2=32.,verbosity=-1,num_threads=4,force_col_wise=True,
                  deterministic=True,seed=323)
    cols = (0,1,2,3,4,5,6,11,12,17,18,23,24,29,30,35,36,41,42)
    def data(rows):
        return np.column_stack((context[rows],own[np.ix_(rows,cols)]))
    folds = {}
    for date in np.unique(dates)[6::3]:
        cutoff = int((date-1).astype('datetime64[m]').astype(np.int64))
        train = np.flatnonzero(sampled&(dates>=date-16)&(dates<date-1)&(end<cutoff))
        subset = np.flatnonzero((dates>=date)&(dates<date+3))
        assert len(train)>20000
        p = base[train]
        slope = (p@y[train])/(p@p)
        assert slope>.05
        z = ((y[train]/slope-p)/risk[train]).clip(-3.,3.)
        weights = (risk[train]/np.median(risk[train])).clip(.5,3.).astype(np.float64)
        project,diag,known = projection(anchor[train],group[train],weights,120)
        cross = project(z)
        orthogonal = z-cross
        residual_check = max(abs(project(orthogonal)))
        assert residual_check<2.e-12
        dataset = lgb.Dataset(data(train),label=z,weight=weights,
                              categorical_feature=[0,1],free_raw_data=False)
        trees = []
        for i,(target,penalty) in enumerate(((z,0.),(orthogonal,0.),(z,PENALTY))):
            objective = loss_function(target,weights,project,diag,penalty)
            m = lgb.train(params,dataset,num_boost_round=64,fobj=objective)
            trees.append(m.num_trees())
            for start in range(0,len(subset),64000):
                rows = subset[start:start+64000]
                corr[rows,i] = .2*risk[rows]*m.predict(data(rows),raw_score=True,num_threads=4)
        # This diagnostic reads predictions only, over the entire scoring block.
        # Its estimated slope never feeds the evaluation forecasts.
        scored_weights = (risk[subset]/np.median(risk[train])).clip(.5,3.)
        score_proj,_,_ = projection(anchor[subset],group[subset],scored_weights,120)
        normalized = corr[subset]/risk[subset,None]
        overlap = [(scored_weights@score_proj(v)**2)/(scored_weights@v**2) for v in normalized.T]
        folds[str(date)] = dict(rows=len(train),cutoff=cutoff,last=int(end[train].max()),trees=trees,
                               scored=len(subset),group_rows=int(known.sum()),constraint_error=float(residual_check),
                               correction_overlap=[float(v) for v in overlap])
        print('ORTHOGONAL FIT',date,len(train),trees,flush=True)
    return dates,corr,folds


def main(raw,logs,out):
    verify()
    benchmark = paths(logs,'p322_native_spread_regime_exact')/'results.json'
    proof = read(benchmark)
    keys,y,end,state,symbols,base = anchor_data(logs)
    recipe = module_at('p304_orthogonal_features',P304)
    own,risk,_,files = recipe.collect(raw,keys,y,end,symbols)
    feature = read(paths(logs,'p310_native_factor_supervision')/'results.json')
    assert files==feature['inputs'] and sha(P304)==feature['feature_sha256']
    dates,res,folds = fit(keys,y,end,state,base,own,risk)
    months = {}
    for date in np.unique(dates):
        here = dates==date
        p,t = base[here],y[here]
        a,b,c = res[here].T
        x = np.column_stack((p,p+a,p+b,p+c,p+.5*(b-a),p+.5*(c-a),p+.5*c,t))
        g = x.T@x
        old = proof['monthly'][str(date)]
        assert len(t)==old['labels']
        previous = np.asarray(old['gram'])
        np.testing.assert_allclose(g[(0,0,-1),(0,-1,-1)],previous[(5,5,-1),(5,-1,-1)],
                                  atol=3e-12,rtol=4e-11)
        months[str(date)] = dict(gram=g.tolist(),labels=len(t))
    report = dict(names=NAMES,monthly=months,folds=folds,inputs=files,penalty=PENALTY,
                  p322_sha256=sha(benchmark),feature_sha256=sha(P304),source_sha256=sha(Path(__file__)))
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temp.replace(out)
    print('COMPLETE',len(months),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

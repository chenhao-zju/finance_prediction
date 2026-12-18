"""Separate grouped target projection from the weighting of overlapping labels."""
import json
from pathlib import Path
import sys

import numpy as np

from replay_joint import module_at, paths, read
from replay_joint_position import P304
from replay_latent_price import sha
from replay_projection_loss import anchor_data, loss_function, projection, verify


NAMES = ('p322','direct','projected','overlap_direct','overlap_projected','p323',
         'overlap_only','joint_increment','projected_under_overlap','average_projection')
COLUMNS = (0,1,2,3,4,5,6,11,12,17,18,23,24,29,30,35,36,41,42)


def overlap_weights(full_position,full_symbol,full_sample,selected,weights,uniqueness):
    full = uniqueness(full_position[full_sample],full_symbol[full_sample])
    at = np.searchsorted(full_sample,selected)
    np.testing.assert_array_equal(full_sample[at],selected)
    value = full[at]
    adjustment = (value/np.median(value)).clip(.45,2.)
    alternative = weights*adjustment
    alternative *= weights.sum()/alternative.sum()
    return alternative,value


def check_overlap(recipe):
    # Count each future observation directly in a tiny chronological group.
    position = np.array([3,4,19,51,52,53,5,11])
    symbol = np.array([1,1,1,1,1,1,2,2])
    exact = []
    for i,(x,p) in enumerate(zip(position,symbol)):
        interval = np.arange(x+1,x+31)
        count = ((symbol[:,None]==p)&(position[:,None]<interval)&(position[:,None]+30>=interval))
        exact.append(np.mean(1./count.sum(axis=0)))
    a,b = overlap_weights(position,symbol,np.arange(len(symbol)),np.array([0,2,4,6]),
                          np.array([1.,2.,4.,8.]),recipe.uniqueness)
    np.testing.assert_allclose(b,np.asarray(exact)[[0,2,4,6]],rtol=0.,atol=2.e-14)
    np.testing.assert_allclose(a.sum(),15.,rtol=0.,atol=2.e-14)


def fit(keys,y,end,state,base,own,risk,index,uniqueness):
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
    corr = np.zeros((len(keys),4))
    params = dict(objective='none',learning_rate=.045,num_leaves=18,min_data_in_leaf=450,
                  lambda_l2=32.,verbosity=-1,num_threads=4,force_col_wise=True,
                  deterministic=True,seed=323)
    def data(rows):
        return np.column_stack((context[rows],own[np.ix_(rows,COLUMNS)]))
    folds = {}
    for date in np.unique(dates)[6::3]:
        cutoff = int((date-1).astype('datetime64[m]').astype(np.int64))
        available = (dates>=date-16)&(dates<date-1)&(end<cutoff)
        full_train = np.flatnonzero(available)
        small = np.flatnonzero(available&sampled)
        subset = np.flatnonzero((dates>=date)&(dates<date+3))
        p = base[small]
        slope = (p@y[small])/(p@p)
        assert slope>.05 and len(small)>20000
        target = ((y[small]/slope-p)/risk[small]).clip(-3.,3.)
        weight = (risk[small]/np.median(risk[small])).clip(.5,3.).astype(np.float64)
        second,purity = overlap_weights(index,symbol,full_train,small,weight,uniqueness)
        features = data(small)
        outputs = []
        errors = []
        enrolled = []
        for j,w in enumerate((weight,second)):
            project,diag,enabled = projection(anchor[small],group[small],w,120)
            adjusted = target-project(target)
            error = float(np.max(np.abs(project(adjusted))))
            assert error<2.e-12
            errors.append(error)
            enrolled.append(int(enabled.sum()))
            dataset = lgb.Dataset(features,label=target,weight=w,
                                  categorical_feature=[0,1],free_raw_data=False)
            for k,z in enumerate((target,adjusted)):
                objective = loss_function(z,w,project,diag,0.)
                m = lgb.train(params,dataset,num_boost_round=64,fobj=objective)
                outputs.append(m.num_trees())
                for start in range(0,len(subset),64000):
                    rows = subset[start:start+64000]
                    corr[rows,2*j+k] = .2*risk[rows]*m.predict(data(rows),raw_score=True,num_threads=4)
        folds[str(date)] = dict(rows=len(small),full_rows=len(full_train),cutoff=cutoff,last=int(end[small].max()),
                               latest_full=int(end[full_train].max()),trees=outputs,scored=len(subset),
                               projected_rows=enrolled,constraint_error=errors,
                               uniqueness_quantiles=np.quantile(purity,[.1,.5,.9]).tolist(),
                               effective_rows=[float(w.sum()**2/(w@w)) for w in (weight,second)])
        print('FACTORIAL FIT',date,len(small),len(full_train),outputs,flush=True)
    return dates,corr,folds


def main(raw,logs,out):
    verify()
    current = paths(logs,'p323_native_projection_loss')
    old = read(current/'results.json')
    assert sha(Path(sys.modules[anchor_data.__module__].__file__))==old['source_sha256']
    keys,y,end,state,symbols,base = anchor_data(logs)
    recipe = module_at('p304_overlap_recipe',P304)
    check_overlap(recipe)
    own,risk,index,files = recipe.collect(raw,keys,y,end,symbols)
    assert files==old['inputs'] and sha(P304)==old['feature_sha256']
    dates,adjust,folds = fit(keys,y,end,state,base,own,risk,index,recipe.uniqueness)
    months = {}
    for m in np.unique(dates):
        on = dates==m
        p,t = base[on],y[on]
        a,b,c,d = adjust[on].T
        matrix = np.column_stack((p,p+a,p+b,p+c,p+d,p+.5*(b-a),p+.5*(c-a),
                                  p+.5*(d-a),p+.5*(d-c),p+.25*((b-a)+(d-c)),t))
        g = matrix.T@matrix
        row = old['monthly'][str(m)]
        assert row['labels']==len(t)
        reference = np.asarray(row['gram'])
        np.testing.assert_allclose(g[np.ix_([0,1,2,5,-1],[0,1,2,5,-1])],
                                   reference[np.ix_([0,1,2,4,-1],[0,1,2,4,-1])],atol=3e-12,rtol=4e-11)
        months[str(m)] = dict(gram=g.tolist(),labels=len(t))
    result = dict(names=NAMES,monthly=months,folds=folds,inputs=files,
                  p323_sha256=sha(current/'results.json'),source_sha256=sha(Path(__file__)))
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)
    print('COMPLETE',len(months),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

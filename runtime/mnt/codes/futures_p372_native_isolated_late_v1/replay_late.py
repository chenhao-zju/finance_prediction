"""Train native late-return corrections on the frozen P360 benchmark."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay_joint import module_at, paths, read
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_magnitude import load_p360
from replay_overlap_projection import COLUMNS, overlap_weights
from replay_projection_loss import anchor_data, projection


NAMES = ('p360','full_correction','early_correction','late_correction','isolated_late_correction',
         'target_1_5','target_6_15','target_16_30','target')


def collect(raw, keys, y, end, symbols, recipe):
    own = np.empty((len(keys),len(COLUMNS)),np.float32)
    risk = np.empty(len(keys),np.float32)
    index = np.empty(len(keys),np.int32)
    parts = np.empty((len(keys),3),np.float64)
    opts = {'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
    inputs = []
    for i,symbol in enumerate(symbols):
        select = np.flatnonzero(keys%64==i)
        file = raw/(symbol+'.csv')
        frame = pd.read_csv(file,usecols=['Time',*recipe.FIELDS])
        time = pd.to_datetime(frame.Time,**opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        at = time.searchsorted(keys[select]//64)
        np.testing.assert_array_equal(time[at],keys[select]//64)
        np.testing.assert_array_equal(time[at+30],end[select])
        bars = [frame[f].to_numpy(np.float64) for f in recipe.FIELDS]
        close = bars[3]
        np.testing.assert_array_equal((close[at+30]/close[at]-1.).astype(y.dtype),y[select])
        first = close[at+5]/close[at]-1.
        early = close[at+15]/close[at]-1.
        parts[select] = np.column_stack((first,early-first,y[select].astype(np.float64)-early))
        a,b = recipe.features(time,bars,at)
        own[select],risk[select],index[select] = a[:,COLUMNS],b,at
        if i<2:
            cut = time.searchsorted(int(np.datetime64('2019-01','m').astype(np.int64)))
            before = at<cut
            x,z = recipe.features(time[:cut],[k[:cut] for k in bars],at[before])
            np.testing.assert_array_equal(x,a[before])
            np.testing.assert_array_equal(z,b[before])
        inputs.append(str(file))
        print('LATE RAW',symbol,len(select),flush=True)
    return own,risk,index,parts,sorted(inputs)


def exclude_early(early, late, weight, group):
    a = np.bincount(group,weights=weight*early**2,minlength=256)
    c = np.bincount(group,weights=weight*early*late,minlength=256)
    pooled = c.sum()/max(a.sum(),1.e-12)
    prior = .5*a.sum()/max(np.count_nonzero(a),1)
    slope = (c+prior*pooled)/(a+prior+1.e-12)
    return late-slope[group]*early


def train_labels(target, late, anchor, risk, group, weight):
    project,_,_ = projection(anchor,group,weight,120)
    full = (target/risk).clip(-5.,5.)
    front = ((target-late)/risk).clip(-5.,5.)
    back = (late/risk).clip(-5.,5.)
    full = full-project(full)
    front = front-project(front)
    back = back-project(back)
    isolated = exclude_early(front,back,weight,group)
    responses = np.column_stack((full,front,back,isolated))
    energy = weight@np.square(responses)
    assert np.all(energy>0.)
    ratio = np.sqrt(energy[0]/energy)
    return responses*ratio,ratio


def verify():
    n = 180
    x = np.linspace(-3.,3.,n)
    z = np.sin(np.arange(n)*.5)
    groups = np.tile([1,2,3],n//3)
    weight = np.linspace(.5,1.5,n)
    back = 1.5*x+.1*z
    out = exclude_early(x,back,weight,groups)
    assert abs((weight*x)@out)<1.e-10*abs((weight*x)@back)+.1
    t,norms = train_labels(x+back,back,z,np.ones(n),groups,weight)
    np.testing.assert_allclose(weight@np.square(t),np.full(4,weight@np.square(t[:,0])),rtol=1.e-13,atol=0.)
    assert norms[0]==1.


def fit(keys,y,end,dates,base,state,own,risk,index,parts,uniqueness):
    import lightgbm as lgb

    clock = keys//64
    phase = (2.*np.pi/1440.)*(clock%1440)
    symbol,state = keys%64,state%4
    group = symbol*4+state
    anchor = base/risk
    context = np.column_stack((symbol,state,np.sin(phase),np.cos(phase),anchor.clip(-12.,12.),np.log(risk))).astype(np.float32)
    hashed = (keys.astype(np.uint64)*np.uint64(0xd6e8feb86659fd93))>>32
    sampled = hashed%32==0
    corrections = np.zeros((len(keys),4),np.float64)
    params = dict(objective='regression',learning_rate=.045,num_leaves=18,min_data_in_leaf=450,
                  lambda_l2=32.,verbosity=-1,num_threads=4,force_col_wise=True,deterministic=True,seed=372)

    def data(rows):
        return np.column_stack((context[rows],own[rows]))

    folds = {}
    for date in np.unique(dates)[6::3]:
        cutoff = int((date-1).astype('datetime64[m]').astype(np.int64))
        mature = (dates>=date-16)&(dates<date-1)&(end<cutoff)
        full = np.flatnonzero(mature)
        train = np.flatnonzero(mature&sampled)
        chosen = np.flatnonzero((dates>=date)&(dates<date+3))
        assert end[full].max()<cutoff and len(train)>20000
        weight,_ = overlap_weights(index,symbol,full,train,np.ones(len(train)),uniqueness)
        z,ratio = train_labels(y[train],parts[train,2],anchor[train],risk[train],group[train],weight)
        x = data(train)
        learner = []
        for output in z.T:
            dataset = lgb.Dataset(x,label=output,weight=weight,categorical_feature=[0,1])
            learner.append(lgb.train(params,dataset,num_boost_round=64))
        for j in range(0,len(chosen),64000):
            at = chosen[j:j+64000]
            x = data(at)
            for k,m in enumerate(learner):
                corrections[at,k] = .2*risk[at]*m.predict(x,num_threads=4)
        mean_energy = weight@np.square(z)/weight.sum()
        folds[str(date)] = dict(rows=len(train),full_rows=len(full),cutoff=cutoff,last=int(end[train].max()),
                                latest_full=int(end[full].max()),scored=len(chosen),
                                trees=[m.num_trees() for m in learner],response_scale=ratio.tolist(),
                                response_energy=mean_energy.tolist())
        print('LATE CORRECTION FIT',date,len(train),len(chosen),flush=True)
    return corrections,folds


def main(raw,logs,directory):
    verify()
    keys,y,end,state,symbols,_ = anchor_data(logs)
    dates,base,identity,incumbent_sha = load_p360(logs,keys,y)
    recipe = module_at('p304_late_features',P304)
    own,risk,index,parts,inputs = collect(raw,keys,y,end,symbols,recipe)
    attribution_path = logs/'futures_p371_native_p360_gap_attribution_v1'/'results.json'
    archived = read(attribution_path)
    assert archived['key_sha256']==identity and archived['incumbent_overlay_sha256']==incumbent_sha
    p324 = paths(logs,'p324_native_overlap_projection')/'results.json'
    assert inputs==archived['inputs']==read(p324)['inputs']
    forecasts,folds = fit(keys,y,end,dates,base,state,own,risk,index,parts,recipe.uniqueness)
    monthly = {}
    for date in np.unique(dates):
        month = str(date)
        use = dates==date
        values = np.column_stack((base[use],forecasts[use],parts[use],y[use]))
        gram = values.T@values
        stats = np.asarray(archived['monthly'][month]['groups']).sum(axis=0)
        witness = np.r_[gram[0,[0,-1]],gram[-1,-1],gram[0,5:8]]
        np.testing.assert_allclose(witness,stats[1:7],atol=3.e-12,rtol=4.e-11)
        assert len(values)==stats[0]
        monthly[month] = dict(labels=len(values),gram=gram.tolist())
    save(directory/'results.json',dict(names=list(NAMES),inputs=inputs,monthly=monthly,folds=folds,
                key_sha256=identity,incumbent_overlay_sha256=incumbent_sha,attribution_sha256=sha(attribution_path),
                p324_sha256=sha(p324),source_sha256=sha(Path(__file__))))
    print('COMPLETE LATE CORRECTIONS',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

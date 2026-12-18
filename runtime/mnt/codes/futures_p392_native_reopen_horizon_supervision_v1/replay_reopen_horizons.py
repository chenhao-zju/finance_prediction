"""Train matched full and late horizon corrections within the P391 reopen phase."""
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from replay_daily_peers import incumbent
from replay_gap_passage import panel
from replay_joint import module_at, read
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_late import train_labels
from replay_overlap_projection import COLUMNS, overlap_weights
from replay_projection_loss import anchor_data

NAMES=('p386','full','late','mixed','late_minus_full','target')


def eligible(common):
    ok=np.isfinite(common[:,0])
    age=np.rint(np.expm1(common[ok,2])).astype(int)
    active=ok.copy()
    active[ok]=(age>=15)&(age<=34)
    return active


def collect(raw,keys,y,end,symbols,recipe):
    own=np.empty((len(keys),len(COLUMNS)),np.float32)
    gap=np.empty((len(keys),18),np.float32)
    risk=np.empty(len(keys),np.float32)
    index=np.empty(len(keys),np.int32)
    parts=np.empty((len(keys),3),np.float64)
    support=np.empty(len(keys),bool)
    files=[]
    for i,symbol in enumerate(symbols):
        path=raw/(symbol+'.csv')
        frame=pd.read_csv(path,usecols=['Time',*recipe.FIELDS])
        opts={'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        t=pd.to_datetime(frame.Time,**opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        bars=tuple(frame[k].to_numpy(np.float64) for k in recipe.FIELDS)
        take=np.flatnonzero(keys%64==i)
        at=t.searchsorted(keys[take]//64)
        close=bars[3]
        np.testing.assert_array_equal(t[at],keys[take]//64)
        np.testing.assert_array_equal(t[at+30],end[take])
        np.testing.assert_array_equal((close[at+30]/close[at]-1.).astype(y.dtype),y[take])
        first=close[at+5]/close[at]-1.
        front=close[at+15]/close[at]-1.
        parts[take]=np.column_stack((first,front-first,y[take].astype(np.float64)-front))
        x,r=recipe.features(t,bars,at)
        z,sequence=panel(t,bars,at,r,recipe.block)
        yes=eligible(z)
        if i<2:
            n=t.searchsorted(int(np.datetime64('2019-01','m').astype(np.int64)))
            use=at<n
            prior=panel(t[:n],tuple(v[:n] for v in bars),at[use],r[use],recipe.block)
            for across,prefix in zip((z,sequence),prior):
                np.testing.assert_array_equal(across[use],prefix)
            np.testing.assert_array_equal(yes[use],eligible(prior[0]))
        own[take],risk[take],index[take]=x[:,COLUMNS],r,at
        gap[take]=np.column_stack((z,sequence[:,0,0]))
        support[take]=yes
        files.append(str(path))
        print('REOPEN HORIZON INPUT',symbol,len(at),int(yes.sum()),flush=True)
    return own,gap,risk,index,parts,support,sorted(files)


def fit(keys,y,end,state,baseline,own,gap,risk,index,parts,support,uniqueness):
    clock=keys//64
    dates=clock.astype('datetime64[m]').astype('datetime64[M]')
    angle=2.*np.pi*(clock%1440)/1440.
    symbol,state=keys%64,state%4
    group=symbol*4+state
    anchor=baseline/risk
    context=np.column_stack((symbol,state,np.sin(angle),np.cos(angle),anchor.clip(-12.,12.))).astype(np.float32)
    hashed=(keys.astype(np.uint64)*np.uint64(0xd6e8feb86659fd93))>>32
    sampled=(hashed%16==0)&support
    pred=np.zeros((len(keys),3))
    params=dict(objective='regression',learning_rate=.045,num_leaves=18,min_data_in_leaf=450,
                lambda_l2=32.,deterministic=True,force_col_wise=True,num_threads=4,seed=392,verbosity=-1)

    def data(rows):
        return np.column_stack((context[rows],own[rows],gap[rows]))

    folds={}
    for date in np.unique(dates)[6::3]:
        cutoff=int((date-1).astype('datetime64[m]').astype(np.int64))
        mature=(dates>=date-16)&(dates<date-1)&(end<cutoff)
        full=np.flatnonzero(mature&support)
        train=np.flatnonzero(mature&sampled)
        score=np.flatnonzero((dates>=date)&(dates<date+3)&support)
        assert end[full].max()<cutoff and len(train)>5000
        raw_weight=(risk[train]/np.median(risk[train])).clip(.5,3.)
        weight,_=overlap_weights(index,symbol,full,train,raw_weight,uniqueness)
        responses,scale=train_labels(y[train],parts[train,2],anchor[train],risk[train],group[train],weight)
        full_y,late_y=responses[:,0],responses[:,2]
        mixture=.5*(full_y+late_y)
        ratio=np.sqrt((weight@np.square(full_y))/(weight@np.square(mixture)))
        target=np.column_stack((full_y,late_y,mixture*ratio))
        mean_energy=weight@np.square(target)/weight.sum()
        np.testing.assert_allclose(mean_energy,mean_energy[0],rtol=3.e-13,atol=0.)
        x=data(train)
        models=[]
        for arr in target.T:
            sample=lgb.Dataset(x,label=arr,weight=weight,categorical_feature=[0,1])
            models.append(lgb.train(params,sample,num_boost_round=64))
        for i in range(0,len(score),64000):
            selected=score[i:i+64000]
            x=data(selected)
            for j,model in enumerate(models):
                pred[selected,j]=.2*risk[selected]*model.predict(x,num_threads=4)
        folds[str(date)]=dict(rows=len(train),mature_rows=len(full),latest=int(end[full].max()),
            cutoff=cutoff,scored=len(score),trees=[m.num_trees() for m in models],
            response_energy=mean_energy.tolist(),late_scale=float(scale[2]),mixed_scale=float(ratio))
        print('REOPEN HORIZON FIT',date,len(train),len(score),flush=True)
    return dates,pred,folds


def main(raw,logs,out):
    keys,y,end,state,symbols,_=anchor_data(logs)
    base,identity,upstream,archive=incumbent(logs,keys,y)
    phase_path=logs/'futures_p391_native_gap_phase_horizon_v1'/'results.json'
    phase=read(phase_path)
    assert phase['key_sha256']==identity
    recipe=module_at('p304_local_reopen_horizons',P304)
    own,gap,risk,index,parts,support,files=collect(raw,keys,y,end,symbols,recipe)
    assert files==phase['inputs']==archive['inputs']
    dates,pred,folds=fit(keys,y,end,state,base,own,gap,risk,index,parts,support,recipe.uniqueness)
    np.testing.assert_array_equal(pred[~support],0.)
    monthly={}
    for date in np.unique(dates):
        month=str(date)
        use=dates==date
        p,t=base[use],y[use].astype(np.float64)
        a,b,c=pred[use].T
        x=np.column_stack((p,a,b,c,b-a,t))
        active=support[use]
        g=x.T@x
        hp=x.T@parts[use]
        np.testing.assert_allclose(hp.sum(axis=1),g[:,-1],rtol=4.e-11,atol=3.e-12)
        earlier=phase['monthly'][month]
        frozen=np.asarray(earlier['gram']).sum(axis=0)
        np.testing.assert_allclose(g[[0,0,-1],[0,-1,-1]],frozen[[0,0,-1],[0,-1,-1]],rtol=4.e-11,atol=3.e-12)
        assert int(active.sum())==sum(earlier['counts'][2:4])
        monthly[month]=dict(labels=len(t),covered=int(active.sum()),gram=g.tolist(),horizon=hp.tolist(),
                            covered_energy=float(t[active]@t[active]))
    save(out/'results.json',dict(names=list(NAMES),inputs=files,monthly=monthly,folds=folds,key_sha256=identity,
        p386_sha256=upstream,p391_sha256=sha(phase_path),
        trainer_sha256=sha(Path(sys.modules[train_labels.__module__].__file__)),source_sha256=sha(Path(__file__))))
    print('COMPLETE NATIVE REOPEN HORIZON SUPERVISION',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

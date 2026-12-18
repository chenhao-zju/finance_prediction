"""Rebuild the P391/P392 predictions on the exact same native reopen rows."""
from pathlib import Path
import sys

import numpy as np

from replay_daily_peers import incumbent
from replay_gap_passage import fit as original_fit
from replay_joint import module_at, read
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_projection_loss import anchor_data
import replay_reopen_horizons as narrowed

NAMES=('p386','p390_common','p390_reverse','p390_forward','p391_middle',
       'p392_full','p392_late','p392_mixed','target')


def collect(raw,keys,y,end,symbols,recipe):
    extra=np.empty((len(keys),1,2,6),np.float32)
    ids=keys%64
    calls=iter([entry for i in range(len(symbols)) for entry in ([i,None] if i<2 else [i])])
    panel=narrowed.panel

    def capture(t,bars,at,risk,block):
        reference=panel(t,bars,at,risk,block)
        i=next(calls)
        if i is not None:
            use=np.flatnonzero(ids==i)
            np.testing.assert_array_equal(t[at],keys[use]//64)
            extra[use]=reference[1]
        return reference

    narrowed.panel=capture
    try:
        own,gap,risk,index,parts,support,inputs=narrowed.collect(raw,keys,y,end,symbols,recipe)
    finally:
        narrowed.panel=panel
    assert next(calls,-1)==-1
    np.testing.assert_array_equal(gap[:,12:],extra[:,0,0])
    return own,gap,risk,index,parts,support,inputs,extra


def main(raw,logs,out):
    keys,y,end,state,symbols,_=anchor_data(logs)
    base,identity,prior,archive=incumbent(logs,keys,y)
    locations=[logs/name/'results.json' for name in ('futures_p390_native_gap_first_passage_v1',
               'futures_p391_native_gap_phase_horizon_v1','futures_p392_native_reopen_horizon_supervision_v1')]
    p390,p391,p392=map(read,locations)
    assert all(p['key_sha256']==identity and p['inputs']==archive['inputs'] for p in (p390,p391,p392))
    assert p390['p386_sha256']==p392['p386_sha256']==prior
    assert p392['source_sha256']==sha(Path(narrowed.__file__))
    recipe=module_at('p304_reopen_pair_inputs',P304)
    own,gap,risk,index,parts,support,files,extra=collect(raw,keys,y,end,symbols,recipe)
    assert files==archive['inputs']
    when,original,folds,broad=original_fit(keys,y,end,state,base,own,gap[:,:12],extra,risk,index,recipe.uniqueness)
    assert folds==p390['folds']
    assert np.all(original[~broad]==0.)
    del extra
    date,latest,folds=narrowed.fit(keys,y,end,state,base,own,gap,risk,index,parts,support,recipe.uniqueness)
    assert folds==p392['folds']
    np.testing.assert_array_equal(when,date)
    assert np.all(latest[~support]==0.)
    monthly={}
    unit=np.eye(len(NAMES))
    replay390=np.stack((unit[0],unit[1],unit[2],unit[3],unit[3]-unit[2],unit[-1]))
    replay392=np.stack((unit[0],unit[5],unit[6],unit[7],unit[6]-unit[5],unit[-1]))
    for month in np.unique(date):
        m=str(month)
        use=date==month
        a,b,c=original[use].T
        t=y[use].astype(np.float64)
        yes=support[use]
        x=np.column_stack((base[use],a,b,c,np.where(yes,b,0.),latest[use],t))
        gram=x.T@x
        inside=x[yes].T@x[yes]
        ref=np.asarray(p391['monthly'][m]['gram'])[2:4].sum(axis=0)
        np.testing.assert_allclose(replay390@inside@replay390.T,ref,atol=3.e-12,rtol=4.e-11)
        for project,old in ((replay390,p390),(replay392,p392)):
            previous=old['monthly'][m]
            assert len(x)==previous['labels']
            np.testing.assert_allclose(project@gram@project.T,previous['gram'],atol=3.e-12,rtol=4.e-11)
        assert yes.sum()==p392['monthly'][m]['covered']==sum(p391['monthly'][m]['counts'][2:4])
        h=x.T@parts[use]
        np.testing.assert_allclose(replay392@h,p392['monthly'][m]['horizon'],atol=3.e-12,rtol=4.e-11)
        monthly[m]=dict(labels=len(x),support=int(yes.sum()),gram=gram.tolist(),supported_gram=inside.tolist(),
                        horizon=h.tolist())
    save(out/'results.json',dict(names=list(NAMES),monthly=monthly,inputs=files,key_sha256=identity,
         p386_sha256=prior,upstream_sha256=[sha(p) for p in locations],source_sha256=sha(Path(__file__))))
    print('COMPLETE EXACT NATIVE REOPEN PAIR',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

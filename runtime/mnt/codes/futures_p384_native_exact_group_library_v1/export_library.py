"""Export exact product-time cross-products of the P357 and P360 frozen library."""
from pathlib import Path
import sys

import numpy as np

from replay_joint import paths, read
from replay_joint_recent import STUDIES, key_digest, save
from replay_latent_price import sha
from replay_projection_loss import anchor_data

BINS = [480,600,780,1080]


def summarize(x, group, size):
    order = np.argsort(group,kind='stable')
    order_x = x[order]
    sizes = np.bincount(group,minlength=size)
    ends = np.r_[0,np.cumsum(sizes)]
    gram = np.zeros((size,x.shape[1],x.shape[1]))
    for i in np.flatnonzero(sizes):
        block = order_x[ends[i]:ends[i+1]]
        gram[i] = block.T@block
    return gram,sizes


def main(raw, logs, directory):
    keys,y,_,_,symbols,anchor = anchor_data(logs)
    identity = key_digest(keys)
    parent = paths(logs,'p357_native_joint_recent')
    area = paths(logs,'p360_native_price_flow_loops')
    proof=read(parent/'results.json')
    overlay=read(area/'overlay.json')
    extra=read(area/'p360_manifest.json')
    assert extra['source_sha256']==overlay['study_sha256']==sha(area/'results.json')
    assert overlay['key_sha256']==identity and overlay['archive_sha256']==sha(parent/'results.json')
    archive=paths(logs,'p331_native_multiscale_detail')
    increment=archive/'baseline_increment.npz'
    assert sha(increment)==read(archive/'results.json')['baseline_export_sha256']
    with np.load(increment,allow_pickle=False) as z:
        assert str(z['source_sha256'])==proof['base_sha256']
        np.testing.assert_array_equal(keys,z['keys'])
        anchor += z['increment']
    branches={}
    for name,manifest in dict(proof['provenance'],p360=extra).items():
        file=(area if name=='p360' else parent)/(name+'_predictions.npy')
        assert manifest['key_sha256']==identity and manifest['predictions_sha256']==sha(file)
        branches[name]=np.load(file,mmap_mode='r',allow_pickle=False)
        assert len(branches[name])==len(keys)
    clock=keys//64
    category=(keys%64)*5+np.searchsorted(BINS,clock%1440,side='right')
    months=clock.astype('datetime64[m]').astype('datetime64[M]')
    all_months=sorted(proof['monthly'])
    output=[]
    counts=[]
    q=np.eye(18)
    overlay_basis=np.stack((q[1]+.25*q[4]+.125*q[6],q[16]-q[14],q[16]-q[15],q[-1]))
    pick=np.r_[np.arange(14),17]
    for date in all_months:
        use=months==np.datetime64(date)
        cols=[anchor[use],branches['p345'][use]]
        for name in STUDIES:
            a,b,c=branches[name][use].T
            cols.extend((a,c-a,c-b))
        x=np.column_stack((*cols,branches['p360'][use],y[use]))
        g,n=summarize(x,category[use],len(symbols)*5)
        total=g.sum(axis=0)
        np.testing.assert_allclose(total[np.ix_(pick,pick)],proof['monthly'][date]['gram'],atol=3.e-12,rtol=4.e-11)
        np.testing.assert_allclose(overlay_basis@total@overlay_basis.T,overlay['monthly'][date]['gram'],
                                   atol=3.e-12,rtol=4.e-11)
        assert len(x)==n.sum()==proof['monthly'][date]['labels']
        output.append(g)
        counts.append(n)
    p371=logs/'futures_p371_native_p360_gap_attribution_v1'/'results.json'
    groups=read(p371)
    inputs=sorted(str(raw/(name+'.csv')) for name in symbols)
    assert inputs==groups['inputs'] and identity==groups['key_sha256']
    name=f'{directory}/library.npz'
    np.savez_compressed(name,grams=np.asarray(output),counts=np.asarray(counts))
    save(directory/'results.json',dict(names=proof['names'][:-1]+['p360_common','p360_rotated','p360_observed','target'],
         months=all_months,labels=len(keys),symbols=list(symbols),windows=groups['windows'],
         inputs=inputs,key_sha256=identity,p357_sha256=sha(parent/'results.json'),p360_sha256=sha(area/'overlay.json'),
         p371_sha256=sha(p371),library_sha256=sha(Path(name)),source_sha256=sha(Path(__file__))))
    print('COMPLETE EXACT NATIVE GROUP LIBRARY',len(all_months),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

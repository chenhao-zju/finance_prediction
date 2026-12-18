"""Replay recent frozen branches, retain row predictions and form exact joint score moments."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from replay_joint import paths, read
from replay_latent_price import sha
from replay_projection_loss import anchor_data

STUDIES = {
    'p352': ('p352_native_peer_percentiles','replay_peer_percentiles','fit'),
    'p353': ('p353_native_price_events','replay_price_events','fit'),
    'p354': ('p354_native_terminal_bounce','replay_terminal_bounce','train'),
    'p356': ('p356_native_dynamic_peer_covariance','replay_dynamic_peers','fit'),
}


def key_digest(keys):
    little_endian = np.ascontiguousarray(keys,dtype='<i8')
    return hashlib.sha256(memoryview(little_endian)).hexdigest()


def save(output, report):
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temp.replace(output)


def export_branch(raw, logs, directory, arm):
    study,name,entry = STUDIES[arm]
    module = importlib.import_module(name)
    old_file = paths(logs,study)/'results.json'
    old = read(old_file)
    assert old['source_sha256'] == sha(Path(module.__file__))
    source = getattr(module,entry)
    path = directory/(arm+'_predictions.npy')
    working = directory/(arm+'_working.npy')
    identity = {}

    def capture(keys,*args):
        days,predictions,folds = source(keys,*args)
        assert predictions.shape == (len(keys),3)
        identity['key_sha256'] = key_digest(keys)
        np.save(working,predictions,allow_pickle=False)
        return days,predictions,folds

    setattr(module,entry,capture)
    replay = directory/(arm+'_replay.json')
    module.main(raw,logs,replay)
    new = read(replay)
    assert new.keys()==old.keys() and new['inputs']==old['inputs'] and new['folds']==old['folds']
    assert new['baseline_export_sha256']==old['baseline_export_sha256']
    assert new['p324_sha256']==old['p324_sha256']
    assert new['names']==old['names'] and new['monthly'].keys()==old['monthly'].keys()
    for month,row in new['monthly'].items():
        prior = old['monthly'][month]
        assert row['labels']==prior['labels'] and row['covered']==prior['covered']
        np.testing.assert_allclose(row['gram'],prior['gram'],atol=3.e-12,rtol=4.e-11)
        np.testing.assert_allclose(row['covered_energy'],prior['covered_energy'],atol=3.e-12,rtol=4.e-11)
    working.replace(path)
    save(directory/(arm+'_manifest.json'),dict(identity,source_sha256=sha(old_file),predictions_sha256=sha(path)))
    print('VERIFIED',arm,flush=True)


def export_incumbent(raw, logs, directory):
    import export_product_quality as source

    old_file = paths(logs,'p351_native_product_quality')/'results.json'
    prior = read(old_file)
    assert sha(Path(source.__file__)) == prior['source_sha256']
    assert sha(Path(source.__file__).with_name('weight_schedule.json')) == prior['schedule_sha256']
    load,aggregate = source.anchor_data,source.bucket_grams
    info = {}
    working = directory/'p345_working.npy'
    path = directory/'p345_predictions.npy'

    def capture_keys(where):
        data = load(where)
        info['key_sha256'] = key_digest(data[0])
        return data

    def capture_forecast(days, product, rows, first_day, size, width):
        if not working.exists():
            np.save(working,rows[:,0].copy(),allow_pickle=False)
        return aggregate(days, product, rows, first_day, size, width)

    source.anchor_data = capture_keys
    source.bucket_grams = capture_forecast
    output = directory/'p351_replay.json'
    source.main(raw,logs,output)
    summary = read(output)
    for key in ('inputs','labels','p345_sha256','schedule_sha256','max_maturity_lag_minutes'):
        assert summary[key] == prior[key]
    working.replace(path)
    save(directory/'p345_manifest.json',dict(info,source_sha256=summary['p345_sha256'],predictions_sha256=sha(path)))
    print('VERIFIED p345',flush=True)


def combine(logs, directory):
    keys,y,_,_,_,anchor = anchor_data(logs)
    run = paths(logs,'p331_native_multiscale_detail')
    witness = read(run/'results.json')
    base = run/'baseline_increment.npz'
    assert sha(base)==witness['baseline_export_sha256']
    with np.load(base,allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['keys'],keys)
        anchor += stored['increment']
    identity = key_digest(keys)
    arrays, provenance = {}, {}
    for arm in ('p345',*STUDIES):
        provenance[arm] = read(directory/(arm+'_manifest.json'))
        assert provenance[arm]['key_sha256']==identity
        path = directory/(arm+'_predictions.npy')
        assert sha(path)==provenance[arm]['predictions_sha256']
        arrays[arm] = np.load(path,mmap_mode='r',allow_pickle=False)
        assert len(arrays[arm])==len(keys)
    names = ['p324','p345']+[arm+suffix for arm in STUDIES for suffix in ('_common','_vs_common','_vs_matched')]+['target']
    months = (keys//64).astype('datetime64[m]').astype('datetime64[M]')
    monthly = {}
    for date in np.unique(months):
        at = months==date
        columns = [anchor[at],arrays['p345'][at]]
        for name in STUDIES:
            a,b,c = arrays[name][at].T
            columns.extend((a,c-a,c-b))
        x = np.column_stack((*columns,y[at]))
        g = x.T@x
        monthly[str(date)] = dict(labels=len(x),gram=g.tolist())
    record = dict(names=names,labels=len(keys),monthly=monthly,provenance=provenance,
                  base_sha256=witness['p324_sha256'],source_sha256=sha(Path(__file__)))
    save(directory/'results.json',record)
    print('COMPLETE JOINT',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    mode = sys.argv[1]
    raw,logs,directory = map(Path,sys.argv[2:])
    if mode in STUDIES:
        export_branch(raw,logs,directory,mode)
    elif mode=='p345':
        export_incumbent(raw,logs,directory)
    else:
        assert mode=='combine'
        combine(logs,directory)

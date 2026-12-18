"""Append-only, chronological forecasting. This module never outputs a test score."""
from bars import ROOT,sha,Path,np,json,argparse
from rules import start,select,mature,plans
import os,hashlib,shutil
if not __debug__:raise RuntimeError('Do not use optimized Python')
def pack(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def get(path):
    return json.loads(path.read_bytes())
def lock(path,obj):
    with path.open('xb') as f:
        f.write(pack(obj));f.flush();os.fsync(f.fileno())
    path.chmod(0o444)
    return sha(path)
def policy():
    files='rules.py bars.py issue_heads.py frozen_infer.py prepare_clock.py forward.py weights.json peer_weights.json raw_manifest.json'.split()
    return {p:sha(ROOT/p) for p in files}
def load(file,expected):
    assert sha(file)==expected
    with np.load(file) as z:return [z[i] for i in ('key','close','pred')]
def verify(out):
    seal=get(out/'seal.json')
    spec=get(out/'policy.json')
    assert spec['code']==policy()
    assert spec['bars']==sha(out/'bars.json') and spec['heads']==sha(out/'heads.json')
    prev=sha(out/'policy.json')
    for m in spec['months']:
        path=out/(m+'.json')
        d=get(path)
        assert d['prev']==prev and d['month']==m and d['last_used']<start(m) and d['latest']<start(m)
        assert d['forecast']==sha(out/(m+'.npz'))
        prev=sha(path)
    assert prev==seal['last'] and seal['state']==sha(out/'state.json') and seal['tail']==sha(out/'tail.npz')
    return seal
def forward(work,out,history=None):
    source=get(work/'heads.json')
    months=sorted(source['files'])
    assert months and source['symbols']==sorted(get(ROOT/'raw_manifest.json'))
    out.mkdir(parents=True,exist_ok=False)
    past=[];previous=None;tail=None;parent=None
    if history:
        s=verify(history)
        parent=sha(history/'seal.json');last_minute=s['end']
        state=get(history/'state.json')
        past=state['past'];previous=state['current']
        tail=load(history/'tail.npz',s['tail'])
        assert previous['month']<=months[0]
    else:
        assert months[0]=='2018-01'
    for file in ('bars.json','heads.json'):
        lock(out/file,get(work/file))
    prev=lock(out/'policy.json',dict(code=policy(),months=months,parent=parent,plans=plans,
          bars=sha(out/'bars.json'),heads=sha(out/'heads.json')))
    for m in months:
        if previous and previous['month']<m:
            stats=mature(tail,start(m))
            past.append(dict(previous,**stats))
            tail=None
        # The choice is made before opening the month being forecast.
        choice=select(past,m)
        if tail is not None:assert pack(previous)==pack(choice)
        info=source['files'][m]
        assert info['latest']<start(m)
        block=load(work/(m+'.npz'),info['sha'])
        k,c,x=block
        assert len(k)==info['rows'] and np.all(np.diff(k)>0)
        assert k[0]//64>=start(m) and k[-1]//64<start(str(np.datetime64(m,'M')+1))
        if previous:assert k[0]//64>last_minute
        a=(x.astype('f8')@np.array(choice['coeff'])).astype('f4')
        assert np.isfinite(a).all()
        path=out/(m+'.npz')
        with path.open('xb') as f:np.savez_compressed(f,key=k,prediction=a)
        path.chmod(0o444)
        last_minute=int(k[-1]//64)
        prev=lock(out/(m+'.json'),dict(choice,prev=prev,forecast=sha(path),rows=len(k),
            latest=info['latest'],head_sha=info['sha'],last_minute=last_minute))
        print('locked',m,len(k),prev[:12],flush=True)
        tail=block if tail is None else [np.concatenate(z) for z in zip(tail,block)]
        previous=choice
    with (out/'tail.npz').open('xb') as f:np.savez(f,key=tail[0],close=tail[1],pred=tail[2])
    (out/'tail.npz').chmod(0o444)
    state=lock(out/'state.json',dict(past=past,current=previous))
    lock(out/'seal.json',dict(last=prev,state=state,tail=sha(out/'tail.npz'),end=last_minute))
    verify(out)
    print('sealed',sha(out/'seal.json'),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ['work','history','out']:a.add_argument('--'+k,type=Path,required=k!='history')
    forward(**vars(a.parse_args()))

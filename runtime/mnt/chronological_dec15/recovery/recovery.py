"""Historical and incremental issuance. No final score is produced by this program."""
from design import *
from forward import hashlib
WORK=Path('/tmp/recover_dec15')
BASE=HOME.parent/'ledger'
def files():
    return {n:sha(HOME/n) for n in ['donors.py','inputs.py','flow.py','design.py','recovery.py','inventory.json']}
def write(p,**values):
    with p.open('xb') as f:np.savez(f,**values)
    p.chmod(0o444)
    return sha(p)
def read(p):
    with np.load(p) as z:return {n:z[n] for n in z.files}
def audit(out):
    seal=get(out/'seal.json');spec=get(out/'policy.json')
    assert spec['code']==files()
    prev=sha(out/'policy.json')
    for m in spec['months']:
        f=out/(m+'.json');entry=get(f)
        assert prev==entry['prev'] and max(entry['last'],entry['graph_last'],entry['training'])<start(m)
        assert sha(out/(m+'.npz'))==entry['lock']
        prev=sha(f)
    assert prev==seal['last'] and sha(out/'state.npz')==seal['state'] and sha(out/'tail.npz')==seal['tail']
    return seal
def save_past(path,past):
    if not past:return write(path,month=np.array([],dtype='U7'))
    return write(path,**{name:np.stack([z[name] for z in past]) for name in past[0]})
def load_past(path):
    data=read(path)
    return [{n:a[i].item() if a[i].ndim==0 else a[i] for n,a in data.items()} for i in range(len(data['month']))]
def batch(work,base,m):
    aux=work/(m+'.npz'); raw=work/(m+'-inputs.npz')
    assert sha(aux)==get(work/'ready.json')['files'][m]['sha']
    assert sha(raw)==get(work/'inputs.json')['files'][m]['hash']
    v=read(aux);a=read(raw);p=read(base/(m+'.npz'))
    np.testing.assert_array_equal(v['key'],p['key'])
    return dict(k=v['key'],c=v['close'],aux=v['opinion'],h=a['h'],p=p['prediction']),a['stat']
def schema():
    k=np.arange(51)
    x,blocks=basis(k,np.zeros(51),np.zeros((51,3)),np.zeros((51,37)),np.zeros((3,51,51)))
    return x.shape[1],blocks,plans(blocks)
def issue(work,base,out,history=None):
    verify(base)
    inv=get(HOME/'inventory.json')
    assert sha(HOME/'inventory.json')=='27883e331511bdc814635cb8f9529dd091fabfae5217655f19ee9c9fbd0bb28d'
    feat=get(work/'inputs.json');aux=get(work/'ready.json')
    assert feat['base']==sha(base/'seal.json') and feat['script']==sha(HOME/'inputs.py') and feat['flow']==sha(HOME/'flow.py')
    months=get(base/'policy.json')['months']
    assert months==sorted(feat['files'])==sorted(aux['files'])
    past=[];tail=None;parent=None;last=-1
    if history:
        seal=audit(history)
        parent=sha(history/'seal.json');last=seal['end']
        assert get(base/'policy.json')['parent']==seal['base']
        past=load_past(history/'state.npz');tail=read(history/'tail.npz')
    else:
        assert months[0]=='2018-01' and sha(base/'seal.json')==inv['baseline']
    dim,blocks,spec=schema()
    out.mkdir(parents=True,exist_ok=False)
    prev=lock(out/'policy.json',dict(code=files(),blocks=blocks,grid=[q[:3] for q in spec],parent=parent,months=months,
             base=sha(base/'seal.json'),features=sha(work/'inputs.json'),sources=sha(work/'ready.json')))
    for m in months:
        if tail is not None:
            old=str(tail['m']);assert old<=m
            if old<m:
                past.append(observe(old,tail['k'],tail['c'],tail['x'],tail['w'],tail['which'],start(m)))
                tail=None
        # No use of this month's inputs until this selection has been made.
        w,which,pick=decide(past,m,spec,dim)
        cut=max([v['last'] for v in past]+[-1])
        if tail is not None:
            np.testing.assert_array_equal(tail['w'],w)
            assert int(tail['pick'])==pick
        data,stat=batch(work,base,m)
        assert data['k'][0]//64>last
        rows=len(data['k'])
        if tail is not None:
            data={name:np.concatenate([tail[name],v]) for name,v in data.items()}
        x,features=basis(data['k'],data['p'],data['aux'],data['h'],stat)
        assert features==blocks
        if tail is not None:np.testing.assert_allclose(x[:-rows],tail['x'],rtol=1e-5,atol=1e-10)
        # Independently truncate the live month at a complete minute for cross-sectional verification.
        key=data['k'];n=(key//64).searchsorted(key[len(key)//2]//64,side='right')
        sub,_=basis(key[:n],data['p'][:n],data['aux'][:n],data['h'][:n],stat)
        np.testing.assert_allclose(x[:n],sub,rtol=1e-5,atol=1e-10)
        pred=(x[-rows:].astype('f8')@w[pick]).astype('f4')
        assert np.isfinite(pred).all()
        digest=write(out/(m+'.npz'),key=key[-rows:],prediction=pred,w=w,which=which,pick=pick)
        graph=feat['files'][m]['graph_last']
        for name,v in aux['files'][m]['models'].items():assert inv['weights'][name]==v
        train=max([get(base/(m+'.json'))['latest']]+[v[1] for v in aux['files'][m]['models'].values()])
        assert max(cut,graph,train)<start(m)
        last=int(key[-1]//64)
        prev=lock(out/(m+'.json'),dict(prev=prev,lock=digest,last=cut,training=train,graph_last=graph,
                  month=m,rows=rows,prior=[v['month'] for v in past],pick=pick,model=spec[pick][:3],shortlist=which,
                  coeff=w[pick].tolist(),prefix=int(n),end=last))
        print('locked',m,rows,prev[:12],flush=True)
        tail=dict(data,x=x,w=w,which=which,pick=pick,m=m)
    state=save_past(out/'state.npz',past)
    ts=write(out/'tail.npz',**tail)
    lock(out/'seal.json',dict(last=prev,state=state,tail=ts,end=last,base=sha(base/'seal.json')))
    audit(out)
    print('sealed',sha(out/'seal.json'),flush=True)
if __name__=='__main__':issue(WORK,BASE,HOME/'ledger')


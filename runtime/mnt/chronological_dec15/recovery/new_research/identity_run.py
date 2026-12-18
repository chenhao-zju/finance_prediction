"""Reissue the latest certified frozen product network from 37 original and 9 market inputs."""
from identity_source import *
from signals import verify_cache
from synchronous_dev import read
INPUT=Path('/tmp/dec16_identity_inputs')
BODY=Path('/tmp/dec15_raw_only')
STAGE=Path('/tmp/dec15_auction_from_bars')
def prepare(body,cache,out,previous=None,stage=STAGE,rawdir=Path('/mnt/datasets/minDataSum')):
    if not __debug__:raise RuntimeError('enable assertions')
    arch=get(ROOT/'identity_archive.json')
    decision=get(ROOT/'identity_decision.json')
    assert decision['script']==sha(ROOT/'identity_decide.py') and decision['validator']==sha(ROOT/'afterlead_review.py')
    assert arch['code']==sha(ROOT/'identity_source.py') and arch['plan']==PLAN and arch['prior']==sha(ROOT/'triple_archive.json')
    assert decision['family']=='idunknown' and decision['choice']==792 and decision['rule']==['tight',0,3.,'late',0]
    assert decision['approved']==[['idunknown',792],['idunknown',1173],['idshared',851]]
    assert decision['transform']==sha(ROOT/'identity_effect.py') and decision['source']==sha(ROOT/'timinglead_history.json')
    for fam,q in decision['evidence'].items():
        assert q['hash']==sha(ROOT/(fam+'_validation.json'))
        v=get(ROOT/(fam+'_validation.json'));assert v['code']==sha(ROOT/(fam+'_dev.py'))
        assert all(sha(ROOT/n)==h for n,h in v['modules'].items())
    proof=arch['years']['2017'];cut=proof['last']
    assert cut==24718500 and cut<start('2017-01')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    models=[model(2017,t) for t in TAGS]
    known=np.zeros(52,dtype=bool);known[proof['known']]=True
    for tag,(_,ck,h) in zip(TAGS,models):
        entry=proof['checks'][tag]
        assert entry['weight']==h and ck['audit']['max_train_label_end']==cut
        np.testing.assert_array_equal(known,ck['known'])
        for f in ['mean','std']:assert digest(ck[f])==entry[f]
    cat,_=verify_cache(cache);bars=get(body/'bars.json');spec=get(stage/'stage.json')
    assert bars['symbols']==cat['names'] and len(cat['names'])==51
    assert spec['script']==sha(ROOT/'auction_source.py') and spec['archive']==sha(ROOT/'auction_archive.py')
    assert spec['market']==sha(cache/'catalog.json') and spec['body']==sha(body/'bars.json')
    assert spec['archived']==(previous is None)
    assert set(spec['files'])=={s for s,meta in bars['files'].items() if meta['rows']}
    ctx={};seam=None;bound=start('2018-01')-1
    if previous is None:
        assert sha(stage/'stage.json')==get(ROOT/'auction_alignment.json')['stage']
    else:
        r=get(previous/'ready.json');seam=sha(previous/'ready.json')
        assert r['script']==sha(Path(__file__)) and r['evidence']==sha(ROOT/'identity_archive.json')
        bound=r['end']
        ctx=read(previous/'path_context.npz',r['tail'])
        assert r['selection']==sha(ROOT/'identity_decision.json')
    parts=[];raw={};checks={}
    for sid,name in enumerate(cat['names']):
        if name not in spec['files']:continue
        meta=bars['files'][name];assert cat['raw'][name]['sha']==meta['sha']
        with np.load(body/(name+'.npz')) as f:k,x,c=f['k'],f['x'],f['close']
        assert np.all(k%64==sid) and len(k)==meta['rows'] and k[0]//64==meta['first'] and k[-1]//64==meta['last']
        assert k[0]//64>bound and (np.diff(k)>0).all()
        a=read(stage/(name+'.npz'),spec['files'][name]['checksum'])
        np.testing.assert_array_equal(a['k'],k)
        raw[name]=hashlib.sha256(k.tobytes()+x.tobytes()+c.tobytes()).hexdigest()
        assert c.dtype==np.float64
        path=rawdir/(name+'.csv')
        assert sha(path)==meta['sha']
        z=np.column_stack([x,a['u'][:,:9]]);valid=np.isfinite(c)&(c>0)
        assert z.shape==(len(k),46)
        ids=np.full(len(k),sid if known[sid] else 51,dtype='i8')
        p=output(models,z,valid,ids);n=min(3071,len(k));ref=output(models,z[:n],valid[:n],ids[:n])
        if not known[sid]:
            np.testing.assert_array_equal(p[:,1],p[:,2]);np.testing.assert_array_equal(p[:,7],p[:,8])
        ctx[name]=k[-1:]
        np.testing.assert_allclose(p[:n],ref,rtol=1.e-4,atol=1.e-7)
        checks[name]=float(abs(p[:n]-ref).max());parts.append((k,p))
        print(name,len(k),flush=True)
    k,p=map(np.concatenate,zip(*parts));del parts
    order=k.argsort();k=k[order];p=p[order];t=k//64
    assert np.all(np.diff(k)>0)
    if previous is None:
        assert len(k)==11571174 and t[0]==start('2018-01-02T08:59')
        assert raw==get(Path('/tmp/dec16_ampfit_inputs/ready.json'))['source']
    out.mkdir(parents=True,exist_ok=False);manifest={};cutoffs={}
    for mo in np.unique(t.astype('datetime64[m]').astype('datetime64[M]')):
        m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
        cutoffs[m]=cut;assert cut<start(m)
        manifest[m]=save(out/(m+'.npz'),key=k[i:j],a=p[i:j])
    lock(out/'ready.json',dict(script=sha(Path(__file__)),selection=sha(ROOT/'identity_decision.json'),
          evidence=sha(ROOT/'identity_archive.json'),stage=sha(stage/'stage.json'),files=manifest,source=raw,
          rows=len(k),end=int(t[-1]),body=sha(body/'bars.json'),cache=sha(cache/'catalog.json'),cutoffs=cutoffs,
          checks=checks,previous=seam,tail=save(out/'path_context.npz',**ctx)))
    print('ready',len(k))
if __name__=='__main__':prepare(BODY,CACHE,INPUT)






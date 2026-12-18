"""Apply the pre-2017 frozen pair to features derived solely from observed bars."""
from triple_source import *
from signals import verify_cache
from synchronous_dev import read
INPUT=Path('/tmp/dec16_survivalcurve_inputs')
BODY=Path('/tmp/dec15_raw_only')
STAGE=Path('/tmp/dec15_auction_from_bars')
def prepare(body,cache,out,previous=None,stage=STAGE):
    if not __debug__:raise RuntimeError('enable assertions')
    arch=get(ROOT/'triple_archive.json')
    assert arch['code']==sha(ROOT/'triple_source.py') and arch['plan']==sha(MULTI/'plan.json')==PLAN
    assert arch['original']==sha(HC/'multihorizon.py')==CODE and arch['input']==sha(HC/'market_inputs.py')
    v=get(ROOT/'survivalcurve_validation.json')
    assert v['approved']==[416] and v['code']==sha(ROOT/'survivalcurve_dev.py')
    assert all(sha(ROOT/n)==h for n,h in v['modules'].items())
    assert v['report']['2017']['tested']['416']['rule']==['trade',3,3.,'late',0]
    proof=arch['years']['2017'];cut=max(proof['ends'])
    assert cut==24718500 and cut<start('2017-01')
    models={}
    for tag in ['0.0','0.5']:
        net,ck,h=checkpoint(2017,tag)
        assert h==proof['checks'][tag]['weight']
        models[tag]=net,ck
    cat,_=verify_cache(cache);bars=get(body/'bars.json');spec=get(stage/'stage.json')
    assert bars['symbols']==cat['names'] and len(cat['names'])==51
    assert spec['script']==sha(ROOT/'auction_source.py') and spec['archive']==sha(ROOT/'auction_archive.py')
    assert spec['market']==sha(cache/'catalog.json') and spec['body']==sha(body/'bars.json')
    assert spec['archived']==(previous is None)
    assert set(spec['files'])=={s for s,meta in bars['files'].items() if meta['rows']}
    seam=None;bound=start('2018-01')-1
    if previous is None:
        assert sha(stage/'stage.json')==get(ROOT/'auction_alignment.json')['stage']
    else:
        r=get(previous/'ready.json');seam=sha(previous/'ready.json')
        assert r['script']==sha(Path(__file__)) and r['evidence']==sha(ROOT/'triple_archive.json')
        bound=r['end']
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
        z=np.column_stack([x,a['u'][:,:9]]);valid=np.isfinite(c)&(c>0)
        assert z.shape==(len(k),46)
        p=response(models,z,valid);n=min(3071,len(k));ref=response(models,z[:n],valid[:n])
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
    lock(out/'ready.json',dict(script=sha(Path(__file__)),selection=sha(ROOT/'survivalcurve_validation.json'),
          evidence=sha(ROOT/'triple_archive.json'),stage=sha(stage/'stage.json'),files=manifest,source=raw,
          rows=len(k),end=int(t[-1]),body=sha(body/'bars.json'),cache=sha(cache/'catalog.json'),cutoffs=cutoffs,
          checks=checks,previous=seam))
    print('ready',len(k))
if __name__=='__main__':prepare(BODY,CACHE,INPUT)


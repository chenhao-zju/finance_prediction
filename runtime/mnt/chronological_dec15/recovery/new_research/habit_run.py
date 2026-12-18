"""Rebuild same-minute activity using only previous observations at that time of day."""
from sameactivity_source import *
from signals import verify_cache
from synchronous_dev import read
INPUT=Path('/tmp/dec16_habit_inputs')
BODY=Path('/tmp/dec15_raw_only')
STAGE=Path('/tmp/dec15_auction_from_bars')
def prepare(body,cache,out,previous=None,stage=STAGE,rawdir=Path('/mnt/datasets/minDataSum')):
    if not __debug__:raise RuntimeError('enable assertions')
    arch=get(ROOT/'sameactivity_archive.json')
    decision=get(ROOT/'sameactivity_decision.json')
    assert decision['script']==sha(ROOT/'sameactivity_decide.py') and decision['validator']==sha(ROOT/'memoryhalf_review.py')
    assert arch['code']==sha(ROOT/'sameactivity_source.py')
    assert decision['family'] in ('habitplain',) and [decision['family'],decision['choice']] in decision['approved']
    assert decision['source']==sha(ROOT/'pack_history.json') and decision['transform']==sha(ROOT/'sameactivity_effect.py')
    for fam,q in decision['evidence'].items():
        assert q['hash']==sha(ROOT/(fam+'_validation.json'))
        v=get(ROOT/(fam+'_validation.json'));assert v['code']==sha(ROOT/(fam+'_dev.py'))
        assert all(sha(ROOT/n)==h for n,h in v['modules'].items())
    proof=arch['years']['2017'];cut=proof['last'];assert cut==24718500<start('2017-01')
    assert proof['error']==[0.,0.] and proof['weights']==PINS[2017]
    assert decision['rule']==['consistent',3,30.,'full',1]
    nets=models(2017)
    for _,ck,_ in nets:assert ck['audit']['max_train_label_end']==cut
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
    def forward57(z,valid):return predict(nets,z,valid)[:,[0,1,2,4,5]]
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
        assert r['script']==sha(Path(__file__)) and r['evidence']==sha(ROOT/'sameactivity_archive.json')
        bound=r['end']
        ctx=read(previous/'path_context.npz',r['tail'])
        assert r['selection']==sha(ROOT/'sameactivity_decision.json')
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
        frame=pd.read_csv(path,usecols=['Time','Open','High','Low','Close','Volume','Open Interest'])
        tm=pd.to_datetime(frame.Time).dt.floor('min').astype('int64').to_numpy()//60000000000
        left,right=tm.searchsorted([k[0]//64,k[-1]//64+1]);np.testing.assert_array_equal(tm[left:right]*64+sid,k)
        assert np.all(np.diff(tm[:right])>0)
        new=clock_activity.transform(frame.iloc[:right].copy(),session_keys)
        if previous is None:
            refhist=np.load(ARC/'features'/(name+'.npy'),mmap_mode='r')
            np.testing.assert_array_equal(new[:left],refhist)
        n=min(3071,len(k))
        if previous is None or sid%10==0:
            np.testing.assert_array_equal(clock_activity.transform(frame.iloc[:left+n].copy(),session_keys),new[:left+n])
        data=np.column_stack([z,new[left:right]])
        p=forward57(data,valid);ref=forward57(data[:n],valid[:n])
        assert p.shape==(len(k),5) and np.isfinite(p).all()
        ctx[name]=k[-1:]
        np.testing.assert_allclose(p[:n],ref,rtol=1.e-4,atol=1.e-7)
        checks[name]=float(abs(p[:n]-ref).max());parts.append((k,p))
        print(name,len(k),flush=True)
    k,p=map(np.concatenate,zip(*parts));del parts
    order=k.argsort();k=k[order];p=p[order];t=k//64
    assert np.all(np.diff(k)>0)
    if previous is None:
        assert len(k)==11571174 and t[0]==start('2018-01-02T08:59')
        assert raw==get(Path('/tmp/dec16_identity_inputs/ready.json'))['source']
    out.mkdir(parents=True,exist_ok=False);manifest={};cutoffs={}
    for mo in np.unique(t.astype('datetime64[m]').astype('datetime64[M]')):
        m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
        cutoffs[m]=cut;assert cut<start(m)
        manifest[m]=save(out/(m+'.npz'),key=k[i:j],a=p[i:j])
    lock(out/'ready.json',dict(script=sha(Path(__file__)),selection=sha(ROOT/'sameactivity_decision.json'),
          evidence=sha(ROOT/'sameactivity_archive.json'),stage=sha(stage/'stage.json'),files=manifest,source=raw,
          rows=len(k),end=int(t[-1]),body=sha(body/'bars.json'),cache=sha(cache/'catalog.json'),cutoffs=cutoffs,
          checks=checks,previous=seam,tail=save(out/'path_context.npz',**ctx)))
    print('ready',len(k))
if __name__=='__main__':prepare(BODY,CACHE,INPUT)








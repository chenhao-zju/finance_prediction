"""Historical full-sample checks of the three saved stages of a frozen neural model."""
from memory_source import *
from parity_source import FLIP
from lagged_archive import context,lag
from itertools import product
SRC=Path('/mnt/codes/futures_expanded2017_v1')
STORE=Path('/tmp/dec16_trajectory_history')
def nets(year):
    assert 2016<=year<=2021
    historical=year<2018
    tag=('futures_context_ablation_v1/y'+str(year) if historical else
         'futures_expanded2017_v1' if year==2018 else 'futures_annual_expanded_v1/y'+str(year))
    src=Path('/mnt/models')/tag;log=Path('/mnt/logs')/tag
    env=log.parent if year!=2018 else log
    runner='run_context_ablation.py' if historical else 'run_expanded_fixed_launched.py' if year==2018 else 'run_annual.py'
    assert get(env/'environment.json')['source_sha256']==sha(SRC/runner)
    if year>=2019:assert get(env/'environment.json')['engine_sha256']==sha(SRC/'run_expanded.py')
    models=[];checks={};report={}
    for kind,n in [('base',37),('peer_delay1',46)]:
        cutoff=str(year)+'-01-01'
        path=log/('data_audit.json' if historical else kind+'_training_audit.json')
        a=get(path)
        if historical:
            assert a['cutoff']==cutoff and a['validation_stop']==str(year+1)+'-01-01'
            count,end,keys=a['train_rows'],a['max_train_label_end'],a['train_key_sha256']
        else:
            assert a['training_label_end_before']==cutoff and a['kind']==kind and a['features']==n and a['symbol_count']==51
            count,end,keys=a['rows'],a['max_label_end'],a['row_keys_sha256']
        assert end<start(cutoff) and len(keys)==64
        if report:assert (count,end,keys)==(report['rows'],report['last'],report['keys'])
        report=dict(rows=count,last=end,keys=keys)
        for ep,seed in product([12,24,48],[17,29]):
            name=kind+'_s%d_e%d'%(seed,ep);f=src/(name+'.pt')
            ck=torch.load(f,map_location='cpu')
            assert ck['kind']==kind and ck['seed']==seed and len(ck['history'])==ep
            if historical:
                assert sha(f)==get(log/(name+'.json'))['checkpoint_sha256']
                assert ck['audit']==a and ck['year']==year
                np.testing.assert_array_equal(ck['feature_indices'],np.arange(n))
            else:
                assert ck['epoch']==ep and ck['plan']==get(log/'plan.json')
                assert ck['plan']['train_start']=='2013-01-01' and ck['plan']['train_end']==cutoff
                assert ck['plan']['epochs']==[12,24,48] and ck['plan']['seeds']==[17,29]
            sc=ck['scaler'];net=archived.Net(n,128,2,False)
            net.load_state_dict(ck['state']);net.eval().requires_grad_(False)
            assert all(torch.isfinite(t).all() for t in net.parameters())
            assert np.isfinite(sc['mean'][:n]).all() and np.all(sc['std'][:n]>0)
            checks[name]=dict(sha=sha(f),training=sha(path),features=n,seed=seed,epoch=ep,mean=digest(sc['mean'][:n]),std=digest(sc['std'][:n]))
            models.append((net.cuda(),sc['mean'][:n],sc['std'][:n],n))
    return models,dict(report,weights=checks,code=sha(SRC/runner)),src
@torch.no_grad()
def infer(models,x,valid):
    signals=np.empty((len(x),24),'f4')
    for i in range(0,len(x),16384):
        stop=min(i+16384,len(x));buf=x[i:stop].copy()
        for mirror in [False,True]:
            if mirror:buf[:,FLIP+[37,40,43]]*=-1
            for j,(net,mu,sd,n) in enumerate(models):
                z=archived.normalize(buf[:,:n],mu,sd)
                p=net(torch.as_tensor(z,device='cuda'),None)
                signals[i:stop,12*int(mirror)+j]=p.cpu().numpy()/1000.
    signals[~valid]=0
    assert np.isfinite(signals).all()
    return signals
def run():
    assert __debug__
    prior=get(ROOT/'forest_archive.json');proof={};files={}
    assert prior['code']==sha(ROOT/'forest_source.py') and prior['context']==sha(ROOT/'lagged_archive.py')
    known=get(ROOT/'memory_archive.json')
    assert known['train']==sha(PROJECT/'train.py') and known['transform']==sha(PROJECT/'prepare.py')
    cat=get(CACHE/'catalog.json')
    for year in [2016,2017]:
        models,card,src=nets(year)
        old=prior['years'][str(year)]
        assert all(card[n]==old[n] for n in ['rows','last','keys'])
        lo=str(year)+'-01-01';hi=str(year+1)+'-01-01'
        print('audited',year,card['last'],card['rows'],len(models),flush=True)
        d=archived.load_partition(lo,hi)
        assert cat['names']==d['symbols']
        for name in cat['names']:
            assert get(archived.CACHE/name/'meta.json')['source_sha256']==cat['raw'][name]['sha']
        k=d['t']*64+d['sid'];o=k.argsort();k=k[o];x=d['x'][o];valid=d['close_valid'][o]
        assert k[0]//64>=start(lo) and k[-1]//64<start(hi) and len(k)==old['count']
        z=np.column_stack((x,lag(k,context(k,x[:,[0,2,5]]))))
        val=infer(models,z,valid);errors={}
        for j,name in enumerate(card['weights']):
            f=src/(name+'_validation.npy');ref=np.load(f,mmap_mode='r')[o]
            err=float(abs(val[:,j]-ref).max())
            print('reproduced',name,err,flush=True)
            np.testing.assert_allclose(val[:,j],ref,rtol=3.e-4,atol=1.e-7)
            errors[name]=dict(reference=sha(f),max_abs=err)
        mid=k.searchsorted(k[len(k)//2]//64*64)
        z0=lag(k[:mid],context(k[:mid],x[:mid,[0,2,5]]))
        np.testing.assert_array_equal(z0,z[:mid,37:])
        audit=infer(models,z[mid-12345:mid],valid[mid-12345:mid])
        np.testing.assert_allclose(audit,val[mid-12345:mid],rtol=3.e-4,atol=1.e-7)
        proof[str(year)]=dict(card,errors=errors,split=float(abs(audit-val[mid-12345:mid]).max()))
        STORE.mkdir(exist_ok=True)
        for mo in np.arange(np.datetime64(lo[:7]),np.datetime64(hi[:7])):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
            f=STORE/(m+'.npz')
            if not f.exists():save(f,k=k[i:j],signal=val[i:j])
            with np.load(f) as a:
                np.testing.assert_array_equal(a['k'],k[i:j]);np.testing.assert_array_equal(a['signal'],val[i:j])
            files[m]=sha(f)
    lock(ROOT/'trajectory_archive.json',dict(code=sha(Path(__file__)),years=proof,files=files,prior=sha(ROOT/'forest_archive.json'),transform=sha(ROOT/'parity_source.py')))
    print('done',len(files),flush=True)
if __name__=='__main__':run()

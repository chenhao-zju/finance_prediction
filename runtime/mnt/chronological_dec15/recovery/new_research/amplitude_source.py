"""Scale only price distances before the frozen scalers. Only 2016 and 2017 are opened."""
from trajectory_source import *
import trajectory_source as prior
HOLD=Path('/tmp/dec16_amplitude_history')
COLUMNS=list(range(17))+[37,38,40,41,43,44]
FACTORS=[.5,2.]
def scaled(models,z,ok,factor):
    assert factor>0 and z.shape[1]==46
    z=z.copy()
    z[:,COLUMNS]*=factor
    return prior.infer(models,z,ok)
def run():
    assert __debug__
    h=get(ROOT/'trajectory_archive.json')
    assert h['code']==sha(ROOT/'trajectory_source.py') and h['transform']==sha(ROOT/'parity_source.py')
    assert h['prior']==sha(ROOT/'forest_archive.json')
    known=get(ROOT/'memory_archive.json')
    assert known['train']==sha(PROJECT/'train.py') and known['transform']==sha(PROJECT/'prepare.py')
    cat=get(CACHE/'catalog.json')
    HOLD.mkdir(exist_ok=True);files={};proof={}
    for year in [2016,2017]:
        models,card,src=nets(year)
        assert all(card[t]==h['years'][str(year)][t] for t in card)
        lo=str(year)+'-01-01';hi=str(year+1)+'-01-01'
        d=archived.load_partition(lo,hi)
        assert cat['names']==d['symbols']
        for name in cat['names']:
            meta=get(archived.CACHE/name/'meta.json')
            assert meta['source_sha256']==cat['raw'][name]['sha']
            assert meta['features'][16:19]==['bar_range','bar_location','log_volume']
        k=d['t']*64+d['sid'];o=k.argsort();k=k[o];x=d['x'][o];valid=d['close_valid'][o];del d
        assert k[0]//64>=start(lo) and k[-1]//64<start(hi) and (np.diff(k)>0).all()
        z=np.column_stack((x,lag(k,context(k,x[:,[0,2,5]]))))
        print('frozen',year,len(models),len(k),card['last'])
        check=scaled(models,z,valid,1.)
        ix=k.searchsorted(k[len(k)//2]//64*64)
        ctx=lag(k[:ix],context(k[:ix],x[:ix,[0,2,5]]))
        np.testing.assert_array_equal(ctx,z[:ix,37:])
        counter=[];errors=[]
        for f in FACTORS:
            y=scaled(models,z,valid,f)
            audit=scaled(models,z[ix-12345:ix],valid[ix-12345:ix],f)
            np.testing.assert_allclose(audit,y[ix-12345:ix],rtol=3.e-4,atol=1.e-7)
            errors.append(float(abs(audit-y[ix-12345:ix]).max()))
            counter.append(y)
            print('scaled',year,f,errors[-1])
        maxdiff=0.
        for mo in np.arange(np.datetime64(lo[:7]),np.datetime64(hi[:7])):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
            prev=prior.STORE/(m+'.npz');assert sha(prev)==h['files'][m]
            with np.load(prev) as a:
                np.testing.assert_array_equal(a['k'],k[i:j])
                np.testing.assert_allclose(check[i:j],a['signal'],rtol=3.e-4,atol=1.e-7)
                maxdiff=max(maxdiff,float(abs(check[i:j]-a['signal']).max()))
            val=np.column_stack([y[i:j] for y in counter])
            f=HOLD/(m+'.npz')
            if not f.exists():save(f,k=k[i:j],signal=val)
            with np.load(f) as a:
                np.testing.assert_array_equal(a['k'],k[i:j]);np.testing.assert_array_equal(a['signal'],val)
            files[m]=sha(f)
        proof[str(year)]=dict(card,split=errors,original_max_abs=maxdiff,count=len(k))
        del counter,check,z,x,y,ctx,models
    assert len(files)==24 and sum(t['count'] for t in proof.values())==6214577
    lock(ROOT/'amplitude_archive.json',dict(code=sha(Path(__file__)),years=proof,files=files,prior=sha(ROOT/'trajectory_archive.json'),columns=COLUMNS,factors=FACTORS))
    print('done',len(files))
if __name__=='__main__':run()


"""Extract time-sequence responses to observed and sign-inverted directional inputs.
No parameter updates; the only validation files read here end before 2018."""
from memory_source import *
RECORD=Path('/tmp/dec15_parity_history')
FLIP=list(range(8))+[12,13,14,15,17,25,26]
@torch.no_grad()
def embed(net,x,left,valid):
    mlp,gru=net['net'];out=[];ref=[]
    assert x.shape==(len(left),37)
    raw=x.copy();raw[:,FLIP]*=-1
    v=[torch.as_tensor(archived.normalize(d,net['mean'],net['std']),device='cuda') for d in (x,raw)]
    offsets=torch.arange(31,-1,-1,device='cuda')
    for i in range(0,len(x),4096):
        j=min(i+4096,len(x));ix=torch.arange(i,j,device='cuda')[:,None]-offsets
        pad=ix<torch.as_tensor(left[i:j],device='cuda')[:,None]
        h=[]
        for buf in v:
            w=buf[ix.clamp(min=0)];w[pad]=0
            full=gru.gru(w)[1][-1]
            w[:,:-1]=0.
            local=gru.gru(w)[1][-1]
            h.append((full,local))
        a,b=h[0];c,d=h[1]
        ref.append(gru.head(a)[:,0].cpu().numpy()/1000)
        z=(a-c)*.5;local=(b-d)*.5
        # Current-only response, 32-step response, difference and even component.
        out.append(torch.cat((local,z,z-local,(a+c)*.5),1).cpu().numpy())
    rep=np.concatenate(out);rep[~valid]=0
    p=np.concatenate(ref);p[~valid]=0
    assert np.isfinite(rep).all()
    return rep,p
def execute_parity():
    a=get(ROOT/'memory_archive.json');assert a['code']==sha(ROOT/'memory_source.py')
    RECORD.mkdir(exist_ok=True);files={};errors={}
    for year in (2016,2017):
        model=models(year);info=a['years'][str(year)]
        assert all(info[n]==v for n,v in model['proof'].items())
        lo=str(year)+'-01-01';hi=str(year+1)+'-01-01'
        d=archived.load_partition(lo,hi);t=d['t'];sid=d['sid'];k=t*64+sid
        av=model['audit'];assert t.max()<start('2018-01')
        assert all(digest(d[v])==h for v,h in av['validation_order'].items())
        fields=get(archived.CACHE/'A/meta.json')['features']
        assert [j for j,v in enumerate(fields) if v.startswith(('ret_','price_deviation_','signed_volume_')) or v in ['bar_location','bar_oc']]==FLIP
        left=segments(t,sid);x,p=embed(model,d['x'],left,d['close_valid'])
        baseline=np.load(model['source']/'gru32_validation.npy')
        assert digest(baseline)==info['errors'][1]['digest']
        errors[str(year)]=float(np.max(abs(baseline-p)));assert errors[str(year)]<1.e-7
        order=k.argsort();k=k[order]
        assert np.all(np.diff(k)>0)
        for mo in np.arange(np.datetime64(lo,'M'),np.datetime64(hi,'M')):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
            file=RECORD/(m+'.npz')
            if file.exists():
                b=restore(file);np.testing.assert_array_equal(b['x'],x[order[i:j]]);np.testing.assert_array_equal(b['k'],k[i:j]);files[m]=sha(file)
            else:files[m]=save(file,k=k[i:j],x=x[order[i:j]])
            print('development',m,j-i,flush=True)
        del x,d
    lock(ROOT/'parity_archive.json',dict(code=sha(Path(__file__)),original=sha(ROOT/'memory_archive.json'),columns=FLIP,files=files,errors=errors))
if __name__=='__main__':execute_parity()


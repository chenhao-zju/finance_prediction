"""The dated parent and both new copies have no online weight updates."""
from bridgegru_train import *
from steadygru_embed import features
PARENT=Path('/tmp/dec17_steadygru')
PIN='eab797a6b73322d01e8cbe549bb7af8e596161e345c6854ac99913c749fb7067'
def restore():
    spec=get(D/'policy.json');q=get(D/'trained.json')
    assert spec['code']==code() and sha(D/'policy.json')==q['plan']==PIN
    assert sha(D/'inputs.json')==q['inputs'] and q['last']==get(D/'inputs.json')['last']<start('2016')
    net=models(2016);nets=[net['net'][1]]
    assert net['proof']['weights']==get(D/'inputs.json')['archived']['weights']
    for e in (2,8):
        f=D/('network%d.pt'%e);assert sha(f)==q['weights'][f.name] and f.stat().st_mode&0o222==0
        a=torch.load(f,map_location='cpu')
        assert a['pin']==PIN and a['inputs']==q['inputs'] and a['epoch']==e and a['history']==q['epochs'][:e]
        model=Fork();model.load_state_dict(a['state']);model.eval().requires_grad_(False)
        nets.append(model.cuda())
    return net,nets
@torch.no_grad()
def encode(net,nets,x,left,valid):
    a,b=[torch.as_tensor(v,device='cuda') for v in mirror(x,net)]
    lag=torch.arange(31,-1,-1,device='cuda')
    R=np.empty((len(x),9),'f4')
    for l in range(0,len(x),4096):
        r=min(len(x),l+4096)
        ix=torch.arange(l,r,device='cuda')[:,None]-lag
        pad=ix<torch.as_tensor(left[l:r],device='cuda')[:,None]
        seq=torch.cat((a[ix.clamp(min=0)],b[ix.clamp(min=0)]))
        seq[pad.repeat(2,1)]=0.
        out=[]
        for model in nets:
            direct,reflected=model(seq).reshape(2,r-l,-1)
            out.append(.5*(direct-reflected))
        R[l:r]=torch.cat(out,dim=1).cpu().numpy()
    R[:,0]/=1000.;R[:,1:]*=scale(x)[:,None];R[~valid]=0.
    assert np.isfinite(R).all()
    return R
def independent(net,nets,x,left,valid,response):
    ids=np.unique(np.r_[np.linspace(0,len(x)-1,512).astype(int),np.flatnonzero(np.arange(len(x))==left)[::101]])
    idx=ids[:,None]+np.arange(-31,1);pad=idx<left[ids,None]
    seq=x[idx.clip(0)].copy()
    def nonlinear(model,L):
        p={n:q.detach().cpu().numpy().astype(float) for n,q in model.state_dict().items()}
        h=np.zeros((len(L),64))
        for i in range(32):
            r=L[:,i]@p['gru.weight_ih_l0'].T+p['gru.bias_ih_l0']
            u=h@p['gru.weight_hh_l0'].T+p['gru.bias_hh_l0']
            a,b=np.split(1./(1+np.exp(-r[:,:128]-u[:,:128])),2,axis=1)
            h=h*b+(1-b)*np.tanh(r[:,128:]+a*u[:,128:])
        z=h@p['head.0.weight'].T+p['head.0.bias']
        return (z/(1.+np.exp(-z)))@p['head.2.weight'].T+p['head.2.bias']
    refs=[]
    for mirror_sign in [False,True]:
        if mirror_sign:seq[:,:,FLIP]*=-1
        L=archived.normalize(seq,net['mean'],net['std']);L[pad]=0.
        refs.append(np.column_stack([nonlinear(model,L.astype(float)) for model in nets]))
    out=.5*(refs[0]-refs[1]);out[:,0]/=1000.;out[:,1:]*=scale(x[ids])[:,None];out[~valid[ids]]=0.
    err=np.max(abs(out-response[ids]),axis=0)
    assert err.max()<1.e-7,err
    return dict(rows=len(ids),keys=hx(ids),errors=err.tolist())
def year_features(net,nets,year,seal):
    # The archived validation-order description is used for checking keys only.
    audit=net['audit'] if year==2016 else get(Path('/mnt/logs/futures_sequence_v4/input_provenance.json'))
    t,s,x,v,ev=features(year,dict(audit=audit))
    k=t*64+s;ix=k.argsort();f=PARENT/('encoder%d.json'%year)
    assert sha(f)==seal['encoders'][str(year)] and get(f)['inputs']==ev and get(f)['keys']==hx(k[ix])
    left=segments(t,s);response=encode(net,nets,x,left,v);test=[]
    for j in [len(t)//4,len(t)//2,3*len(t)//4]:
        l=j-160;r=j+93
        raw=x[l:r].copy();raw[j-l:]=raw[j-l:][::-1]
        B=encode(net,nets,raw,(left[l:r]-l).clip(0),v[l:r])[40:j-l]
        C=encode(net,nets,raw[:j-l],(left[l:j]-l).clip(0),v[l:j])[40:]
        err=max(float(np.max(abs(B-C))),float(np.max(abs(B-response[l+40:j]))));assert err<2.e-8
        test.append(err)
    z=response[ix];assert (np.diff(k[ix])>0).all()
    h=record(D/('features%d.json'%year),dict(year=year,source=sha(f),keys=hx(k[ix]),responses=hx(z),prefix=test,independent=independent(net,nets,x,left,v,response),rows=len(t),models=sha(D/'trained.json')))
    return k[ix],z,h


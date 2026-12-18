"""Incremental test of variation between fixed historical training spans. No fitting of the networks."""
from sensitivities_dev import rawdev,BATCH
from speed_fit import *
from responses import Net
SPANDIR=Path('/tmp/dec15_span')
GROUPS=['short','difference','states','saturation']
CHOICES=list(product(GROUPS,[0,3],[.03,.3,3.,30.]))
def load_models(year):
    assert year in (2016,2017)
    models=[];evidence={}
    for h,seed in product([24,36],[17,29]):
        tag='futures_recent_windows_v1/window%d/y%d'%(h,year)
        name='base_s%d_e12'%seed;root=Path('/mnt/logs')/tag
        path=Path('/mnt/models')/tag/(name+'.pt')
        a=get(root/'data_audit.json');b=get(root/'window_inputs.json');rec=get(root/(name+'.json'))
        assert sha(path)==rec['checkpoint_sha256']
        assert a['cutoff']==b['train_end']==str(year)+'-01-01' and b['train_start']==str(year-h//12)+'-01-01'
        assert a['train_rows']==b['rows'] and a['train_key_sha256']==b['key_sha256']
        assert a['max_train_label_end']==b['max_label_end']<start(a['cutoff'])
        v=torch.load(path,map_location='cpu')
        assert v['audit']==a and v['seed']==seed and v['kind']=='base'
        np.testing.assert_array_equal(v['feature_indices'],np.arange(37))
        net=Net();net.load_state_dict(v['state']);net.cuda().eval().requires_grad_(False)
        models.append((net,v['scaler']))
        evidence[str(path)]=dict(sha=sha(path),audit=sha(root/'data_audit.json'),window=sha(root/'window_inputs.json'),
           last=b['max_label_end'],keys=b['key_sha256'],rows=b['rows'])
    return models,evidence
@torch.no_grad()
def read(models,x):
    result=[]
    for net,sc in models:
        z=np.nan_to_num((x-sc['mean'][:37])/sc['std'][:37],nan=0,posinf=8,neginf=-8).clip(-8,8).astype('f4')
        p=np.concatenate([(net.layers(torch.as_tensor(z[j:j+16384],device='cuda'))/1000).cpu().numpy() for j in range(0,len(z),16384)])
        result.append(p[:,0])
    return np.column_stack(result)
def features(z,v,ref):
    a,b,c,d=v.T;short=(a+b)/2;longer=(c+d)/2
    changes=np.column_stack((short-ref,longer-ref,short-longer,(a-b)/2,(c-d)/2))
    r=z['micro'][:,11].clip(.00012,.003);u=z['lq']
    gates=[u[:,15]>0,u[:,20]>.95,z['h'][:,22]<30,np.tanh(u[:,18]),np.sign(ref*(short-longer)),np.tanh(np.abs(ref)/r)]
    mat=np.column_stack((short,longer,changes,*[changes*q[:,None] for q in gates],
       r[:,None]*np.tanh(changes/r[:,None]),.001*np.tanh(changes/.001))).astype('f4')
    assert mat.shape==(len(v),47) and np.isfinite(mat).all()
    return mat
def slopes(hist,m):
    assert len(hist)>=2 and all(x['m']<m and x['last']<start(m) for x in hist)
    w=np.zeros((47,len(CHOICES)));g={n:sum(t['gram'] for t in hist[-n:]) for n in (0,3)}
    for j,(family,h,r) in enumerate(CHOICES):
        idx=[range(2),range(2,7),range(2,37),range(37,47)][GROUPS.index(family)]
        ix=list(idx)+[47,48]
        w[idx,j]=fit(g[h][np.ix_(ix,ix)],r,1)
    return w
def run():
    SPANDIR.mkdir();K,X=rawdev();assert K[-1]//64<start('2018-01')
    _,prior=load_models(2016);models,evidence=load_models(2017)
    known=get(ROOT/'speed_increment.json');hist=[];files={};folds={};sums=[]
    for mo in np.arange(np.datetime64('2017-01'),np.datetime64('2018-01')):
        m=str(mo);z=data(CACHE,DEPOT,m);k=z['k']
        left,right=K.searchsorted([start(m)*64,start(str(mo+1))*64]);np.testing.assert_array_equal(k,K[left:right])
        key,net,cut=network(FROZEN,CACHE,m)
        f=retrieve(BATCH/(m+'.npz'),known['folds'][m]);p=f['p'][:,4].astype('f4')
        np.testing.assert_array_equal(f['key'],k);np.testing.assert_array_equal(key,k)
        assert max([cut]+[t['last'] for t in evidence.values()])<start(m)
        v=read(models,X[left:right]);np.testing.assert_allclose(v[:1789],read(models,X[left:left+1789]),atol=3e-9,rtol=3e-5)
        x=features(z,v,net[:,0])
        if len(hist)>=2:
            w=slopes(hist,m);a=np.column_stack((p,p[:,None]+x.astype(float)@w)).astype('f4')
            folds[m]=save(SPANDIR/(m+'-issue.npz'),w=w,digest=hashlib.sha256(a.tobytes()).hexdigest())
        y,ok,last=mature(k,z['c'],start(str(mo+1)))
        if len(hist)>=2:
            mat=np.column_stack((a,y)).astype(float);u=z['lq']
            sums.append(np.stack([mat[q].T@mat[q] for q in (ok,ok&(u[:,15]>0),ok&(u[:,20]>.95))]))
        rec=dict(m=m,last=last,gram=products(x,y,p,ok));hist.append(rec);files[m]=save(SPANDIR/(m+'.npz'),**rec)
        print(m,len(k),flush=True)
    s=np.array([[cosine(g) for g in sum(seg)] for seg in (sums[:5],sums[5:],sums)])
    np.testing.assert_allclose(s[:,:,0],np.array(get(ROOT/'dislocation_validation.json')['scores'])[:,:,0],atol=1.e-10)
    diff=s[:,:,1:]-s[:,:,:1];passed=np.flatnonzero((diff>0).all((0,1))).tolist()
    chosen=[]
    for label in GROUPS:
        idx=[j for j in passed if CHOICES[j][0]==label]
        if idx:chosen.append(max(idx,key=lambda j:float(diff[:2,:,j].min())))
    lock(ROOT/'span_validation.json',dict(code=sha(Path(__file__)),models=evidence,earlier=prior,
         scores=s.tolist(),grid=CHOICES,eligible=passed,selected=chosen,files=files,folds=folds))
    print('eligible',len(passed),[CHOICES[j] for j in chosen],flush=True)
if __name__=='__main__':run()

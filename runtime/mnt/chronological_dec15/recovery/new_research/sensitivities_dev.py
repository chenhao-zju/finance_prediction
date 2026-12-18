"""Frozen input sensitivities. No neural-network parameter gradients, no optimizer or training."""
from speed_fit import *
from speed_pair import BATCH
from responses import restore_net,GROUPS
TANGENT=Path('/tmp/dec15_frozen_tangents')
FAM=['attribution','local','curvature','group','complete']
GRID=list(product(FAM,[0,3],[.03,.3,3.,30.]))
def rawdev():
    cat,_=verify_cache(CACHE);parts=[]
    for i,name in enumerate(cat['names']):
        src=Path('/mnt/datasets/futures_cache')/name
        assert get(src/'meta.json')['source_sha256']==cat['raw'][name]['sha']
        t=np.load(src/'t.npy',mmap_mode='r');lo,hi=t.searchsorted([start('2017-01'),start('2018-01')])
        x=np.load(src/'x.npy',mmap_mode='r')[lo:hi].copy()
        parts.append((t[lo:hi]*64+i,x))
    k,x=map(np.concatenate,zip(*parts));ix=k.argsort()
    return k[ix],x[ix]
def hidden(m,x):
    source=[];blocks=[]
    for seed in [17,29]:
        net,sc,info=restore_net(m,seed);source.append(info)
        net.requires_grad_(False);assert not net.training
        z=np.nan_to_num((x-sc['mean'][:37])/sc['std'][:37],nan=0,posinf=8,neginf=-8).clip(-8,8).astype('f4')
        pieces=[]
        for j in range(0,len(z),16384):
            a=torch.as_tensor(z[j:j+16384],device='cuda')
            def gradient(t):
                u=(a*t).requires_grad_(True)
                q=net.layers(u)
                return q.detach(),torch.autograd.grad(q.sum(),u,create_graph=False)[0]*a
            p,end=gradient(1.)
            path=torch.stack([gradient(t)[1] for t in [.125,.375,.625,.875]]).mean(0)
            bend=end-path
            agg=torch.stack([b[:,g].sum(1) for b in (path,end,bend) for g in GROUPS],dim=1)
            pieces.append((torch.cat([p,path,end,bend,agg],dim=1)/1000).cpu().numpy())
        assert all(v.grad is None for v in net.parameters())
        blocks.append(np.concatenate(pieces))
    a=(blocks[0]+blocks[1])*.5
    assert a.shape==(len(x),127) and np.isfinite(a).all()
    return a,source
def plan(book,m):
    assert len(book)>=2 and all(s['m']<m and s['last']<start(m) for s in book)
    totals={n:sum(v['gram'] for v in book[-n:]) for n in [0,3]}
    W=np.zeros((126,len(GRID)))
    for j,(fam,n,r) in enumerate(GRID):
        keep=[range(37),range(37,74),range(74,111),range(111,126),range(74)][FAM.index(fam)]
        ii=list(keep)+[126,127]
        W[keep,j]=fit(totals[n][np.ix_(ii,ii)],r,1)
    return W
def run():
    TANGENT.mkdir();K,X=rawdev();assert K[-1]//64<start('2018-01')
    src=get(ROOT/'speed_increment.json');files={};issued={};historic=[];fold=[];prefix=0
    for mo in np.arange(np.datetime64('2017-01'),np.datetime64('2018-01')):
        m=str(mo);z=data(CACHE,DEPOT,m);k=z['k'];i,j=K.searchsorted([start(m)*64,start(str(mo+1))*64])
        np.testing.assert_array_equal(k,K[i:j])
        key,p,limit=network(FROZEN,CACHE,m);np.testing.assert_array_equal(key,k);assert limit<start(m)
        b=retrieve(BATCH/(m+'.npz'),src['folds'][m]);np.testing.assert_array_equal(k,b['key'])
        a,info=hidden(m,X[i:j])
        np.testing.assert_allclose(a[:,0],p[:,0],rtol=3.e-5,atol=3e-9)
        np.testing.assert_allclose(hidden(m,X[i:i+2111])[0],a[:2111],rtol=3.e-5,atol=3e-9)
        prefix+=2111
        x=a[:,1:];base=b['p'][:,4].astype('f4')
        if len(historic)>=2:
            w=plan(historic,m);pred=np.column_stack((base,base[:,None]+x.astype(float)@w)).astype('f4')
            issued[m]=dict(models=info,lock=save(TANGENT/(m+'-issue.npz'),w=w,digest=hashlib.sha256(pred.tobytes()).hexdigest()))
        y,ok,last=mature(k,z['c'],start(str(mo+1)))
        if len(historic)>=2:
            v=np.column_stack((pred,y)).astype(float);u=z['lq']
            fold.append(np.stack([v[s].T@v[s] for s in (ok,ok&(u[:,15]>0),ok&(u[:,20]>.95))]))
        rec=dict(m=m,last=last,gram=products(x,y,base,ok));historic.append(rec)
        files[m]=save(TANGENT/(m+'.npz'),**rec)
        print(m,len(k),flush=True)
    s=np.array([[cosine(g) for g in sum(part)] for part in (fold[:5],fold[5:],fold)])
    np.testing.assert_allclose(s[:,:,0],np.array(get(ROOT/'dislocation_validation.json')['scores'])[:,:,0],atol=1.e-10)
    delta=s[:,:,1:]-s[:,:,:1];passed=np.flatnonzero((delta>0).all((0,1))).tolist()
    chosen=[]
    for fam in FAM:
        js=[j for j in passed if GRID[j][0]==fam]
        if js:chosen.append(max(js,key=lambda j:float(delta[:2,:,j].min())))
    lock(ROOT/'sensitivities_validation.json',dict(code=sha(Path(__file__)),inputs=sha(ROOT/'speed_increment.json'),
         files=files,issued=issued,grid=GRID,eligible=passed,selected=chosen,scores=s.tolist(),prefix=prefix))
    print('eligible',len(passed),[GRID[j] for j in chosen],flush=True)
if __name__=='__main__':run()

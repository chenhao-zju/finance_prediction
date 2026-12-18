"""Strict history-only selection and ridge, separated from scoring and deployment."""
from speed_graph import *
from scipy.optimize import minimize
SPLITS={'single':[0],'own':list(range(9)),'concurrent':list(range(144)),
        'lagged':list(range(9))+list(range(144,279)),'linear':list(range(279)),
        'regime':list(range(144))+list(range(279,639)),'full':list(range(639))}
PEN=[.01,.1,1.,10.]
TESTS=[('single',0,0.)]+list(product(list(SPLITS)[1:],[0,6],PEN))
def retrieve(path,digest):
    assert sha(path)==digest
    return restore(path)
def open_history():
    info=get(GROOT/'ready.json')
    assert info['code']==sha(ROOT/'speed_graph.py') and info['raw']==sha(DEPOT/'manifest.json')
    assert info['nets']==sha(FROZEN/'manifest.json') and info['market']==sha(CACHE/'catalog.json')
    stats=[retrieve(GROOT/(m+'.npz'),h) for m,h in info['graphs'].items()]
    book=[retrieve(GROOT/(m+'-inputs.npz'),h) for m,h in info['files'].items()]
    assert len(stats)==36 and len(book)==24 and stats[-1]['m']==book[-1]['m']=='2017-12'
    return stats,book
def issue_weights(book,m):
    assert book and all(t['m']<m and t['latest']<start(m) for t in book)
    sums={w:sum(b['gram'] for b in book[-w:]) for w in [0,6]}
    W=np.zeros((639,len(TESTS)),float);W[0,0]=1.
    for j,(name,w,r) in enumerate(TESTS[1:],1):
        ix=SPLITS[name];ids=ix+[639,640]
        W[ix,j]=fit(sums[w][np.ix_(ids,ids)],r,0)
    assert np.isfinite(W).all()
    return W
def simplex(g,prior,penalty):
    # Fit on out-of-fold predictions, regularizing the allocation toward a fixed prior.
    n=len(prior);unit=max(g.diagonal()[:n].mean(),1.e-16)
    a=g[:n,:n]/unit+np.eye(n)*penalty;b=g[:n,n]/unit+prior*penalty
    def loss(w):return .5*w@(a@w)-w@b
    answer=minimize(loss,prior,jac=lambda w:a@w-b,method='SLSQP',bounds=[(0.,1.)]*n,
           constraints={'type':'eq','fun':lambda w:float(w.sum()-1.),'jac':lambda w:np.ones(n)},
           options=dict(ftol=1.e-10,maxiter=400))
    assert answer.success,answer.message
    return answer.x/answer.x.sum()
def meta_gram(gram,W):
    K=np.zeros((len(W)+2,W.shape[1]+1))
    K[:-2,:-1]=W;K[-2,-1]=1
    return K.T@gram@K
def cosine(g):return g[:-1,-1]/np.sqrt(g.diagonal()[:-1].clip(1.e-35)*g[-1,-1])
def validation():
    _,book=open_history();held=[];final=[];choices={}
    for i,row in enumerate(book):
        if i<3:continue
        m=row['m'];W=issue_weights(book[:i],m)
        if m>='2017-01':
            assert len(held)>=9 and max(q['latest'] for q in book[:i])<start(m)
            hist=sum(held);indices={}
            for label in SPLITS:
                members=[j for j,(k,h,r) in enumerate(TESTS) if k==label]
                indices[label]=members[int(cosine(hist)[members].argmax())]
            best=int(cosine(hist).argmax())
            prior=np.ones(len(TESTS))/len(TESTS)
            options=np.column_stack([np.eye(len(TESTS))[:,list(indices.values())+[best]],
                *[simplex(hist,prior,r) for r in [.01,.1,1.]]])
            final.append(meta_gram(row['gram'],W@options))
            choices[m]=dict(picks=indices,best=best,cut=int(max(q['latest'] for q in book[:i])))
        held.append(meta_gram(row['gram'],W))
    assert len(final)==12
    names=list(SPLITS)+['pick','blend01','blend10','blend100']
    totals=cosine(sum(final))
    release=dict(ic=dict(zip(names,totals.tolist())),rows=sum(t['n'] for t in book[12:]),
                 code=sha(Path(__file__)),dev=sha(GROOT/'ready.json'),selection=choices,grid=TESTS)
    lock(ROOT/'speed_validation.json',release);print(release['ic'],flush=True)
if __name__=='__main__':validation()


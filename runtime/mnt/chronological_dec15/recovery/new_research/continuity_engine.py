"""Replay the fixed stack of 24 chronological decisions on historical quotes only.
A module can settle its own completed month into a pending buffer, never into any fitting input.
"""
from tape import *
from synchronous_dev import read,save,restore
from synchronous_core import emit
import habit_live
import memory_source,forest_source,parity_source,trajectory_source
from layers_source import BASE
import importlib
ORDER='synchronous memory forest parity execution lattice fills trajectory persistence markout projected boundary riskwise cashread pairfilter ampfit survivalcurve geogate rangepeer barrevision timinglead identity pack habit'.split()
def chain():
    net=habit_live;modules={}
    for n in reversed(ORDER):
        assert net.__name__==n+'_live'
        modules[n]=net;net=net.upstream
    assert net.__name__=='auction_live'
    return modules
MOD=chain()
def hx(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def evidence(name,m):
    a=get(ROOT/(name+'_archive.json'));assert a['code']==sha(ROOT/(name+'_source.py'))
    folder={'memory':memory_source.DEST,'forest':forest_source.DEST,'parity':parity_source.RECORD,'trajectory':trajectory_source.STORE}[name]
    if name in ('memory','forest'):assert a['years'][m[:4]]['last']<start(m)
    return read(folder/(m+'.npz'),a['files'][m])
def month(m):
    assert '2016-01'<=m<'2018-01'
    a=get(ROOT/'layers_archive.json');assert a['code']==sha(ROOT/'layers_source.py')
    z=read(BASE/(m+'.npz'),a['files'][m]);k=z['k']
    assert (np.diff(k)>0).all() and start(m)<=k[0]//64<=k[-1]//64<start(str(np.datetime64(m)+1))
    return z
def features(name,mod,m,z,stack,book,w):
    k,c,u,age,vol=[z[j] for j in ('k','c','u','age','vol')];p=stack[-1]
    if name=='synchronous':
        return mod.design(k,p,book,m) if book else np.zeros((len(k),64),'f4')
    if name in ('memory','forest','parity','trajectory'):
        a=evidence(name,m);np.testing.assert_array_equal(k,a['k'])
        if name=='trajectory':return mod.design(a['signal'])
        if name=='parity':return a['x'][:,128:192].copy()
        return mod.design(p,u,vol,age,a['x'])
    if name=='execution':
        micro=np.zeros((len(k),12),'f4');micro[:,11]=vol
        return mod.design(k,p,u,age,micro,np.zeros(120) if w is None else w)
    if name in ('lattice','fills'):return mod.design(k,u)
    if name=='persistence':return mod.transform(k,c,u,np.column_stack([stack[i] for i in [0,3,4,6,7,8]]))
    if name in ('markout','projected','boundary','riskwise'):return mod.transform(k,c,p,u)
    if name=='cashread':return mod.transform(k,c,p,np.column_stack([u,mod.dev.network(m,k)]))
    if name in ('pairfilter','rangepeer','timinglead'):return mod.transform(k,c,p,u,book,m)
    env=mod.dev.context(dict(z,p=p),m)
    if name=='ampfit':
        v=env[:,24:].astype(float).reshape(len(k),2,2,6,2).mean(4).mean(2)
        return (v[:,1]-v[:,0]).clip(-.02,.02).astype('f4')
    assert name in ('survivalcurve','geogate','barrevision','identity','pack','habit')
    return mod.dev.design(k,c,p,u,env)[:,mod.INDEX].copy()
def reference(m,z,name):
    if name in ('forest','parity','lattice','fills','trajectory'):
        return z['x'][:,['base','forest','parity','lattice','fills','trajectory'].index(name)]
    if name in ORDER[8:]:
        a=get(ROOT/(name+'_history.json'));src=importlib.import_module(name+'_history')
        assert a['code']==sha(ROOT/(name+'_history.py')) and a['live']==sha(ROOT/(name+'_live.py'))
        q=read(src.TRIAL/(m+'.npz'),a['files'][m]);assert hx(z['k'])==q['keys']
        return q['p']
def fresh():return {n:[] for n in ORDER}
def execute(books,m,z,verify=False):
    k,c,u=[z[t] for t in ['k','c','u']];nxt=str(np.datetime64(m)+1)
    stack=[z['x'][:,0]];pending={};hashes={};counts={};maturity={}
    for name in ORDER:
        mod=MOD[name];book=books[name];p=stack[-1]
        assert len(book)==len(books[ORDER[0]])
        assert all(q['m']<m and q['last']<start(m) for q in book)
        maturity[name]=int(max([q['last'] for q in book],default=-1))
        w=mod.params(book,m) if len(book)>=2 else None
        x=features(name,mod,m,z,stack,book,w)
        assert len(x)==len(k) and np.isfinite(x).all(),name
        if w is None:pred=p
        elif name=='execution':pred=mod.emit(p,x,w)
        elif name in ORDER[11:]:pred=mod.predict(k,p,x,w)
        else:pred=emit(p,x,w)
        assert len(pred)==len(k) and np.isfinite(pred).all()
        if verify:
            r=reference(m,z,name)
            if r is not None:
                err=float(abs(pred-r).max());counts[name]=err
                if err>1.e-8:raise AssertionError((name,m,err,int(np.count_nonzero(pred!=r))))
        hashes[name]=[hx(pred),hx(w) if w is not None else None]
        stack.append(pred)
        # The label is read only for the next month's book. No pending state is ever used below.
        pending[name]=mod.settle(dict(m=m,key=k,close=c,p=p,x=x,u=u,w=np.zeros(120) if w is None else w),nxt)
        assert pending[name]['last']<start(nxt) and pending[name]['m']==m
        del x
    return stack,pending,dict(month=m,proof=hashes,errors=counts,last=maturity,rows=len(k),key=hx(k))
def commit(books,pending):
    assert set(pending)==set(ORDER)
    for name in ORDER:books[name].append(pending[name])
def probe():
    books=fresh()
    for m in ['2016-01','2016-02','2016-03','2016-04']:
        stack,pending,rec=execute(books,m,month(m),True)
        commit(books,pending);print('verified',m,len(rec['errors']),max(rec['errors'].values()))
if __name__=='__main__':probe()

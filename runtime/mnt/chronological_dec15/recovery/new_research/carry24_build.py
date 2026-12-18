"""Rebuild three prior-only calendars without opening a project evaluation month."""
from continuity_engine import *
import sys
RAM=Path('/dev/shm/dec16_carry24')
RUNS={'full':'2016-01','half':'2016-07','reset':'2017-01'}
def pins():
    names=['continuity_engine.py','habit_history.json','layers_archive.json','layers_source.py','carry24_build.py']
    names+=[n+'_live.py' for n in ORDER]
    return {name:sha(ROOT/name) for name in names}
def prior_state(pending):
    return {name+'__'+key:np.asarray(val) for name,state in pending.items() for key,val in state.items()}
def decode(a):
    result=fresh()
    for name in ORDER:
        result[name]={k.split('__',1)[1]:v for k,v in a.items() if k.startswith(name+'__')}
    return result
def run(mode):
    assert __debug__ and mode in RUNS
    assert sha(ROOT/'continuity_engine.py')=='d8ed4c42bdf8994c61114d42c1cfb9950645145c008bee94c302fc4448a3afff'
    assert sha(ROOT/'habit_history.json')=='f3a4ba021611b1f6c550305c02cbe1f62e362bf7660be1051feba2ca681a352e'
    d=RAM/mode;d.mkdir(exist_ok=True,parents=True)
    months=[str(t) for t in np.arange(np.datetime64(RUNS[mode]),np.datetime64('2018-01'))]
    policy=dict(mode=mode,months=months,steps=ORDER,code=pins(),plans={n:list(MOD[n].policy()) for n in ORDER},
         foundation='Archived within-year starting forecasts before synchronous calibration, unchanged. Only the next 24 stages carry state.')
    f=d/'policy.json'
    if not f.exists():lock(f,policy)
    assert get(f)==policy
    prev=sha(f);books=fresh();files={};count=0
    for i,m in enumerate(months):
        paths=[d/(m+suffix) for suffix in ('.json','.npz','-stats.npz')]
        record,pred,stats=paths
        ctrl=mode=='reset' or (mode=='full' and m<'2017-01')
        if not record.exists():
            assert not pred.exists() and not stats.exists()
            z=month(m)
            stack,pending,rec=execute(books,m,z,ctrl)
            assert not ctrl or len(rec['errors'])==21
            assert all(r<start(m) for r in rec['last'].values())
            assert np.isfinite(stack).all()
            v=save(pred,k=z['k'],x=np.column_stack(stack))
            g=save(stats,**prior_state(pending))
            lock(record,dict(rec,prev=prev,output=v,sufficient=g,history=months[:i],control=ctrl))
            del z,stack,pending
        r=get(record)
        assert r['prev']==prev and r['history']==months[:i] and r['month']==m and r['control']==ctrl
        assert sha(pred)==r['output'] and max(r['last'].values())<start(m)
        state=decode(read(stats,r['sufficient']))
        assert all(q['m']==m and q['last']<start(str(np.datetime64(m)+1)) for q in state.values())
        commit(books,state);count+=r['rows'];prev=sha(record);files[m]=prev
        print(mode,m,count,len(r['errors']),max(r['errors'].values(),default=None),flush=True)
    assert pins()==policy['code']
    summary=dict(policy=sha(f),last=prev,rows=count,files=files)
    end=d/'seal.json'
    if not end.exists():lock(end,summary)
    assert summary==get(end);print('complete',mode,sha(end),flush=True)
if __name__=='__main__':run(sys.argv[1])

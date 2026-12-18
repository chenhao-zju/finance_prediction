"""Check incremental value on development only. Do not use a final test score for admission."""
from speed_policy import *
BATCH=Path('/tmp/transmission_paired')
def assemble(z,net,forecasts,sp):
    base=np.column_stack((net,forecasts))
    # Remove common level shifts by differencing the pre-issued rolling forecasts.
    summary=sp[:,1:].reshape(len(sp),6,8).mean(2)
    h=forecasts.reshape(len(sp),2,12,4).mean(2)
    diff=np.column_stack((summary[:,2]-summary[:,1],summary[:,5]-summary[:,4],summary[:,5]-net[:,0],
             summary[:,5]-h[:,1,3],summary[:,1]-h[:,1,0],summary[:,3]-summary[:,0]))
    t=z['k']//64;age=z['h'][:,22];v=z['micro'][:,11].clip(.00012,.003)
    gates=[age<5,age<30,(t%1440<360)|(t%1440>=1080),
           np.sign(summary[:,1]*summary[:,2]),np.sign(h[:,1,3]*summary[:,5]),np.sign(net[:,0]*summary[:,5]),
           np.minimum(abs(h[:,1,0])/v,3),np.minimum(z['lq'][:,0]/v,4)]
    add=np.column_stack((sp[:,1:],*[diff*j[:,None] for j in gates]))
    result=np.column_stack((base,add)).astype('f4')
    assert result.shape[1]==204 and np.isfinite(result).all()
    return result
BLOCKS={'reference':108,'plus':156,'interactions':204}
def ridge(history):
    total=sum(history);w=np.zeros((204,9))
    for i,d in enumerate(BLOCKS.values()):
        ix=[*range(d),204,205]
        for j,r in enumerate([.03,.3,3.]):
            w[:d,3*i+j]=fit(total[np.ix_(ix,ix)],r,0)
    return w
def run():
    BATCH.mkdir(exist_ok=False)
    ready=get(DEV/'ready.json')
    assert ready['script']==sha(ROOT/'horizons.py')
    graphs,book=open_history()
    prog=sha(Path(__file__));ls=[];stats=[];commit={};summary={}
    for i,row in enumerate(book):
        if i<3:continue
        m=row['m'];assert '2016-04'<=m<'2018-01'
        w=issue_weights(book[:i],m)
        g=prepare_graph(graphs[:i+12],m)
        if m>='2017-01':
            assert len(ls)>=9
            mix=ridge(ls)
        f=DEV/(m+'-signal.npz');assert sha(f)==ready['outputs'][m]
        z=data(CACHE,DEPOT,m)
        k,net,cut=network(FROZEN,CACHE,m)
        np.testing.assert_array_equal(k,z['k'])
        raw=design_speed(z,g);design=np.column_stack((net[:,0],raw))
        sp=multiply(design,w).astype('f4')
        with np.load(f) as u:
            np.testing.assert_array_equal(k,u['key']);p=u['p']
        X=assemble(z,net,p,sp)
        if m>='2017-01':
            pred=(X.astype(float)@mix).astype('f4')
            commit[m]=save(BATCH/(m+'.npz'),key=k,p=pred,inner=w,outer=mix)
        y,ok,last=mature(k,z['c'],start(str(np.datetime64(m)+1)))
        ls.append(products(X,y,net[:,0],ok))
        summary[m]=save(BATCH/(m+'-moments.npz'),gram=ls[-1],latest=last,m=m,n=int(ok.sum()))
        if m>='2017-01':
            a=np.column_stack((pred[ok],y[ok])).astype(float)
            stats.append(a.T@a)
        print('paired',m,flush=True)
        del X,raw,design
    assert len(stats)==12 and prog==sha(Path(__file__))
    def result(rows):
        values=cosine(sum(rows)).reshape(3,3)
        return {name:v.tolist() for name,v in zip(BLOCKS,values)}
    scores=dict(first=result(stats[:6]),second=result(stats[6:]),all=result(stats))
    # Fix penalty 0.3, identical for both methods. Require a positive full-period gain,
    # and distinguish designs with improvements in both six-month development segments.
    gains={k:[q[k][1]-q['reference'][1] for q in scores.values()] for k in ['plus','interactions']}
    lock(ROOT/'speed_increment.json',dict(program=prog,folds=commit,inputs=summary,ic=scores,gains=gains,
        eligible=[k for k,ds in gains.items() if min(ds)>0]))
    print(scores,gains)
if __name__=='__main__':run()


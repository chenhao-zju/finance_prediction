"""Validate the identity contrast via direct per-symbol lookup, including all unseen products."""
from identity_effect import *
def direct(k,c,p,u,env,base,rng):
    ix=[];ref=[];delay=[]
    z=u.astype(float);scores=env.astype(float);q=p.astype(float)
    sign=scores[:,1]-scores[:,base];mir=scores[:,7]-scores[:,6+base]
    direction=(sign-mir)/2.;even=(sign+mir)/2.
    sd=(scores[:,5]+scores[:,11])/2. if base==2 else scores[:,[3,4,9,10]].sum(1)/2.
    tick=np.clip(z[:,0],.000002,.004);risk=np.clip(np.maximum(.6*tick,1.35*z[:,24]),.00008,.003)
    t=(k//64-360)//720;valid=(c>0)&np.isfinite(c)
    a=np.stack([sign,direction,even,direction*sd/np.maximum(1.e-6,sd+abs(direction)),direction*(direction*q>0),q*np.tanh(direction/risk)**2],axis=1)
    for s in np.unique(k%64):
        rows=np.flatnonzero(k%64==s)
        for j in np.unique(np.r_[0,len(rows)-1,rng.choice(len(rows),min(30,len(rows)),replace=False)]):
            r=rows[j];ix.append(r);b=j;h=j
            while b and t[rows[b-1]]==t[r] and valid[rows[b]] and valid[rows[b-1]]:
                b-=1;h=b
                if z[rows[b],15]>0:break
            delay.append(j-h)
            while b>max(0,j-30) and t[rows[b-1]]==t[r] and valid[rows[b]] and valid[rows[b-1]]:b-=1
            current=a[r];lag=[current-a[rows[max(j-l,b)]] for l in (1,5,30)]
            m=[z[r,15]<=0,z[r,15]>0 and z[r,20]<=.95,z[r,20]>.95,z[r,11]<1.5,np.tanh(z[r,18]),np.tanh(z[r,16]/2),np.sign(z[r,1]*direction[r]),np.tanh(tick[r]/risk[r])]
            ref.append(np.concatenate([current,*lag,current-a[rows[h]],*[x*current for x in m]]).clip(-.02,.02))
    return ix,np.array(ref),max(delay)
def run():
    catalog=get(ROOT/'identity_archive.json');hist=get(ROOT/'timinglead_history.json')
    gen=np.random.default_rng(5347);proof={};total=0;counts=0
    for m,h in hist['files'].items():
        a=catalog['years'][m[:4]]
        z=load(m,h);k,c,u,p=[z[i] for i in ('k','c','u','p')];e=context(z,m)
        assert a['last']<start(m)<=k[0]//64<=k[-1]//64<start(str(np.datetime64(m)+1))<=start('2018-01')
        zero=~np.isin(k%64,a['known']);counts+=int(zero.sum());total+=len(k)
        if zero.any():
            np.testing.assert_array_equal(e[zero,1],e[zero,2]);np.testing.assert_array_equal(e[zero,7],e[zero,8])
            np.testing.assert_array_equal(e[zero,5],np.zeros(zero.sum()))
            np.testing.assert_array_equal(build(k,c,p,u,e,2)[zero],np.zeros((zero.sum(),D)))
        if m[-2:] not in ('03','06','09','12'):continue
        b=int(k.searchsorted((k[len(k)//2]//64+1)*64));cc=c.copy();pp=p.copy();uu=u.copy();ee=e.copy()
        cc[b:]=1;pp[b:]=0;uu[b:]=0;ee[b:]=0
        proof[m]=dict(prefix=b,cutoff=a['last'],first=int(k[0]//64),rows=[],error=[],delay=[])
        for base in (0,2):
            x=build(k,c,p,u,e,base);ix,ref,delay=direct(k,c,p,u,e,base,gen)
            np.testing.assert_allclose(x[ix],ref,atol=1.e-11,rtol=1.e-6)
            np.testing.assert_array_equal(x[:b],build(k,cc,pp,uu,ee,base)[:b])
            proof[m]['rows'].append(len(ix));proof[m]['delay'].append(int(delay));proof[m]['error'].append(float(abs(x[ix]-ref).max()))
        print(m,proof[m],flush=True)
    assert total==6214577 and counts==19046 and len(proof)==8
    lock(ROOT/'identity_audit.json',dict(code=sha(Path(__file__)),source=sha(ROOT/'identity_effect.py'),archive=sha(ROOT/'identity_archive.json'),rows=total,unknown=counts,proof=proof))
if __name__=='__main__':run()


"""Read raw bars. No selection, labels or fitting in this stage."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys,hashlib,argparse
ROOT=Path(__file__).resolve().parent
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(path,end):
    d=pd.read_csv(path)
    t=d.Time.str[:16].to_numpy(dtype='datetime64[m]').astype('i8')
    if not (np.diff(t)>0).all():raise ValueError(path)
    k=t.searchsorted(end)
    return d.iloc[:k].copy(),t[:k]
def prepare(raw,work,start,end,historical):
    from prepare_clock import build,recipe
    sys.path.insert(0,'/mnt/codes/futures_project')
    from prepare import transform
    work.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((ROOT/'raw_manifest.json').read_text())
    names=sorted(manifest)
    assert len(names)==51 and set(names)=={f.stem for f in raw.glob('*.csv')}-set('T TF TS IF IC IH'.split())
    left=int(np.datetime64(start,'m').astype(int))
    right=int((np.datetime64(end,'D')+1).astype('datetime64[m]').astype(int))
    receipt={}
    for i,name in enumerate(names):
        src=raw/(name+'.csv')
        digest=sha(src)
        if historical:assert digest==manifest[name]['sha256']
        d,t=read(src,right)
        rows=np.flatnonzero(t>=left)
        if len(rows)==0:continue
        values=[d[c].to_numpy('f8') for c in recipe.FIELDS]
        design,scale,boards=build(t,values,rows,i)
        # The original transform also returns labels. Only time and the price features are retained.
        tree=transform(d)[0]
        np.testing.assert_array_equal(t,tree['t'])
        x=tree['x'][rows]
        cut=rows[len(rows)//2]+1
        test=rows[rows<cut][-96:]
        sub=build(t[:cut],[a[:cut] for a in values],test,i)
        for full,part in zip([design,scale,boards],sub):
            np.testing.assert_allclose(full[rows.searchsorted(test)],part,atol=1e-6,rtol=1e-6,equal_nan=True)
        np.testing.assert_array_equal(x[rows.searchsorted(test)],transform(d.iloc[:cut])[0]['x'][test])
        np.savez(work/(name+'.npz'),k=t[rows]*64+i,close=values[3][rows],x=x,design=design,scale=scale,boards=boards)
        receipt[name]=dict(sha=digest,first=int(t[rows[0]]),last=int(t[-1]),rows=len(rows),prefix=len(test))
        print(name,len(rows),flush=True)
    if not receipt:raise ValueError('no rows within range')
    (work/'bars.json').write_text(json.dumps(dict(symbols=names,files=receipt,start=start,end=end),sort_keys=True))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--raw',type=Path,required=True)
    a.add_argument('--work',type=Path,required=True)
    a.add_argument('--start',required=True)
    a.add_argument('--end',required=True)
    a.add_argument('--historical',action='store_true')
    prepare(**vars(a.parse_args()))

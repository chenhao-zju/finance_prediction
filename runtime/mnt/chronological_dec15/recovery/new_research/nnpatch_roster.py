"""Read-only attestations of the upstream model roster, sealed overlay and training references."""
from pathlib import Path
import hashlib,sys,json
ROOT=Path(__file__).resolve().parent
D=Path('/dev/shm/dec16_nnpatch_train')
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as fp:
        for b in iter(lambda:fp.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def get(f):return json.loads(f.read_bytes())
def record(f,v):
    with f.open('xb') as fp:fp.write(json.dumps(v,sort_keys=True,allow_nan=False).encode())
    f.chmod(0o444);return sha(f)
def run(stage):
    assert __debug__ and stage in ('before','after')
    if stage=='before':D.mkdir(exist_ok=False)
    refs={};checks={};src={}
    for cfg,key,digest in [('weightproof','weights','20c31d0e0069acf6431d7461f0c26a0d16559762830e33ff5fb78023d0ec5a55'),('links','checked','26a1461ddade3caa33ab9aed748bb91d6e9550c4f178cf5e4eeb2dc9d78c3f3d'),('development','weights','d52096aba8cb6ab8d5083b856727474428874576a0407198553becd2a2caca1e')]:
        f=ROOT/('minutegate_'+cfg+'.json');assert sha(f)==digest;src[cfg]=digest
        for n,q in get(f)[key].items():
            assert n not in checks and Path(n).is_file(),n
            checks[n]=sha(Path(n));assert checks[n]==q['digest'],n
    assert len(checks)==455 and sum(Path(f).suffix in ('.pt','.cbm') for f in checks)==417
    for n,h in [('ledger/seal.json','af001dfe77545df23d1832d236449421a59237e61f4dfb7294810698189ae8a7'),('predictions.npz','84296715fe5daf75752be185977619ae5eee4987734953c6eb498f5bc16a3970'),('weights.npz',None),('ledger/state.npz',None),('ledger/tail.npz',None)]:
        f=Path('/dev/shm/dec16_flowarea2_release')/n
        checks[str(f)]=sha(f);assert not h or h==checks[str(f)]
    for pattern in ['480*/replay_patch_network.py','515*/train_distribution.py','525*/train_passes_distribution.py','530*/train_mixing.py','539*/train_clock_heads.py','548*/train_path_adapter.py']:
        f,=Path('/mnt/codes').glob('futures_p'+pattern);refs[f.name]=sha(f)
    res=dict(code=sha(Path(__file__)),records=src,checks=checks,reference=refs)
    if stage=='after':assert get(ROOT/'nnpatch_before.json')==res
    print(stage,len(checks),record(ROOT/('nnpatch_'+stage+'.json'),res))
if __name__=='__main__':run(sys.argv[1])



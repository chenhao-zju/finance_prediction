"""Provenance of the frozen historical arm, requiring the original dated caches.
Run on the research host with its original module paths and environment.
Arguments are shard index, total shards, and a new output directory for float32 files.
No historical caches are needed to score the released paired archives.
"""

import time, os, sys, numpy as np, pickle, hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
import raw_tail as a
import source, expert, selection as q, resissue as res, peerres, other

get = source.get
base = root / "checkpoints"
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
assert __debug__ and 0 <= int(sys.argv[1]) < int(sys.argv[2])
res.setup()
A = a.load_annual()
O = a.ORIG
assert source.sha(O / "books.bin") == get(O / "seed.json")["hash"]
with (O / "books.bin").open("rb") as f:
    books, hist = pickle.load(f)
assert max(rec["last"] for book in books.values() for rec in book) < source.start(
    "2018-01"
)
w = A.weights(hist)[:, A.j]
with np.load(q.Q / "sealed/2018-01.npz") as z:
    W = z["W"]
crossW = np.array(get(res.BASE / "2018-01.json")["w"])
with np.load(res.CACHE / "2018-01-context.npz") as b:
    g1 = b["g1"]
    g2 = b["g2"]
history = [q.closed(q.Q / "joint" / (m + ".npz")) for m in q.PRE]
names = get(base / "deploy_state.json")["names"]
cfg = get(res.RES / "choice.json")["config"]
nets = res.restore("2018-01", [cfg[0]])
pn = peerres.loadnets()
with np.load(base / "deploy_state.npz") as b:
    ridge = {n: b[n] for n in ["earned", "geometry", "execution", "relative"]}


def run(m):
    t = time.time()
    z, F, tr, cuts, pins = A.readarr(m)
    assert max(cuts.values()) < source.start(m)
    k = z["k"]
    stack, todo, _ = A.path(z, m, books)
    del todo
    P = np.where(tr, np.column_stack(stack + [F]).astype(float) @ w, stack[-1]).astype(
        "f4"
    )
    annual = stack[0]
    del stack, z
    z = source.data(source.CACHE, source.DEPOT, m)
    np.testing.assert_array_equal(k, z["k"])
    z.update(g1=g1, g2=g2)
    f = O / "testQ" / (m + ".npz")
    rec = get(O / "testQ/proof.json")["records"][m]
    assert rec["latest"] < source.start(m) and source.sha(f) == rec["sha"]
    with np.load(f) as b:
        np.testing.assert_array_equal(k, b["key"])
        H = b["H"]
    x = source.encode(
        z,
        P.astype(float),
        annual,
        H.astype(float),
        F,
        np.zeros(len(k)),
        history,
        m,
        names,
    )
    features = expert.sig.make(z)
    for n in ["earned", "geometry"]:
        x["raw_" + n] = expert.sig.multiply(features[n], ridge[n]).astype("f4")
    del features
    x["relative"] = expert.hz.apply_weights(expert.hz.features(z), ridge)[:, 48:96]
    b = (np.column_stack([P.astype(float), *[x[n] for n in names]]) @ W).astype("f4")[
        :, -1
    ]
    del x
    cross = peerres.apply(pn, z, H.astype("f4"))
    gate = other.basis(z, None, None, None, cross)["cross_gate"]
    up = (np.column_stack([b.astype(float), gate]) @ crossW).astype("f4")
    y = res.candidate(z, up, nets, cfg)[:, -1].copy()
    assert np.isfinite(y).all()
    if m == "2018-01":
        with np.load(res.OUTBOX / (m + ".npz")) as check:
            np.testing.assert_allclose(y, check["P"][:, -1], atol=1e-8, rtol=0)
    f = out / (m + ".bin")
    with f.open("xb") as h:
        h.write(y.astype("f4").tobytes())
    f.chmod(0o444)
    print(
        m,
        len(k),
        hashlib.sha256(k.tobytes()).hexdigest(),
        source.sha(f),
        round(time.time() - t, 1),
        flush=True,
    )


for m in q.TEST[int(sys.argv[1]) :: int(sys.argv[2])]:
    run(m)

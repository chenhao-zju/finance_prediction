"""Frozen 2021-02 state. All coefficients predate February. Do not settle or tune on target interval."""

from pathlib import Path
import os, sys, importlib.util, json, pickle, gzip
import numpy as np
import expert
import resissue as res, other, peerres, selection as q, source
from resissue import sha, get, start

HERE = Path(__file__).resolve().parents[1] / "checkpoints"
ORIG = Path("/tmp/qclean18_wf_01")


def load_annual():
    env = os.environ["Q"]
    os.environ["Q"] = str(ORIG)
    spec = importlib.util.spec_from_file_location("prefit", ORIG / "issue.py")
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    os.environ["Q"] = env
    return a


def convert(v):
    k = v["k"]
    return dict(
        k=k,
        c=v["c"],
        vol=v["micro"][:, 11],
        age=v["h"][:, 22],
        u=v["lq"],
        x=v["annual"][:, None],
        extra={
            n: v[n]
            for n in "memory forest parity trajectory ampfit survivalcurve geogate barrevision identity pack habit".split()
        },
    )


def run(f, lo, hi, out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    res.setup()
    a = load_annual()
    m0 = "2021-02"
    p0 = start(m0)
    latest = get(HERE / "upstream.json")
    assert sha(HERE / "january_state.gz") == latest["state"] and lo >= p0
    with gzip.open(HERE / "january_state.gz", "rb") as h:
        books, hist = pickle.load(h)
    assert max(q0["last"] for b in books.values() for q0 in b) < p0
    w = a.weights(hist)[:, a.j]
    np.testing.assert_allclose(
        w, get(ORIG / "locked/2021-02.json")["coef"], rtol=1e-8, atol=1e-10
    )
    with np.load(f) as u:
        v = {n: u[n] for n in u.files}
    Q = q.Q
    meta = get(HERE / "deploy_state.json")
    assert (
        meta["latest"] < p0 == meta["cut"]
        and sha(HERE / "deploy_state.npz") == meta["sha"]
    )
    with np.load(HERE / "deploy_state.npz") as u:
        W = u["W"]
        g1 = u["g1"]
        g2 = u["g2"]
        crossW = u["crossW"]
        histQ = [
            dict(m=str(m), last=int(t), cov=c, summary=b)
            for m, t, c, b in zip(u["m"], u["last"], u["cov"], u["summary"])
        ]
        ridge = {n: u[n] for n in ["earned", "geometry", "execution", "relative"]}
    names = meta["names"]
    assert max(x["last"] for x in histQ) < p0
    cfg = get(res.RES / "choice.json")["config"]
    nets = res.restore("2018-01", [cfg[0]])
    pn = peerres.loadnets()
    if os.environ.get("RESIDUAL_DIR"):
        folder = Path(os.environ["RESIDUAL_DIR"])
        report = get(folder / "training.json")
        assert report["train_year"] == 2017 and len(report["epochs"]) == len(nets) == 3
        for index, (net, entry) in enumerate(zip(nets, report["epochs"]), 1):
            path = folder / f"decor{index}.pt"
            assert sha(path) == entry["sha256"]
            net.load_state_dict(res.torch.load(path, map_location="cpu"))
    assert cfg == ["decor", False, 0.30, 0.12]
    M = (v["k"] // 64).astype("datetime64[m]").astype("datetime64[M]")
    items = []
    for mon in np.unique(M):
        m = str(mon)
        assert m >= m0
        d = {n: b[M == mon] for n, b in v.items()}
        k = d["k"]
        F = d["F"]
        H = d["H"]
        tr = d["lq"][:, 15] > 0
        z = {n: d[n] for n in ["k", "c", "r", "h", "micro", "lq", "u"]}
        z.update(g1=g1, g2=g2)
        # The historical coefficient/state date is fixed, while the feature clocks use actual keys.
        stack, _, stages = a.path(convert(d), m, books)
        P = np.where(
            tr, np.column_stack(stack + [F]).astype(float) @ w, stack[-1]
        ).astype("f4")
        x = source.encode(
            z, P.astype(float), d["annual"], H, F, np.zeros(len(k)), histQ, m, names
        )
        features = expert.sig.make(z)
        for n in ["earned", "geometry"]:
            x["raw_" + n] = expert.sig.multiply(features[n], ridge[n]).astype("f4")
        del features
        x["relative"] = expert.hz.apply_weights(expert.hz.features(z), ridge)[:, 48:96]
        base = (np.column_stack([P.astype(float), *[x[n] for n in names]]) @ W).astype(
            "f4"
        )[:, -1]
        cross = peerres.apply(pn, z, H.astype("f4"))
        gate = other.basis(z, None, None, None, cross)["cross_gate"]
        upstream = (np.column_stack([base.astype(float), gate]) @ crossW).astype("f4")
        final = res.candidate(z, upstream, nets, cfg)[:, -1]
        assert np.isfinite(final).all()
        keep = (k // 64 >= lo) & (k // 64 < hi)
        items.append((k[keep], final[keep]))
        print("issued", m, keep.sum())
    K, Y = [np.concatenate(a) for a in zip(*items)]
    assert len(K) and np.all(np.diff(K) > 0)
    with out.open("xb") as h:
        np.savez_compressed(
            h,
            timestamp_minute=K // 64,
            symbol_id=(K % 64).astype("u1"),
            symbols=np.array(
                sorted(get(Path("/mnt/chronological_dec15/raw_manifest.json")))
            ),
            prediction=Y,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))

"""Issue predictions from a common January checkpoint, then optionally settle a month."""

from pathlib import Path
import os, sys, importlib.util, json, pickle, gzip
import numpy as np
import subprocess, tempfile, hashlib
from online import Moments, STAGES, check_keys, following, maturity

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


def initial(a, adaptive):
    p0 = start("2021-02")
    latest = get(HERE / "upstream.json")
    assert sha(HERE / "january_state.gz") == latest["state"]
    with gzip.open(HERE / "january_state.gz", "rb") as h:
        books, hist = pickle.load(h)
    assert max(r["last"] for book in books.values() for r in book) < p0
    w = a.weights(hist)[:, a.j]
    np.testing.assert_allclose(
        w, get(ORIG / "locked/2021-02.json")["coef"], rtol=1e-8, atol=1e-10
    )
    meta = get(HERE / "deploy_state.json")
    assert (
        meta["latest"] < p0 == meta["cut"]
        and sha(HERE / "deploy_state.npz") == meta["sha"]
    )
    assert meta["names"] == [s[0] for s in STAGES]
    with np.load(HERE / "deploy_state.npz") as u:
        history = [
            dict(m=str(m), last=int(t), cov=c, summary=b)
            for m, t, c, b in zip(u["m"], u["last"], u["cov"], u["summary"])
        ]
        state = dict(
            books=books,
            hist=hist,
            w=w,
            history=history,
            names=meta["names"],
            **{
                n: u[n]
                for n in (
                    "W",
                    "crossW",
                    "g1",
                    "g2",
                    "earned",
                    "geometry",
                    "execution",
                    "relative",
                )
            },
        )
    assert max(r["last"] for r in history) < p0
    if adaptive:
        f = HERE / "online.npz"
        assert (
            sha(f) == "1c8f6c3cb8452d85595e4185fffb1d526710f2c34d0bce121f333083ebf483fa"
        )
        state["moments"] = Moments(f)
        for n, value in zip(("W", "crossW"), state["moments"].fit(q.more)):
            np.testing.assert_allclose(value, state[n], rtol=1e-9, atol=1e-11)
    return state


def networks():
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
    return nets, pn, cfg


def issue(a, models, state, d, m, update):
    check_keys(d["k"], m)
    if "moments" in state and state["moments"].next != m:
        raise ValueError("Online history is missing a month")
    nets, pn, cfg = models
    k, F, H = d["k"], d["F"], d["H"]
    tr = d["lq"][:, 15] > 0
    z = {n: d[n] for n in ["k", "c", "r", "h", "micro", "lq", "u"]}
    z.update(g1=state["g1"], g2=state["g2"])
    stack, todo, stages = a.path(convert(d), m, state["books"])
    if not update:
        todo = None
    X = np.column_stack(stack + [F]).astype(float)
    P = np.where(tr, X @ state["w"], stack[-1]).astype("f4")
    del stack
    names = state["names"]
    x = source.encode(
        z,
        P.astype(float),
        d["annual"],
        H,
        F,
        np.zeros(len(k)),
        state["history"],
        m,
        names,
    )
    features = expert.sig.make(z)
    for n in ["earned", "geometry"]:
        x["raw_" + n] = expert.sig.multiply(features[n], state[n]).astype("f4")
    del features
    x["relative"] = expert.hz.apply_weights(expert.hz.features(z), state)[:, 48:96]
    x = {n: x[n] for n in names}
    base = (np.column_stack([P.astype(float), *x.values()]) @ state["W"]).astype("f4")[
        :, -1
    ]
    cross = peerres.apply(pn, z, H.astype("f4"))
    gate = other.basis(z, None, None, None, cross)["cross_gate"]
    upstream = (np.column_stack([base.astype(float), gate]) @ state["crossW"]).astype(
        "f4"
    )
    final = res.candidate(z, upstream, nets, cfg)[:, -1].copy()
    assert np.isfinite(final).all()
    pending = (todo, z, X, tr, P, x, base, gate) if update else None
    digest = hashlib.sha256()
    for n in ("w", "W", "crossW", "g1", "g2"):
        digest.update(np.ascontiguousarray(state[n]).tobytes())
    for n in a.e.ORDER:
        digest.update(str(stages[n]["params"]).encode())
    return final, pending, digest.hexdigest()


def settle(a, state, m, pending):
    """Called only after every requested arm has issued and sealed this month."""
    todo, z, X, tr, P, x, base, gate = pending
    k, c = z["k"], z["c"]
    nxt = following(m)
    y, due = a.e.truth(k, c)
    ok = maturity(k, y, due, m)
    use = ok & tr
    if not use.any():
        raise ValueError("No traded rows with settled labels")
    rec = {n: a.e.MOD[n].settle(todo.pop(n), nxt) for n in a.e.ORDER}
    assert all(r["m"] == m and r["last"] < start(nxt) for r in rec.values())
    Z = np.column_stack([X[use], y[use]])
    six, n, deadline = source.gram(z, P.astype(float), x, m)
    gate_g, n2, deadline2 = source.gram(z, base, {"cross_gate": gate}, m)
    assert n == n2 == ok.sum() and deadline == deadline2 == due[ok].max()
    state["moments"].advance(m, six, gate_g)
    state["W"], state["crossW"] = state["moments"].fit(q.more)
    state["hist"].append(Z.T @ Z)
    state["w"] = a.weights(state["hist"])[:, a.j].copy()
    a.e.commit(state["books"], rec)
    state["history"].append(source.settle(z, m))
    state["g1"] += source.graph_stats(k, z["r"])
    state["g2"] += source.graph_stats(k, z["u"][:, 0])
    return dict(
        next_month=nxt,
        labels=int(n),
        traded_labels=int(use.sum()),
        last_label=str(np.datetime64(int(deadline), "m")),
    )


def process(a, models, states, d, m, folder, update):
    files = {}
    pending = None
    for arm, state in states.items():
        y, work, params = issue(a, models, state, d, m, update and arm == "online")
        if work is not None:
            pending = work
        f = folder / (m + "-" + arm + ".npy")
        with f.open("xb") as h:
            np.save(h, y, allow_pickle=False)
        f.chmod(0o444)
        files[arm] = dict(prediction=sha(f), parameters=params)
    if len(states) == 2 and m == "2021-02":
        assert files["frozen"] == files["online"]
    log = dict(
        month=m,
        rows=len(d["k"]),
        arms=files,
        keys=hashlib.sha256(d["k"].tobytes()).hexdigest(),
    )
    if pending is not None:
        log["settled"] = settle(a, states["online"], m, pending)
    return log


def run(raw, lo, hi, folder, mode):
    if not __debug__:
        raise RuntimeError("Assertions required")
    res.setup()
    a = load_annual()
    models = networks()
    arms = ["frozen", "online"] if mode == "compare" else [mode]
    states = {n: initial(a, n == "online") for n in arms}
    # Always replay from February so a shorter reporting interval cannot change the model.
    m = (
        "2021-02"
        if "online" in arms
        else str(np.datetime64(lo, "m").astype("datetime64[M]"))
    )
    ledger = []
    while start(m) < hi:
        end = start(following(m))
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            front = Path(temp) / "features.npz"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(Path(__file__).with_name("raw_front.py")),
                    str(raw),
                    str(front),
                    str(min(end, hi)),
                    str(start(m)),
                ],
                check=True,
            )
            if front.exists():
                with np.load(front) as u:
                    d = {n: u[n] for n in u.files}
                entry = process(a, models, states, d, m, folder, end < hi)
                with (folder / (m + "-keys.npy")).open("xb") as h:
                    np.save(h, d["k"], allow_pickle=False)
                ledger.append(entry)
                print("Issued", entry, flush=True)
                del d
        m = following(m)
    with (folder / "ledger.json").open("x") as h:
        json.dump(ledger, h, indent=2)


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        int(sys.argv[2]),
        int(sys.argv[3]),
        Path(sys.argv[4]),
        sys.argv[5],
    )

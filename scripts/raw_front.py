"""Re-create the inputs to the last monthly model from cumulative quotes; no scoring."""

import sys, os, io, json, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import bridgeactive_raw as gru, market as mk, liquidity as li, contextual as cx
import memory_run as mm, parity_run as pa, forest_run as fo, trajectory_run as tr, ampfit_run as amp
import survivalcurve_run as sv, geogate_run as geo, barrevision_run as br, identity_run as ide, pack_run as pk, habit_run as ha

R = Path("/mnt/chronological_dec15")
S = R / "recovery/new_research"
sys.path.insert(0, str(R / "recovery"))
import donors
from prepare_clock import build, recipe
from issue_heads import neural, receipt


def get(p):
    return json.loads(p.read_bytes())


def minute(x):
    return int(np.datetime64(x, "m").astype("i8"))


def read(file, stop):
    d = pd.read_csv(file)
    t = d.Time.str[:16].to_numpy("datetime64[m]").astype("i8")
    valid = t < stop
    t = t[valid]
    assert np.all(np.diff(t) > 0)
    return d.loc[valid].reset_index(drop=True), t


def raw(raw, out, stop):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = int(sys.argv[4])
    assert start >= minute("2021-02")
    names = sorted(get(R / "raw_manifest.json"))
    assert len(names) == 51 and stop > start
    model = gru.restore()
    transform = gru.original_transform()
    mem = mm.models(2017)
    fnet = fo.models(2017)[0]
    tnet = tr.nets(2021)[0]
    snet = {t: sv.checkpoint(2017, t)[:2] for t in ["0.0", "0.5"]}
    gn = [geo.checkpoint(t) for t in geo.TAGS]
    bn = [br.checkpoint(t) for t in br.TAGS]
    ident = [ide.model(2017, t) for t in ide.TAGS]
    known = get(S / "identity_archive.json")["years"]["2017"]["known"]
    pack = pk.models("2017")[0]
    param = pk.maps("2017")
    habit = ha.models(2017)
    tab, ar, _, _ = donors.models("2021-02")
    print("loaded models")
    parts = []
    rawmeta = {}
    for sid, name in enumerate(names):
        d, t = read(raw / (name + ".csv"), stop)
        l = t.searchsorted(start)
        if l == len(t):
            continue
        span = int(os.getenv("WARMUP_ROWS", "0"))
        act = ha.clock_activity.transform(d.copy(), ha.session_keys)[l:]
        allcut = t.searchsorted(minute("2014-01"))
        allr = mk.from_close(t, d.Close.to_numpy("f8"))
        cycles = cx.cycles(t[allcut:], allr[allcut:])[l - allcut :]
        if span and l > span:
            d = d.iloc[l - span :].reset_index(drop=True)
            t = t[l - span :]
            l = span
        cut = t.searchsorted(minute("2014-01"))
        i = np.arange(l, len(t))
        c = d.Close.to_numpy(float)
        k = t * 64 + sid
        tx, x, valid, _ = transform(d)
        np.testing.assert_array_equal(t, tx)
        tm, u = donors.build(d, donors.session_keys)
        np.testing.assert_array_equal(t, tm)
        vals = [d[n].to_numpy("f8") for n in recipe.FIELDS]
        D, V, B = build(t, vals, i, sid)
        a = mk.per(t, d)
        r = a[cut:, 0]
        tt = t[cut:]
        h = np.column_stack(
            [
                cx.past(tt, r)[l - cut :],
                cx.per_symbol(tt, r, a[cut:, 1:10])[l - cut :],
                cycles,
            ]
        )
        L = li.infer(t, d)[i]
        u = u[i, :9]
        z = np.column_stack([x[i], u])
        ok = np.isfinite(c[i]) & (c[i] > 0)
        begin = max(l - 31, 0)
        left = gru.segments(t[begin:], np.full(len(t) - begin, sid))
        F = gru.encode(*model, x[begin:], left, valid[begin:])[l - begin :]
        b = dict(
            k=k[i],
            c=c[i],
            h=h,
            lq=L,
            r=a[i, 0],
            u=a[i, 1:10],
            micro=a[i, 10:],
            x=x[i],
            D=D,
            V=V,
            B=B,
            F=F,
        )
        b["annual"] = donors.predict(tab, z, ar["mean"], ar["std"])
        b["annual"][~ok] = 0
        b["memory"] = mm.infer(mem, k[begin:], x[begin:], c[begin:])[l - begin :]
        b["parity"] = pa.infer(mem, k[begin:], x[begin:], c[begin:])[l - begin :]
        b["survivalcurve"] = sv.response(snet, z, ok)
        b["geogate"] = geo.forward(
            gn,
            np.column_stack(
                [z, geo.geometry(t[max(l - 61, 0) :], c[max(l - 61, 0) :])[-len(i) :]]
            ),
            ok,
        )
        b["barrevision"] = br.forward(
            bn,
            np.column_stack(
                [
                    z,
                    br.geometry(
                        t[max(l - 20, 0) :],
                        d[br.FIELDS].to_numpy("f8")[max(l - 20, 0) :],
                    )[-len(i) :],
                ]
            ),
            ok,
        )
        b["identity"] = ide.output(
            ident, z, ok, np.full(len(i), sid if sid in known else 51, dtype="i8")
        )
        b["pack"] = pk.compact(pk.infer(pack, *pk.convert(z, param), ok))
        b["habit"] = ha.predict(habit, np.column_stack([z, act]), ok)[
            :, [0, 1, 2, 4, 5]
        ]
        parts.append(b)
        rawmeta[name] = dict(rows=len(i), end=int(t[-1]))
        print(name, len(i))
    if not parts:
        return
    ix = np.concatenate([p["k"] for p in parts]).argsort()
    data = {v: np.concatenate([p[v] for p in parts])[ix] for v in parts[0]}
    K = data["k"]
    x = data.pop("x")
    c = data["c"]
    assert (np.diff(K) > 0).all()
    ctx = fo.context(K, x[:, [0, 2, 5]])
    block = np.column_stack([x, fo.lag(K, ctx)])
    c = np.isfinite(c) & (c > 0)
    data["forest"] = fo.apply(fnet, block, c)
    data["trajectory"] = tr.infer(tnet, block, c)
    data["ampfit"] = amp.response(tnet, block, c)
    receipt.clear()
    data["H"] = neural("2021-01", K, data.pop("D"), data.pop("V"), data.pop("B"))[
        :, :24
    ].copy()
    assert len(receipt) == 10 and max(a["last"] for a in receipt.values()) < start
    with out.open("xb") as f:
        np.savez_compressed(f, **data)
    print("ready", len(K), list(data))


if __name__ == "__main__":
    raw(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))

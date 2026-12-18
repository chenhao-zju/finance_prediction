"""Rebuild 2017 features and fit the final residual network without overwriting existing weights."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import sys, json, hashlib, argparse, numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runtime/mnt/chronological_dec15"
FROZEN = ROOT / "runtime/tmp/oos_residual_path_2018_a"
sys.path.insert(0, str(BASE / "recovery/new_research"))
import market, liquidity
from residual import Residual, objective, build, past, labels, combine
from flow import start


def load(f):
    return json.loads(f.read_bytes())


def sha(x):
    return hashlib.sha256(x).hexdigest()


def history(raw):
    parts = []
    for sid, name in enumerate(sorted(load(BASE / "raw_manifest.json"))):
        pieces = []
        with pd.read_csv(raw / (name + ".csv"), chunksize=65536) as reader:
            for a in reader:
                before = a.Time.str[:4] < "2018"
                pieces.append(a.loc[before])
                if not before.all():
                    break
        d = pd.concat(pieces, ignore_index=True)
        t = d.Time.str[:16].to_numpy("datetime64[m]").astype("i8")
        if not len(t):
            continue
        assert (np.diff(t) > 0).all() and t[-1] < start("2018-01")
        a, b = t.searchsorted([start("2014-01"), start("2017-01")])
        if b == len(t):
            continue
        z = market.per(t, d)
        h = market.past(t[a:], z[a:, 0])[b - a :]
        parts.append(
            dict(
                k=t[b:] * 64 + sid,
                c=d.Close.to_numpy("f8")[b:].copy(),
                u=z[b:, 1:10].copy(),
                micro=z[b:, 10:].copy(),
                lq=liquidity.infer(t, d)[b:].copy(),
                h=h,
            )
        )
        print(name, len(t) - b)
    order = np.concatenate([a["k"] for a in parts]).argsort()
    return {n: np.concatenate([a[n] for a in parts])[order] for n in parts[0]}


def samples(data):
    checks = load(ROOT / "training/proof.json")
    plan = load(FROZEN / "weights/2018-01/plan.json")
    assert (
        sorted(checks)
        == sorted(plan["proof"])
        == ["2017-%02d" % i for i in range(1, 13)]
    )
    for month, ref in sorted(checks.items()):
        meta = FROZEN / ("residuals/matched" + month + ".json")
        assert sha(meta.read_bytes()) == plan["proof"][month] and load(meta)["proof"][
            "last"
        ] < start(month)
        lo = start(month)
        hi = start(str(np.datetime64(month) + 1))
        a, b = data["k"].searchsorted([lo * 64, hi * 64])
        z = {n: v[a:b] for n, v in data.items()}
        k = z["k"]
        with np.load(ROOT / "training" / (month + ".npz")) as f:
            z["g2"] = f["g2"]
            p = f["p"]
        for name, array in [("keys", k), ("p", p), ("g2", z["g2"])]:
            if sha(array.tobytes()) != ref[name]:
                raise ValueError(f"{month} {name} mismatch")
        dense, _, i, s, _ = build(z)
        rows = dense[i, s]
        del dense
        x = past(k, z["c"], p, rows[:, 124])
        y, last, _ = labels(month, k, z["c"], p, rows[:, 124])
        assert max(last) < hi <= start("2018-01")
        for name, array in [("features", rows[:, :125]), ("past", x), ("targets", y)]:
            if sha(array.tobytes()) != ref[name]:
                raise ValueError(
                    f"{month} {name} differ from archived inputs. Check raw bars and environment."
                )
        print(month, "verified", len(k))
        yield np.column_stack([combine(rows, k, p, x), y])


def fit(rows, out, device):
    torch.manual_seed(480)
    rng = np.random.default_rng(480)
    X = torch.as_tensor(rows, device=device)
    med = X[:, 139].median()
    assert torch.isfinite(X).all() and med > 0
    net = Residual("decor").to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.035)
    coef = torch.tensor([0.08, 0.14, 0.23, 0.55], device=device)
    report = dict(train_year=2017, rows=len(X), device=device, seed=480, epochs=[])
    for ep in range(3):
        n = (len(X) + 8191) // 8192
        for j, ix in enumerate(np.array_split(rng.permutation(len(X)), n)):
            opt.param_groups[0]["lr"] = 0.0017 * 0.85 ** (4 * ep + min(3, 4 * j // n))
            b = X.index_select(0, torch.as_tensor(ix, device=device))
            loss = objective(net(b[:, :141]), b, "decor", coef, med)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        assert torch.isfinite(loss)
        f = out / f"decor{ep+1}.pt"
        with f.open("xb") as h:
            torch.save(net.state_dict(), h)
        ref = torch.load(FROZEN / "weights/2018-01" / f.name, map_location="cpu")
        diff = max(
            float((v.cpu() - ref[k]).abs().max()) for k, v in net.state_dict().items()
        )
        report["epochs"].append(
            dict(file=f.name, max_abs_weight_delta=diff, sha256=sha(f.read_bytes()))
        )
        print(ep + 1, "maximum absolute parameter difference:", diff)
    with (out / "training.json").open("x") as f:
        json.dump(report, f, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = np.concatenate(list(samples(history(args.raw))))
    assert rows.shape == (3133153, 149)
    fit(rows, args.out, args.device)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must stay enabled")
    main()

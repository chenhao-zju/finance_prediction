"""Use only the aggregate moments of 2016-17. No test forecasts or metrics."""

import json, hashlib, numpy as np
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "training/selection"


def read(file):
    return json.loads((D / file).read_bytes())


def sha(file):
    return hashlib.sha256((D / file).read_bytes()).hexdigest()


def ic(t):
    return t[..., 0] / np.sqrt(t[..., 1] * t[..., 2])


def main():
    if not __debug__:
        raise RuntimeError("Do not use python -O")
    p = read("policy.json")["plan"]
    a = read("nominee.json")
    assert a["policy"] == sha("policy.json") and a["stats"] == sha("development.npz")
    assert p["folds"] == ["2016-05", "2016-09", "2017-05", "2017-09"]
    assert len(p["candidates"]) == 72
    G = np.load(D / "development.npz")["g"]
    assert G.shape == (12, 85, 3)
    scores = np.array([ic(x.sum(0)) for x in [G[:8], G[8:]]])
    inc = scores[:, 1:] - scores[:, :1]
    idx = max(
        (i for i, c in enumerate(a["configs"]) if c in p["candidates"]),
        key=lambda i: inc[:, i].min() + inc[:, i].mean() / 2,
    )
    cfg = a["configs"][idx]
    assert idx == a["idx"] and cfg == a["nominee"]
    c = read("choice.json")
    assert c["stats"] == sha("confirm.npz") and c["nominee"] == sha("nominee.json")
    h = np.load(D / "confirm.npz")["g"]
    assert h.shape == (4, 2, 3)
    wins = int((ic(h)[:, 1] > ic(h)[:, 0]).sum())
    b, v = ic(h.sum(0))
    ok = bool(inc[:, idx].min() > 0 and v - b >= 0.0001 and wins >= 3)
    assert ok == c["accepted"] and cfg == c["config"] and abs(v - c["ic"]) < 1e-12
    print(
        json.dumps(
            dict(
                folds=p["folds"],
                candidates=72,
                choice=cfg,
                gains=inc[:, idx].tolist(),
                wins=wins,
                holdout=[b, v],
                accepted=ok,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

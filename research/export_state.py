"""Build the February 2021 adapter state on the original research host."""

import hashlib, json, sys
from pathlib import Path
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def checked(f, h):
    if hashlib.sha256(f.read_bytes()).hexdigest() != h:
        raise ValueError(f)
    return f


def main():
    q = Path("/tmp/qrestore18_locked_a")
    gate = Path("/tmp/three_nets_2018_preonly_01/sealed")
    plan = read(q / "sealed/plan.json")
    months = sorted(plan["history"]) + plan["months"][:-1]
    assert months == list(
        map(str, np.arange("2016-01", "2021-02", dtype="datetime64[M]"))
    )
    names = plan["names"]
    six = []
    cross = []
    last = []
    for m in months:
        early = m < "2018-01"
        f = (
            q
            / ("joint" if early else "sealed")
            / (m + ("" if early else "-closed") + ".npz")
        )
        meta = read(f.with_suffix(".json"))
        checked(f, meta["digest" if early else "stats"])
        end = int(np.datetime64(m, "M").astype("i8") + 1)
        end = int(np.datetime64(end, "M").astype("datetime64[m]").astype("i8"))
        assert meta["due"] < end
        last.append(meta["due"])
        with np.load(f) as u:
            g = u["g"]
            if early:
                cols = [0]
                pos = 1
                for n, size in zip(meta["names"], meta["sizes"]):
                    if n in names:
                        cols.extend(range(pos, pos + size))
                    pos += size
                cols.append(pos)
                g = g[np.ix_(cols, cols)]
            assert g.shape == (291, 291)
            six.append(g)
        if m >= months[-3]:
            f = gate / (m + "-closed.npz")
            j = read(f.with_suffix(".json"))
            assert j["due"] == meta["due"]
            with np.load(checked(f, j["stats"])) as u:
                cross.append(u["g"])
    with Path(sys.argv[1]).open("xb") as out:
        np.savez_compressed(
            out, total=sum(six), recent=six[-6:], cross=cross, months=months, due=last
        )


if __name__ == "__main__":
    main()

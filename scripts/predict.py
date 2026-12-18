"""Export a historical interval or predict new minutes with the frozen January state."""

import argparse, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = Path("/mnt/chronological_dec15/recovery/new_research")
NAMES = sorted(
    json.loads(
        (ROOT / "runtime/mnt/chronological_dec15/raw_manifest.json").read_bytes()
    )
)


def minute(s):
    return int(np.datetime64(s, "m").astype("i8"))


FIRST = minute("2018-01-01")
LIVE = minute("2021-02-01")
LAST = minute("2021-02-02T02:29")


def bounds(start, end):
    lo = minute(start)
    hi = minute(end) + (1440 if len(end) == 10 else 1)
    if lo < FIRST or lo >= hi:
        raise ValueError("Expected an inclusive interval from 2018-01-01 onward")
    return lo, hi


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read_output(f, lo, hi):
    with np.load(f, allow_pickle=False) as z:
        if z["symbols"].tolist() != NAMES:
            raise ValueError("Invalid symbol order")
        t = z["timestamp_minute"]
        s = z["symbol_id"]
        p = z["prediction"]
        if not (
            len(t) == len(s) == len(p)
            and np.all((0 <= s) & (s < 51))
            and np.isfinite(p).all()
        ):
            raise ValueError("Invalid forecasts")
        a, b = t.searchsorted([lo, hi])
        return t[a:b], s[a:b], p[a:b]


def environment(head, warmup):
    dirs = dict(
        RES="/tmp/oos_residual_path_2018_a",
        NEW="/tmp/rolling_multiloss_tail_2018_01",
        Q="/tmp/qrestore18_locked_a",
        OUT="/tmp/three_nets_2018_preonly_01",
        RUN="/tmp/mh_peer_regime_2018_01",
    )
    env = dict(os.environ, **dirs)
    env.update(
        PYTHONPATH=os.pathsep.join([str(MODEL), *dirs.values()]),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="2",
        WARMUP_ROWS=str(warmup),
        RESIDUAL_DIR=str(head.resolve()) if head else "",
    )
    return env


def live(raw, lo, hi, head, scratch, warmup):
    if not MODEL.is_dir():
        raise RuntimeError(
            "Frozen runtime is not mounted. Use the supplied Docker image."
        )
    if not raw:
        raise ValueError("--raw is required for new minutes")
    raw = raw.resolve()
    for name in NAMES:
        if not (raw / (name + ".csv")).is_file():
            raise FileNotFoundError(name + ".csv")
    env = environment(head, warmup)
    month = np.datetime64(int(lo), "m").astype("datetime64[M]")
    while minute(month) < hi:
        start = minute(month)
        stop = min(hi, minute(month + 1))
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            front = Path(tmp).resolve() / "features.npz"
            result = front.with_name("issued.npz")

            def run(script, *args):
                subprocess.run(
                    [sys.executable, "-B", "-u", str(HERE / script), *map(str, args)],
                    cwd=MODEL,
                    env=env,
                    check=True,
                )

            run("raw_front.py", raw, front, stop, start)
            if front.exists():
                run("raw_tail.py", front, start, stop, result)
                yield read_output(result, lo, stop)
        month += 1


def generate(args):
    if not __debug__:
        raise RuntimeError("Assertions must stay enabled")
    lo, hi = bounds(args.start, args.end)
    if args.out.exists():
        raise FileExistsError(args.out)
    chunks = []
    if args.archive:
        if args.head or hi > LAST + 1 and args.end != "2021-02-02":
            raise ValueError(
                "Archive ends at 2021-02-02 02:29 and uses the original head only"
            )
        cut = hi
    else:
        cut = min(hi, LIVE)
        if args.head and lo < LIVE:
            raise ValueError("Custom head applies only from February 2021")
    if lo < cut:
        f = ROOT / "results/predictions.npz"
        if sha(f) != (ROOT / "results/predictions.sha256").read_text().strip():
            raise ValueError("Archive hash mismatch")
        chunks.append(read_output(f, lo, cut))
    if not args.archive and hi > LIVE:
        chunks.extend(
            live(args.raw, max(lo, LIVE), hi, args.head, args.scratch, args.warmup)
        )
    if not chunks or not sum(len(v[0]) for v in chunks):
        raise ValueError("No bars for requested dates")
    t, s, p = map(np.concatenate, zip(*chunks))
    if not np.all(np.diff(t * 64 + s) > 0):
        raise ValueError("Unsorted or duplicate keys")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as out:
        np.savez_compressed(
            out, timestamp_minute=t, symbol_id=s, symbols=np.array(NAMES), prediction=p
        )
    print(
        "Saved",
        len(t),
        "forecasts",
        np.datetime64(int(t[0]), "m"),
        np.datetime64(int(t[-1]), "m"),
        sha(args.out),
    )


def options(parser):
    parser.add_argument(
        "--raw", type=Path, help="Cumulative directory of original and appended CSVs"
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Read only the published historical output",
    )
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--head", type=Path, help="Directory written by train.py")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument(
        "--warmup",
        type=int,
        choices=[0, 5000],
        default=0,
        help="0 uses complete history",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--out", type=Path, required=True)
    generate(p.parse_args())

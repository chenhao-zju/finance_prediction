"""Export a historical interval or predict new minutes with frozen or delayed-label monthly updates."""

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


def live(raw, lo, hi, head, scratch, warmup, mode, chunks):
    """One feature pass per month, shared by the two independent arms."""
    if not MODEL.is_dir():
        raise RuntimeError("Runtime is not mounted. Use the supplied Docker image.")
    if not raw:
        raise ValueError("--raw is required for new minutes")
    raw = raw.resolve()
    for name in NAMES:
        if not (raw / (name + ".csv")).is_file():
            raise FileNotFoundError(name + ".csv")
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp).resolve()
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-u",
                str(HERE / "raw_tail.py"),
                str(raw),
                str(lo),
                str(hi),
                str(folder),
                mode,
            ],
            cwd=MODEL,
            env=environment(head, warmup),
            check=True,
        )
        ledger = json.loads((folder / "ledger.json").read_text())
        for row in ledger:
            m = row["month"]
            k = np.load(folder / (m + "-keys.npy"), allow_pickle=False)
            if hashlib.sha256(k.tobytes()).hexdigest() != row["keys"]:
                raise ValueError("Key digest mismatch")
            keep = (k // 64 >= lo) & (k // 64 < hi)
            for arm in chunks:
                f = folder / (m + "-" + arm + ".npy")
                if sha(f) != row["arms"][arm]["prediction"]:
                    raise ValueError("Issued predictions changed before scoring")
                p = np.load(f, allow_pickle=False)
                if p.shape != k.shape or not np.isfinite(p).all():
                    raise ValueError("Invalid monthly predictions")
                if keep.any():
                    chunks[arm].append(
                        (k[keep] // 64, (k[keep] % 64).astype("u1"), p[keep])
                    )
        return ledger


def generate(args, paired=False):
    if not __debug__:
        raise RuntimeError("Assertions must stay enabled")
    lo, hi = bounds(args.start, args.end)
    mode = args.mode
    if mode != "frozen" and (args.archive or hi <= LIVE):
        raise ValueError("Online learning needs cumulative raw bars from February 2021")
    if mode == "compare" and not paired:
        raise ValueError("Use test.py for paired scoring")
    arms = ["frozen", "online"] if paired else [mode]
    chunks = {n: [] for n in arms}
    paths = {n: args.out / n / "predictions.npz" if paired else args.out for n in arms}
    if any(f.exists() for f in paths.values()):
        raise FileExistsError(args.out)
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
        prefix = read_output(f, lo, cut)
        for n in arms:
            chunks[n].append(prefix)
    ledger = []
    if not args.archive and hi > LIVE:
        ledger = live(
            args.raw,
            max(lo, LIVE),
            hi,
            args.head,
            args.scratch,
            args.warmup,
            mode,
            chunks,
        )
    for n, parts in chunks.items():
        if not parts or not sum(len(v[0]) for v in parts):
            raise ValueError("No bars for requested dates")
        t, s, p = map(np.concatenate, zip(*parts))
        if not np.all(np.diff(t * 64 + s) > 0):
            raise ValueError("Unsorted or duplicate keys")
        if mode != "frozen" and t[-1] < LIVE:
            raise ValueError("No post-January data to evaluate")
        f = paths[n]
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("xb") as out:
            np.savez_compressed(
                out,
                timestamp_minute=t,
                symbol_id=s,
                symbols=np.array(NAMES),
                prediction=p,
            )
        print(
            "Saved",
            n,
            len(t),
            "forecasts",
            np.datetime64(int(t[0]), "m"),
            np.datetime64(int(t[-1]), "m"),
            sha(f),
        )
    if ledger:
        log = (
            args.out / "ledger.json"
            if paired
            else args.out.with_suffix(args.out.suffix + ".ledger.json")
        )
        with log.open("x") as h:
            json.dump(ledger, h, indent=2)
    return paths


def options(parser, testing=False):
    parser.add_argument(
        "--mode",
        default="frozen",
        choices=["frozen", "online"] + (["compare"] if testing else []),
        help="February 2021 onward: frozen, monthly online, or paired test",
    )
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

"""Delayed-label monthly updates. No scoring, IC-based selection or neural training."""

import numpy as np

# Order, widths and regularization from the historical nomination/confirmation.
STAGES = (
    ("qmean", 1, 0, 0.03, 0.30),
    ("events", 112, 0, 0.03, 0.30),
    ("price", 112, 0, 0.03, 0.30),
    ("raw_earned", 8, 6, 3.0, 0.10),
    ("raw_geometry", 8, 6, 0.30, 0.60),
    ("relative", 48, 6, 0.30, 0.60),
)


def start(m):
    return int(np.datetime64(m, "m").astype("i8"))


def following(m):
    return str(np.datetime64(m, "M") + 1)


def check_keys(k, m):
    if (
        not len(k)
        or k[0] // 64 < start(m)
        or k[-1] // 64 >= start(following(m))
        or not (np.diff(k) > 0).all()
        or (k % 64 >= 51).any()
    ):
        raise ValueError(f"Unexpected keys in {m}")


def maturity(k, y, due, m):
    check_keys(k, m)
    ok = np.isfinite(y)
    if not np.all((due[ok] > k[ok] // 64) & (due[ok] < start(following(m)))):
        raise ValueError("Training label crosses the update boundary")
    if not ok.any():
        raise ValueError(f"No matured labels in {m}. Supply cumulative raw history.")
    return ok


class Moments:
    """Compact state of the six-stage and cross-gate readouts."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.total = z["total"]
            self.recent = list(z["recent"])
            self.cross = list(z["cross"])
            months, due = z["months"], z["due"]
        expected = np.arange("2016-01", "2021-02", dtype="datetime64[M]")
        if not np.array_equal(months, expected.astype(str)) or not np.all(
            (due >= expected.astype("datetime64[m]").astype("i8"))
            & (due < (expected + 1).astype("datetime64[m]").astype("i8"))
        ):
            raise ValueError("Invalid history/cutoff for February state")
        if (
            self.total.shape != (291, 291)
            or np.shape(self.recent) != (6, 291, 291)
            or np.shape(self.cross) != (3, 14, 14)
        ):
            raise ValueError("Unexpected readout dimensions")
        self.next = "2021-02"

    def fit(self, more):
        # Reuse exactly the original orthogonal projection and risk cap solver.
        w = np.eye(1, 290)[0]
        columns = [w]
        pos = 1
        recent = sum(self.recent)
        for _, width, window, ridge, cap in STAGES:
            w = more(
                recent if window else self.total,
                w,
                np.arange(pos, pos + width),
                ridge,
                cap,
            )
            columns.append(w)
            pos += width
        gate = more(sum(self.cross), np.eye(1, 13)[0], np.arange(1, 13), 0.03, 0.05)
        return np.column_stack(columns), gate

    def advance(self, m, six, gate):
        if m != self.next or six.shape != (291, 291) or gate.shape != (14, 14):
            raise ValueError("Invalid or non-consecutive state update")
        if not np.isfinite(six).all() or not np.isfinite(gate).all():
            raise ValueError("Non-finite training statistics")
        self.total += six
        self.recent = self.recent[1:] + [six]
        self.cross = self.cross[1:] + [gate]
        self.next = following(m)

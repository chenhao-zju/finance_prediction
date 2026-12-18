"""Training primitives shared with the archived feature and residual model definitions."""

import numpy as np
import torch
from torch import nn
from flow import graphs, peers, start, truth

HORIZONS = (1, 5, 15, 30)


def build(z):
    k = z["k"]
    t = k // 64
    s = k % 64
    u = z["lq"]
    m = z["micro"]
    h = z["h"]
    times, idx = np.unique(t, return_inverse=True)
    age = h[:, 22]
    risk = np.maximum(m[:, 11], 0.45 * u[:, 0]).clip(0.00007, 0.003)
    v = risk[:, None]
    tick = np.maximum(u[:, 0], risk * 0.15)
    signed = np.column_stack(
        [
            m[:, :8] / np.sqrt([1, 3, 5, 15, 30, 60, 30, 30]),
            m[:, 9:11],
            m[:, 20:22],
            u[:, [1, 2, 4, 5, 6]],
            h[:, [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]] / np.sqrt(30.0),
            z["u"][:, :6] / np.sqrt(30.0),
            u[:, 27:30] * tick[:, None],
        ]
    )
    prior, (_, near, part) = graphs(z["g2"])
    # Summaries in the same minute. Correlations use only earlier months.
    core = signed[:, [0, 1, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 17]]
    nb = peers(k, core, prior, near)
    j = k.searchsorted(k - 64)
    ok = (k[j] == k - 64) & (age >= 1)
    drift = (core - core[j]) * ok[:, None]
    tm = t % 1440
    context = np.column_stack(
        [
            np.log(risk / 0.0004),
            tick / risk,
            u[:, 3] / risk,
            abs(m[:, 0]) / risk,
            abs(m[:, 4]) / (5.5 * risk),
            np.log1p(age) / 5,
            age < 5,
            age < 30,
            age >= 120,
            np.sin(tm * np.pi / 720),
            np.cos(tm * np.pi / 720),
            tm < 480,
            tm >= 1080,
            u[:, [11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 25, 26]],
            m[:, [12, 13, 15, 16]],
            m[:, 8] / risk,
            h[:, 21] / (5.5 * risk),
        ]
    )
    signed = np.arcsinh(
        (np.column_stack([signed, drift, nb, core - nb]) / v).clip(-15, 15)
    ).astype("f4")
    context = np.arcsinh(context.clip(-12, 12)).astype("f4")
    # State variables do not depend on the rest of the session.
    state = np.column_stack(
        [
            np.log(risk / 0.0004),
            abs(m[:, 0]) / risk,
            abs(m[:, 4]) / (5.5 * risk),
            u[:, 15] > 0,
            u[:, 18],
            tick / risk,
            age < 15,
            (tm >= 1080) | (tm < 480),
        ]
    ).clip(-8, 8)
    cnt = np.bincount(idx)
    global_state = np.column_stack(
        [np.bincount(idx, weights=x) / cnt for x in state.T] + [cnt / 51.0]
    )
    rows = np.column_stack(
        [signed, context, state, global_state[idx], risk, np.ones(len(k))]
    ).astype("f4")
    assert np.isfinite(rows).all() and (np.diff(k) > 0).all()
    P = np.zeros((len(times), 51, rows.shape[1]), "f4")
    P[idx, s] = rows
    affinity = np.stack([np.log(0.01 + near), np.log(0.01 + abs(part))]).astype("f4")
    assert np.isfinite(affinity).all()
    return P, affinity, idx, s, (signed.shape[1], context.shape[1], 17)


def past(k, c, p, risk):
    s = k % 64
    t = k // 64
    order = s.argsort(kind="stable")
    session = (t - 360) // 720
    z = np.zeros((len(k), 14), "f4")
    z[:, 0] = p / risk
    for j, h in enumerate([1, 5, 15, 30]):
        a, b = order[:-h], order[h:]
        ok = (
            (s[a] == s[b])
            & (session[a] == session[b])
            & (c[a] > 0)
            & (c[b] > 0)
            & np.isfinite(c[a])
            & np.isfinite(c[b])
        )
        a, b = a[ok], b[ok]
        assert (t[a] < t[b]).all()
        z[b, 1 + j] = (p[b] - p[a]) / risk[b]
        z[b, 5 + j] = ((c[b] / c[a] - 1) - p[a] * (h / 30)) / (risk[b] * np.sqrt(h))
        z[b, 9 + j] = 1
    z[:, 13] = abs(z[:, 0])
    z[:, :9] = np.arcsinh(z[:, :9].clip(-15, 15))
    z[:, 13] = np.arcsinh(z[:, 13].clip(0, 15))
    assert np.isfinite(z).all()
    return z


def labels(m, k, c, p, risk):
    s = k % 64
    t = k // 64
    o = s.argsort(kind="stable")
    u = (t - 360) // 720
    y = np.zeros((len(k), 8), "f4")
    last = []
    counts = []
    for j, h in enumerate(HORIZONS):
        a, b = o[:-h], o[h:]
        g = (
            (s[a] == s[b])
            & (u[a] == u[b])
            & (c[a] > 0)
            & (c[b] > 0)
            & np.isfinite(c[a])
            & np.isfinite(c[b])
        )
        a, b = a[g], b[g]
        assert (t[a] < t[b]).all() and t[b].max() < start(
            str(np.datetime64(m) + 1)
        ) <= start("2018-01")
        ret = c[b] / c[a] - 1
        y[a, j] = ((ret - p[a] * (h / 30)) / (risk[a] * np.sqrt(h))).clip(-3, 3)
        y[a, 4 + j] = 1
        last.append(int(t[b].max()))
        counts.append(len(a))
    yy, due = truth(k, c)
    idx = np.isfinite(yy)
    np.testing.assert_array_equal(idx, y[:, 7].astype(bool))
    np.testing.assert_allclose(
        y[idx, 3],
        ((yy[idx] - p[idx]) / (risk[idx] * np.sqrt(30))).clip(-3, 3),
        atol=2e-6,
    )
    return y, last, counts


class Residual(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.gated = arm.startswith("gated")
        self.emb = nn.Embedding(51, 8)
        self.ctx = nn.Sequential(
            nn.Linear(61, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU()
        )
        self.side = nn.Linear(85, 64, bias=False)
        self.gate = nn.Linear(48, 64)
        self.head = nn.Sequential(
            nn.Linear(64, 40, bias=False), nn.Tanh(), nn.Linear(40, 4, bias=False)
        )
        nn.init.zeros_(self.head[-1].weight)
        if self.gated:
            self.innov = nn.Linear(9, 32, bias=False)
            self.interact = nn.Linear(32, 64, bias=False)
            self.router = nn.Sequential(nn.Linear(57, 48), nn.SiLU(), nn.Linear(48, 64))
        self.register_buffer("root", torch.tensor([1.0, 5.0, 15.0, 30.0]).sqrt())

    def forward(self, x):
        a = x[:, :76]
        b = x[:, 124:133]
        c = self.ctx(
            torch.cat([x[:, 76:124], x[:, 133:138], self.emb(x[:, 138].long())], 1)
        )
        z = torch.tanh(self.side(torch.cat([a, b], 1))) * torch.sigmoid(self.gate(c))
        if self.gated:
            z = z + self.interact(torch.tanh(self.innov(b))) * torch.sigmoid(
                self.router(torch.cat([c, abs(b)], 1))
            )
        out = self.head(z)
        if self.arm == "increments":
            a, b, c, d = out.unbind(1)
            b = a + 2 * b
            c = b + 3.16227766 * c
            d = c + 3.87298335 * d
            out = torch.stack([a, b, c, d], 1) / self.root
        return out


def objective(pred, b, arm, coef, median):
    y = b[:, -8:-4]
    g = b[:, -4:]
    dif = pred - y
    w = (b[:, 139:140] / median).clamp(0.5, 3.0)
    loss = 2 * ((1 + dif.square()).sqrt() - 1) if arm == "robust" else dif.square()
    obj = (((loss * w * g).sum(0) / g.sum(0).clamp_min(1)) * coef).sum()
    if arm.endswith("decor"):
        p = pred[:, 3]
        a = b[:, 140]
        t = g[:, 3] * w[:, 0]
        # Remove a component predictable from the incumbent in each random batch.
        cov = (t * a * p).sum()
        den = (t * a * a).sum().clamp_min(1e-6)
        obj = obj + 0.40 * cov.square() / den / t.sum().clamp_min(1)
        step = (dif[:, 1:] - dif[:, :-1]).square() * g[:, 1:] * g[:, :-1]
        obj = obj + 0.06 * step.sum() / g[:, 1:].sum().clamp_min(1)
    return obj


def combine(x, k, p, a):
    return np.column_stack(
        [x[:, :124], a, k % 64, x[:, 124], p / (x[:, 124] * np.sqrt(30.0))]
    ).astype("f4")

"""Independent reconstruction from physical readouts. No optimizer or analyzer imports."""

import runtime
from pathlib import Path
import numpy as np, csv, json


def read(name):
    with open("results/" + name + ".csv") as f:
        return list(csv.DictReader(f))


def close(x, y, tol=2e-11):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol)


def observer(scores, records, genes, jobs, intents):
    rec = records.reshape(-1, 330, 15)
    n = len(rec)
    idx = np.arange(n)
    fb = jobs[:, 0] % 2 == 1
    a = ~fb
    xyz = np.zeros((n, 24, 3))
    q = np.zeros((n, 24))
    m = np.ones(n, "i")
    star = 0.2 + 0.78 * (
        0.5
        + 0.5
        * np.tanh(2 * np.tanh(genes.reshape(-1, 63)[jobs[:, 2], 60].astype("d") * 0.5))
    )
    last = np.full(n, -1)
    front = np.zeros(n, bool)
    until = np.zeros(n, int)
    forced = np.zeros(n, bool)
    v = np.zeros(n)
    ema = np.zeros(n)
    rho = np.zeros(n)
    assert (np.linalg.norm(rec[:, :, :3], axis=-1) <= 3.0000001).all()
    for t in range(330):
        row = rec[:, t]
        z = row[:, :3]
        ok = row[:, 3] == 1
        choose = (until == t) & a
        front[choose] = ((rho > star) & ~forced)[choose]
        practice = choose & ~front
        if practice.any():
            ids = np.flatnonzero(practice)
            order = (last[ids, None] + 1 + np.arange(24)) % m[ids, None]
            first = np.take_along_axis(q[ids], order, axis=1).argmin(1)
            last[ids] = np.where(
                forced[ids], m[ids] - 1, order[np.arange(len(ids)), first]
            )
        until[choose] = t + 6
        close(row[:, 8], front, 0)
        close(row[:, 9], np.where(front, -1, last), 0)
        cmd = xyz[idx, last].copy()
        cmd[front] = 0
        cmd[fb] = intents[jobs[fb, 3], t // 6]
        close(cmd, row[:, 11:14], 0)
        d = np.where(
            front,
            np.clip(0.35 + 1.15 * (rho - star) / (1.05 - star), 0.35, 1.5),
            1 - q[idx, last],
        )
        close(row[a, 10], d[a])
        assert ((row[fb, 10] >= 0) & (row[fb, 10] <= 1.5)).all()
        s = ok * np.exp(-np.square(z - cmd).sum(1) / 0.245)
        ema = 0.9 * ema + 0.1 * s
        close(row[:, 14], ema)
        practice = a & ~front
        q[practice, last[practice]] = (
            0.6 * q[practice, last[practice]] + 0.4 * s[practice]
        )
        # Unused center slots contain zero, already present as the initial point.
        add = ok & (m < 24) & (np.square(xyz - z[:, None]).sum(2).min(1) > 0.1225)
        forced = front & add
        until[forced] = t + 1
        xyz[add, m[add]] = z[add]
        m[add] += 1
        ids = np.flatnonzero(add)
        if len(ids):
            for size in np.unique(m[ids]):
                ii = ids[m[ids] == size]
                x = xyz[ii, :size]
                x = x - x.mean(axis=1, keepdims=True)
                H = np.linalg.cholesky(
                    np.eye(3) + x.transpose(0, 2, 1) @ x / (size * 0.1225)
                )
                v[ii] = np.log2(np.diagonal(H, axis1=1, axis2=2)).sum(1)
        rho = np.where(fb, ema, q.sum(1) / m)
        close(row[:, 4], rho)
        close(row[:, 5], v)
        close(row[:, 6], m, 0)
    up = rec[:, :, 3]
    close(scores.reshape(n, 4)[:, 0], up.mean(1) + up.min(1))
    close(scores.reshape(n, 4)[:, 1], (rec[:, 165:, 4] * rec[:, 165:, 5]).mean(1))


def evolution():
    a = np.load("raw/evolution.npz")
    time = json.loads(Path("raw/timing.json").read_text())
    rows = read("evolution")
    assert len(rows) == 480
    T = time["pilot"]["seconds"]
    L = 240 if T <= 24 else max(180, min(240, round(840 / T) * 6))
    assert len(time["gens"]) == 60 and time["L"] == L
    for i, rec in enumerate([time["pilot"]] + time["gens"]):
        assert rec["L"] == (L if i else 240)
        for key, W, num, lim in [
            ("quad", 12288, 4096, 48),
            ("crawler", 4096, 2048, 40),
        ]:
            w, c, m, ov, k, bad, solver = rec[key]
            assert w == W and c <= 6 * w and m <= lim and ov == bad == 0
            assert k == (num * 400 * (rec["L"] - 60) if i in (0, 1, 60) else 0)
    h = a["hist"].astype("d")
    assert h.shape == (60, 4, 4, 2, 256, 2, 2) and np.isfinite(h).all()
    assert h.min() >= 0 and h[..., 0].max() <= 2
    y = h.sum(-1).mean((1, 5)) * 2
    best = np.argmax(y[30:].transpose(1, 2, 0, 3).reshape(4, 2, -1), axis=-1)
    close(a["origin"], np.stack([31 + best // 256, best % 256], axis=-1), 0)
    panel = np.zeros((4, 2, 4, 63), "f")
    for r in range(2):
        rng = np.random.Generator(np.random.PCG64(60000 + r))
        means = np.tile(rng.normal(0, 0.35, 63), (4, 1))
        mom = means * 0
        var = means * 0
        for t in range(60):
            eps = rng.standard_normal((128, 63))
            sigma = 0.35 - 0.25 * t / 59
            for i in range(4):
                val = y[t, i, r]
                row = rows[t * 8 + 2 * i + r]
                assert (
                    row["arm"] == "ABCD"[i]
                    and int(row["gen"]) == t + 1
                    and int(row["rep"]) == r
                    and int(row["L"]) == L
                )
                close(
                    [float(row[k]) for k in ["mean", "best", "sigma"]],
                    [val.mean(), val.max(), sigma],
                )
                j = best[i, r] % 256
                if t == 30 + best[i, r] // 256:
                    panel[i, r, 3] = (
                        means[i] + (1 if j < 128 else -1) * sigma * eps[j % 128]
                    )
                order = np.sort(val)
                rank = (
                    order.searchsorted(val, "left")
                    + order.searchsorted(val, "right")
                    - 1
                ) / 510 - 0.5
                grad = (rank[:128] - rank[128:]) @ eps / 256
                mom[i] = 0.9 * mom[i] + 0.1 * grad
                var[i] = 0.999 * var[i] + 0.001 * grad**2
                means[i] += (
                    0.08
                    * mom[i]
                    / (1 - 0.9 ** (t + 1))
                    / (np.sqrt(var[i] / (1 - 0.999 ** (t + 1))) + 1e-8)
                )
            means[::2, 61:] = 0
            close(means, a["means"][t, :, r], 2e-9)
            if t in (39, 49, 59):
                panel[:, r, (t - 39) // 10] = means
    # The 61-float arms have two zero padding slots on the shared transport.
    panel[::2, :, :, 61:] = 0
    close(panel, a["candidates"], 3e-7)
    return time


def exact(d):
    # Factorized generating function grouped by rank multiplicity.
    import math

    z = sorted((abs(v), v > 0) for v in d if v)
    n = len(z)
    i = pos = 0
    poly = [1]
    while i < n:
        j = i + 1
        while j < n and z[j][0] == z[i][0]:
            j += 1
        k = i + 1 + j
        pos += k * sum(sign for _, sign in z[i:j])
        u = [0] * (len(poly) + k * (j - i))
        for a in range(j - i + 1):
            c = math.comb(j - i, a)
            for b, v in enumerate(poly):
                u[b + a * k] += v * c
        poly = u
        i = j
    neg = n * (n + 1) - pos
    assert sum(poly) == 2**n
    return (
        n,
        pos / 2,
        neg / 2,
        min(1, 2 * min(sum(poly[: pos + 1]), sum(poly[pos:])) / 2**n),
    )


def stats(rec, p):
    b = p[..., :42].reshape(6, 32, 5, 6, 7)
    a = b[..., :3]
    targets = np.eye(3).repeat(2, axis=0) * np.tile([1, -1], 3)[:, None]
    err = np.linalg.norm(a - targets, axis=-1)
    norm = np.linalg.norm(a, axis=-1)
    close(err, b[..., 4])
    close(
        np.divide((a * targets).sum(-1), norm, out=np.zeros_like(norm), where=norm > 0),
        b[..., 3],
    )
    close((err <= 0.45) & (b[..., 5] == 1), b[..., 6], 0)
    close((p[..., 42] >= 40) & (p[..., 44] == 1), p[..., 45], 0)

    def var(start):
        return rec[..., start : start + 10, 7].mean(-1).mean(2)

    assert (var(50) > 0).all()
    data = [
        b[..., 6].sum((2, 3)),
        b[..., 3].mean((2, 3)),
        b[..., 4:, 6].sum((2, 3)),
        p[..., 45].sum(-1),
        p[..., 42].mean(-1),
        p[:, :, 4, 45],
        rec[..., 3].sum((2, 3)),
        (rec[..., 269, 4] * rec[..., 269, 5]).mean(2),
        var(60) / var(50),
        var(0) / var(50),
    ]
    keys = "hit cosine spin_hit waypoint_pass waypoint_mm_s hex_pass upright K_obs_270 wake_ratio quiet_ratio".split()
    rows = read("paired_holm")
    assert len(rows) == 90
    seed = read("paired_seeds")
    assert len(seed) == 192
    ps = []
    summary = json.loads(Path("results/summary.json").read_text())
    for j, (name, x, den) in enumerate(
        zip(keys, data, [30, 1, 10, 5, 1, 1, 1650, 1, 1, 1])
    ):
        close(np.array([float(v[name]) for v in seed]).reshape(6, 32), x / den)
        for i, arm in enumerate(["A", "B", "C", "D", "B-NoPlastic", "D-NoPlastic"]):
            close(summary["arms"][arm]["mean"][name], x[i].mean() / den)
        A, B, C, D, E, F = x
        contrasts = [
            (-A + B - C + D) / 2,
            (-A - B + C + D) / 2,
            A - B - C + D,
            B - A,
            D - C,
            C - A,
            D - B,
            B - E,
            D - F,
        ]
        for h, u in enumerate(contrasts):
            row = rows[j * 9 + h]
            d = u / den
            assert (
                row["metric"] == name
                and row["contrast"]
                == "free greenhouse interaction B-A D-C C-A D-B B-B_NoPlastic D-D_NoPlastic".split()[
                    h
                ]
            )
            n, plus, minus, pval = exact(d)
            ps.append(pval)
            close(
                [n, plus, minus, pval, d.mean(), np.median(d)],
                [
                    float(row[k])
                    for k in ["n_nonzero", "Wplus", "Wminus", "p", "mean", "median"]
                ],
                1e-14,
            )
    order = np.argsort(ps)
    adj = np.minimum(
        1, np.maximum.accumulate(np.array(ps)[order] * np.arange(90, 0, -1))
    )
    close(np.array([float(r["holm"]) for r in rows])[order], adj, 0)
    close(np.array([int(r["reject"]) for r in rows])[order], adj <= 0.05, 0)
    assert summary["rejected"] == int((adj <= 0.05).sum())

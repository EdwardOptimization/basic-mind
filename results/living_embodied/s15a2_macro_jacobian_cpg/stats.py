from math import comb, sqrt
import numpy as np
import json, csv
from pathlib import Path

P = Path("results")
scenes = ["front", "rear", "gain", "mask40", "mask32"]
arms = ["Full", "FrozenJ", "FrozenMacro", "FrozenBoth", "ShuffledJ"]


def dump(fn, obj):
    (P / fn).write_text(
        json.dumps(
            obj,
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
            default=lambda x: x.item(),
        )
        + "\n"
    )


def save(fn, a):
    with open(P / fn, "w") as f:
        writer = csv.DictWriter(f, a[0].keys())
        writer.writeheader()
        writer.writerows(a)


def wilson(y):
    z = 1.959963984540054
    n = len(y)
    k = int(sum(y))
    d = n + z * z
    return [
        (k + z * z / 2 + i * z * sqrt(k * (1 - k / n) + z * z / 4)) / d for i in (-1, 1)
    ]


def boot(y):
    # Exact discrete distribution of the sum of 8 sampled seed totals.
    p = np.bincount(y.sum(0), minlength=5) / y.shape[1]
    q = [1.0]
    for _ in y.T:
        q = np.convolve(q, p)
    return list(np.searchsorted(np.cumsum(q), [0.025, 0.975]) / y.size)


def mc(w, l):
    return min(
        1.0, 2 * sum(comb(w + l, k) for k in range(min(w, l) + 1)) / 2 ** (w + l)
    )


def signed(z):
    z = z[z != 0]
    a = abs(z)
    r = np.array([1 + (a < x).sum() + (a <= x).sum() for x in a], int)
    d = np.array([1], np.int64)
    for j in r:
        d = np.pad(d, (j, 0)) + np.pad(d, (0, j))
    m = min(r[z > 0].sum(), r[z < 0].sum())
    return min(1.0, 2 * int(sum(d[: m + 1])) / 2 ** len(r))


def calc(a):
    rows = a["rows"].reshape(5, 5, 8, 330, 12)
    up = rows[..., 2].min(axis=-1) > 0
    speed = rows[:, :, :, 270:300, 0].mean(-1)
    cap = rows[:, :, :, 270:300, 1].sum(-1).astype(int)
    ok = up & (speed >= 40)
    sensitive = ok & (cap >= 1)
    z = {}
    for i, k in enumerate(arms):
        z[k] = {}
        for j, s in enumerate(scenes + ["core"]):
            sl = slice(0, 4) if j == 5 else j
            q = ok[i, sl]
            z[k][s] = dict(
                n=q.size,
                success=q.sum(),
                rate=q.mean(),
                with_capture=sensitive[i, sl].sum(),
                upright=up[i, sl].sum(),
                mean=speed[i, sl].mean(),
                ci95=boot(q) if j == 5 else wilson(q),
            )
    paired = []
    for j, s in enumerate(scenes[:4]):
        for i, name in enumerate(arms[1:], 1):
            w = int((ok[0, j] & ~ok[i, j]).sum())
            l = int((~ok[0, j] & ok[i, j]).sum())
            for test, p in [
                ("McNemar", mc(w, l)),
                ("Wilcoxon", signed(speed[0, j] - speed[i, j])),
            ]:
                paired.append(
                    dict(scene=s, control=name, wins=w, losses=l, test=test, p=p)
                )
    h = 0
    for i, d in enumerate(sorted(paired, key=lambda x: x["p"])):
        h = max(h, min(1.0, d["p"] * (len(paired) - i)))
        d["holm"] = h
    healthy = {}
    for name, j in [("Quad8", 0), ("Crawler6", 3)]:
        r = rows[0, j]
        healthy[name] = dict(
            upright=(r[:, :60, 2].min(1) > 0).sum(),
            health=r[:, 10:30, 0].mean(),
            storm=r[:, 30:60, 0].mean(),
        )
    count = [z[k]["core"]["success"] for k in arms]
    return dict(split="dev", arms=z, healthy=healthy, core_counts=count, paired=paired)


def metric(X):
    return 0.5 * np.linalg.slogdet(np.eye(len(X)) + 100 * X @ X.T)[1] / np.log(2)


def cosine(x, y):
    return (x * y).sum() / max(1e-30, np.linalg.norm(x) * np.linalg.norm(y))


def tables(a):
    records = []
    diagnostics = []
    for ix, (seed, s, i, _) in enumerate(a["tasks"]):
        r = a["rows"][ix]
        e = a["extra"][ix]
        meta = dict(seed=int(seed) + 8001, scene=scenes[s], arm="S15A2-" + arms[i])
        v = r[270:300, 0].mean()
        caps = int(r[270:300, 1].sum())
        up = r[:, 2].min() > 0
        rec = dict(
            **meta,
            upright=int(up),
            min_up=r[:, 2].min(),
            substep_min=e[1],
            health_up=int(r[:60, 2].min() > 0),
            healthy=r[10:30, 0].mean(),
            storm=r[30:60, 0].mean(),
            early=r[60:90, 0].mean(),
            late=r[240:270, 0].mean(),
            pure=v,
            repair=r[300:, 0].mean(),
            captures=caps,
            success=int(up and v >= 40),
            sensitive=int(up and v >= 40 and caps > 0),
            p99_ms=e[0],
            checks=int(e[2]),
            J_writes=int(e[3]),
            M_writes=int(e[4]),
        )
        for j, k in enumerate(
            [
                "horizontal",
                "vx",
                "vy",
                "yaw",
                "forward_cmd",
                "turn_cmd",
                "bound_cmd",
                "cos_theta",
                "abs_yaw",
            ],
            3,
        ):
            rec[k] = r[270:300, j].mean()
        records.append(rec)
        if i:
            continue
        for t, d in zip(a["ts"], a["diag"][ix]):
            J, H = d[:96].reshape(2, 6, 8)
            M = d[96:108].reshape(3, 4)
            raw = d[108:156].reshape(6, 8)
            diagnostics.append(
                dict(
                    **meta,
                    t=t,
                    D_body=metric(J),
                    D_raw=metric(raw),
                    D_H=metric(H),
                    E_macro=metric(M[:, 1:]),
                    birth_mean=d[156:204].sum() / (6 * (8 if s < 3 else 6)),
                    birth_max=d[156:204].max(),
                    cos_J=cosine(J, H),
                    cos_raw=cosine(raw, H),
                    d0_x=M[0, 0],
                    d0_y=M[1, 0],
                    d0_yaw=M[2, 0],
                )
            )
    return records, diagnostics

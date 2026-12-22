"""Deterministic tables from FP64 records. No training or selection."""

import runtime
from pathlib import Path
import csv, json
import numpy as np
from pipeline import arms, fields, directions, dump, loadgenes, check

contrasts = [
    "GeneralDyn",
    "ScaleFree",
    "Interaction",
    "B-A",
    "C-A",
    "D-A",
    "D-B",
    "D-C",
    "A-A_NoPlastic",
    "D-D_NoPlastic",
]
metrics = [
    "hit6",
    "cos6",
    "spin_cos",
    "hold_err",
    "waypoint_pass",
    "waypoint_mm_s",
    "Hex12_pass",
    "upright",
    "K_obs_270",
    "wake_ratio",
]
units = {"hit6": 30, "waypoint_pass": 5, "Hex12_pass": 1, "upright": 1650}
body = ["Quad8"] * 3 + ["Crawler6", "Hex12"]
masks = [10, 160, 0, 40, 170]
widths = [8, 8, 8, 6, 12]


def differences(x, m):
    den = units.get(m, 1)
    if m in units:
        x = np.rint(x * den).astype("i")
    a, b, c, d, ap, dp = x
    return (
        np.array(
            [
                ((c + d) - (a + b)) / 2,
                ((b + d) - (a + c)) / 2,
                (d - c) - (b - a),
                b - a,
                c - a,
                d - a,
                d - b,
                d - c,
                a - ap,
                d - dp,
            ]
        )
        / den
    )


def exact(d):
    d = d[d != 0]
    x = np.abs(d)
    ranks = 1 + (x[:, None] < x).sum(0) + (x[:, None] <= x).sum(0)
    # rank doubled = 1 + #strictly smaller + #no larger
    w = int(ranks[d > 0].sum())
    v = int(ranks.sum()) - w
    freq = np.array([1], dtype=np.int64)
    for r in ranks:
        freq = np.pad(freq, (0, r)) + np.pad(freq, (r, 0))
    return (
        len(d),
        w / 2,
        v / 2,
        min(1.0, float(2 * freq[: min(v, w) + 1].sum() / 2 ** len(d))),
    )


def holm(seed):
    rows = []
    for m in metrics:
        for k, d in zip(contrasts, differences(seed[m], m)):
            n, w, v, p = exact(d)
            rows.append(
                dict(
                    metric=m,
                    contrast=k,
                    n=32,
                    nonzero=n,
                    mean_delta=d.mean(),
                    median_delta=np.median(d),
                    Wplus=w,
                    Wminus=v,
                    p_exact=p,
                )
            )
    adj = 0.0
    for i, r in enumerate(sorted(rows, key=lambda r: r["p_exact"])):
        adj = min(1.0, max(adj, (len(rows) - i) * r["p_exact"]))
        r.update(p_holm=adj, reject=int(adj <= 0.05))
    return rows


def spectrum():
    res = {}
    for name, g in zip("CD", loadgenes()[2:]):
        b = 2 * np.tanh(0.5 * g.astype("d"))
        W = 0.6 * b[48:112].reshape(8, 8)
        alpha = 0.04 + 0.94 * (0.5 + 0.5 * np.tanh(b[-8:]))
        J = np.eye(8) + alpha[:, None] * (W - np.eye(8))
        target = res[name] = dict(alpha=alpha.tolist(), W_rec=W.tolist(), J0=J.tolist())
        for key, M in [("W", W), ("J", J)]:
            z = np.linalg.eigvals(M)
            target[key] = dict(
                values=[[x.real, x.imag, abs(x)] for x in z],
                radius=max(abs(z)),
                real=int(sum(abs(z.imag) < 1e-10)),
                outside=int(sum(abs(z) > 1)),
            )
    return res


def derive(rec, P):
    R = P[..., :42].reshape(6, 32, 5, 6, 7)
    S = P[..., 49:70].reshape(6, 32, 5, 3, 7)

    def energy(lo, hi):
        return rec[..., lo:hi, 7].mean(-1)

    vals = dict(
        hit6=R[..., 6].mean(-1),
        cos6=R[..., 3].mean(-1),
        spin_cos=R[..., 4:, 3].mean(-1),
        hold_err=P[..., 70],
        waypoint_pass=P[..., 45],
        waypoint_mm_s=P[..., 42],
        upright=rec[..., 3].mean(-1),
        K_obs_270=rec[..., 269, 4] * rec[..., 269, 5],
        storm=rec[..., 20:40, 3].min(-1),
        pre=energy(50, 60),
        wake=energy(60, 70),
        injured=energy(290, 300),
        repaired=energy(300, 330),
        captures=P[..., 43],
        waypoint_up=P[..., 44],
        forward_cos=S[..., 0, 3],
        backward_cos=S[..., 2, 3],
        switch_hit=S[..., 0, 6] * S[..., 2, 6],
        hold_up=S[..., 1, 5],
    )
    seed = {k: v.mean(-1) for k, v in vals.items()}
    seed.update(
        Hex12_pass=P[:, :, 4, 45],
        Hex12_mm_s=P[:, :, 4, 42],
        Hex12_captures=P[:, :, 4, 43],
        wake_ratio=seed["wake"] / seed["pre"],
        repair_ratio=seed["repaired"] / seed["injured"],
    )
    assert all(np.isfinite(x).all() for x in seed.values())
    return vals, seed, R, S


def tables(rec, P):
    vals, seed, R, S = derive(rec, P)
    rows = {
        k: []
        for k in [
            "blind_coverage",
            "blind_ondemand",
            "blind_zeroshot_waypoint",
            "blind_stop_hold",
            "w_dq_xray",
        ]
    }
    for i in np.ndindex(6, 32, 5):
        a, s, f = i
        h = dict(arm=arms[a], seed=8101 + s, arena=fields[f])
        p = P[i]
        v = {k: x[i] for k, x in vals.items()}
        rows["blind_coverage"].append(
            dict(
                **h,
                **v,
                rho270=rec[i][269, 4],
                V270=rec[i][269, 5],
                wake_ratio=v["wake"] / v["pre"],
                repair_ratio=v["repaired"] / v["injured"],
            )
        )
        rows["blind_zeroshot_waypoint"].append(
            dict(**h, mm_s=p[42], captures=int(p[43]), up=int(p[44]), passed=int(p[45]))
        )
        for name, t in zip(directions, R[i]):
            rows["blind_ondemand"].append(
                dict(
                    **h,
                    direction=name,
                    x=t[0],
                    y=t[1],
                    spin=t[2],
                    cos=t[3],
                    err=t[4],
                    up=int(t[5]),
                    hit=int(t[6]),
                )
            )
        transition = dict(**h, hold_mm_s=p[70], switch_hit=int(v["switch_hit"]))
        for phase, t in zip(["forward", "hold", "backward"], S[i]):
            for key, x in zip(["x", "y", "spin", "cos", "err", "up", "hit"], t):
                if key != "cos" or phase != "hold":
                    transition[phase + "_" + key] = x
        rows["blind_stop_hold"].append(transition)
        if a in (1, 3):
            for j in range(widths[f]):
                status = (
                    "broken"
                    if masks[f] >> j & 1
                    else ("weakened" if f == 2 and j % 2 else "live")
                )
                rows["w_dq_xray"].append(
                    dict(
                        **h,
                        body=body[f],
                        joint=j,
                        status270=status,
                        w60=p[71 + j],
                        w270=p[83 + j],
                        delta=p[83 + j] - p[71 + j],
                    )
                )
    rows["paired_holm"] = holm(seed)
    summary = {}
    for i, a in enumerate(arms):
        s = summary[a] = {k: float(x[i].mean()) for k, x in seed.items()}
        s.update(
            direction_cos=R[i, ..., 3].mean((0, 1)).tolist(),
            direction_hit=R[i, ..., 6].mean((0, 1)).tolist(),
            arenas={
                f: {k: float(x[i, :, j].mean()) for k, x in vals.items()}
                for j, f in enumerate(fields)
            },
        )
        if a in "BD":
            xr = [x for x in rows["w_dq_xray"] if x["arm"] == a]
            groups = {}
            for b in ["all", "Quad8", "Crawler6", "Hex12"]:
                for status in ["all", "live", "broken", "weakened"]:
                    g = [
                        x
                        for x in xr
                        if (b == "all" or x["body"] == b)
                        and (status == "all" or x["status270"] == status)
                    ]
                    if not g:
                        continue
                    z = groups[b + "_" + status] = {"count": len(g)}
                    for k in ("w60", "w270", "delta"):
                        v = np.array([x[k] for x in g])
                        z[k] = dict(
                            mean=v.mean(),
                            median=np.median(v),
                            q25=np.quantile(v, 0.25),
                            q75=np.quantile(v, 0.75),
                            negative=(v < 0).mean(),
                        )
            s["damping"] = groups
    return rows, dict(
        arms=summary,
        eigen=spectrum(),
        holm=dict(
            family=100,
            alpha=0.05,
            rejections=sum(r["reject"] for r in rows["paired_holm"]),
            n=32,
        ),
        directions=directions,
    )


def main():
    check("frozen", "native", "stage2", "champion")
    rows, s = tables(np.load("tmp/records.npy"), np.load("raw/blind.npz")["probe"])
    for k, data in rows.items():
        with open("results/" + k + ".csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    dump("results/summary.json", s)
    dump("results/w_rec_eigenvalues.json", s["eigen"])


if __name__ == "__main__":
    main()

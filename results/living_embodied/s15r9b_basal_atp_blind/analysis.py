"""Read-only reductions of native life records and the three probes."""

import runtime
import csv, json
from pathlib import Path
import numpy as np
import integrity as p
import design as d
from inference import family
from design import groups, arenas, windows, widths, masks


def ratio(x, y):
    return float(x / y) if y else None


def tables(rec, P):
    V = lambda j: rec[..., j].mean(-1)
    six = P[..., :42].reshape(9, 32, 5, 6, 7)
    vals = dict(
        waypoint_pass=P[..., 45],
        waypoint_mm_s=P[..., 42],
        cos6=six[..., 3].mean(-1),
        hit6=six[..., 6].mean(-1),
        ATP_active=V(19) - 0.70,
        sum_p2=V(8),
        sigma2=V(7),
        remodel_late=rec[..., 220:300, 22].mean(-1),
        blind_td_share=V(49) / V(20),
        blind_mod_share=V(51) / V(50),
        atp_total=V(19),
        col=V(21),
        remodel=V(22),
        dither=V(24),
        p_max=V(9),
        sigma=V(43),
        action2=V(52),
        norm_V=V(23),
        abs_V=V(48),
        abs_td=V(20),
        abs_mod=V(50),
        injured_mm_s=P[..., 95],
        repaired_mm_s=P[..., 96],
        upright=V(3),
        forward_cos=P[..., 52],
        stop_mm_s=P[..., 70],
        reverse_cos=P[..., 66],
        wake_ratio=rec[..., 60:70, 7].mean(-1) / rec[..., 50:60, 7].mean(-1),
    )
    seed = {k: x.mean(-1) for k, x in vals.items()}
    seed.update(Hex12_pass=P[:, :, 4, 45], Hex12_mm_s=P[:, :, 4, 42])
    assert all(np.isfinite(x).all() for x in seed.values())
    rows = {
        k: []
        for k in [
            "paired_seeds",
            "atp_xray",
            "w_dq_xray",
            "sparse_td_xray",
            "by_arena",
            "by_life",
            "td_windows",
        ]
    }
    rows["paired_holm"] = family(seed)
    summary = {}
    genes = p.genes()
    for a, name in enumerate(groups):
        hz = 50 if a < 5 else 5
        label = dict(group=name, hz=hz)
        for s in range(32):
            rows["paired_seeds"].append(
                dict(**label, seed=8101 + s, **{k: x[a, s] for k, x in seed.items()})
            )
            for f, field in enumerate(arenas):
                rows["by_life"].append(
                    dict(
                        **label,
                        seed=8101 + s,
                        arena=field,
                        **{k: x[a, s, f] for k, x in vals.items()},
                    )
                )
        for f, field in enumerate(arenas):
            rows["by_arena"].append(
                dict(
                    **label,
                    arena=field,
                    **{k: x[a, :, f].mean() for k, x in vals.items()},
                )
            )
        z = summary[name] = {k: float(x[a].mean()) for k, x in seed.items()}
        b = 2 * np.tanh(0.5 * genes["ABC".index(name[0])].astype("d"))
        gate = lambda u: 0.5 + 0.5 * np.tanh(u)
        z.update(
            trace=0.48 + 0.51 * gate(0.64 + b[34]),
            lr=0.002 + 0.148 * gate(b[68]),
            gamma=0.96 * gate(b[69]),
            beta=0.18 + 3.9 * gate(b[46]),
            blind_td_pooled=ratio(V(49)[a].sum(), V(20)[a].sum()),
            blind_mod_pooled=ratio(V(51)[a].sum(), V(50)[a].sum()),
            passed=int(P[a, ..., 45].sum()),
            Hex12_passed=int(P[a, :, 4, 45].sum()),
        )
        r = rec[a]
        z["wake_ratio_pooled"] = ratio(
            r[:, :, 60:70, 7].mean(), r[:, :, 50:60, 7].mean()
        )
        z["late_early_remodel"] = ratio(z["remodel_late"], r[:, :, 70:150, 22].mean())
        for win, (lo, hi) in windows.items():
            m = r[:, :, lo:hi].mean((0, 1, 2))
            stamp = dict(**label, window=win, start=lo, end=hi)
            rows["atp_xray"].append(
                dict(
                    **stamp,
                    ATP_total=m[19],
                    ATP_active=m[19] - 0.7,
                    atp_col=m[21],
                    atp_remodel=m[22],
                    atp_dither=m[24],
                    remodel_x40=40 * m[22],
                    dither_x12=12 * m[24],
                    sum_p2=m[8],
                    p_max=m[9],
                    sigma=m[43],
                    sigma2=m[7],
                    action2=m[52],
                    SNR=ratio(m[52], m[7]),
                    wake_ratio=z["wake_ratio"],
                    wake_ratio_pooled=z["wake_ratio_pooled"],
                    late_early_remodel=z["late_early_remodel"],
                )
            )
            rows["td_windows"].append(
                dict(
                    **stamp,
                    E=m[17],
                    norm_V=m[23],
                    abs_V=m[48],
                    abs_td=m[20],
                    blind_td=m[49],
                    blind_td_pooled=ratio(m[49], m[20]),
                    abs_mod=m[50],
                    blind_mod=m[51],
                    blind_mod_pooled=ratio(m[51], m[50]),
                )
            )
            for f, (n, mask) in enumerate(zip(widths, masks)):
                for cut in [False, True]:
                    joints = [j for j in range(n) if bool(mask >> j & 1) == cut]
                    if not joints:
                        continue
                    w = r[:, f, lo:hi, 29 : 29 + n][:, :, joints]
                    rows["w_dq_xray"].append(
                        dict(
                            **stamp,
                            arena=arenas[f],
                            cohort="severed" if cut else "live",
                            currently_severed=int(cut and 60 <= lo < 300),
                            joints=len(joints),
                            mean=w.mean(),
                            mean_abs=abs(w).mean(),
                            rms=np.sqrt(np.mean(w * w)),
                            end_weight=w[:, -1].mean(),
                            end_abs=abs(w[:, -1]).mean(),
                        )
                    )
    for name, z in summary.items():
        i = name[0]
        for metric in d.nav:
            z["retention_" + metric] = (
                ratio(summary[i + "-5Hz"][metric], summary[i][metric])
                if "Plastic" not in name
                else None
            )
        row = dict(group=name, hz=50 if groups.index(name) < 5 else 5)
        for k in [
            "trace",
            "lr",
            "gamma",
            "norm_V",
            "abs_V",
            "abs_td",
            "abs_mod",
            "blind_td_share",
            "blind_mod_share",
            "blind_td_pooled",
            "blind_mod_pooled",
        ] + [k for k in z if k.startswith("retention")]:
            row[k] = z[k]
        rows["sparse_td_xray"].append(row)
    return rows, dict(
        groups=summary,
        holm=dict(
            family=74,
            tested=74,
            missing=0,
            alpha=0.05,
            rejections=sum(r["reject"] for r in rows["paired_holm"]),
        ),
    )


def save(rec, probe, target):
    tab, s = tables(rec, probe)
    for name, records in tab.items():
        with open(target / (name + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    p.dump(target / "summary.json", s)
    return [target / (k + ".csv") for k in tab] + [target / "summary.json"]


if __name__ == "__main__":
    p.check("sources", "frozen", "champion", "stage2")
    save(np.load("raw/records.npy"), np.load("raw/probe.npy"), Path("results"))

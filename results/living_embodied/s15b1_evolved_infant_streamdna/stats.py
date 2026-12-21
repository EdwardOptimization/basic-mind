"""All dev endpoints from second-resolution records. No environment calls."""

import csv
import io
import json
import numpy as np
from scipy.stats import binomtest, wilcoxon
from evolve import R, F, check

ARMS = ["Infant-StreamDNA", "Infant-NoPlastic", "Random-InfantDNA"]
FIELDS = ["front10", "rear160", "gain03", "mask40"]
LABELS = ["双前膝", "双后膝", "膝增益", "断连 40"]


def table(records):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def dump(x):
    return (
        json.dumps(
            x, ensure_ascii=False, indent=2, default=lambda z: z.item(), allow_nan=False
        )
        + "\n"
    )


def derived(x):
    v = x[:, :, 0] * 20
    ok = np.logical_and.accumulate(x[:, :, 2] > 0, axis=1)
    read = v[:, 270:300].mean(1)
    hits = x[:, 270:300, 1].sum(1).astype(int)
    success = ok[:, -1] & (read >= 40)
    result = dict(
        up60=ok[:, 59],
        up270=ok[:, 269],
        up300=ok[:, 299],
        upright=ok[:, -1],
        success=success,
        with_capture=success & (hits > 0),
        captures=hits,
        health=v[:, 10:30].mean(1),
        storm=v[:, 30:60].mean(1),
        adapt=v[:, 60:270].mean(1),
        read=read,
        repair=v[:, 300:].mean(1),
        read_xy=x[:, 270:300, 9].mean(1) * 1000,
        read_up=x[:, 270:300, 7].mean(1),
        read_beta=x[:, 270:300, 10].mean(1),
        read_intact=(50 * x[:, 270:300, 11] / x[:, 270:300, 13]).mean(1),
        read_impaired=(50 * x[:, 270:300, 12] / x[:, 270:300, 14]).mean(1),
        beat_sq60=x[:, 59, 15],
        balance_sq60=x[:, 59, 16],
        beat_sq_read=x[:, 270:300, 15].mean(1),
        balance_sq_read=x[:, 270:300, 16].mean(1),
        balance_sq_end=x[:, -1, 16],
        min_up=x[:, :, 2].min(1),
        min_substep=x[:, :, 3].min(1),
        torque=x[:, :, 8].max(1),
        checks=x[:, :, 4].sum(1).astype(int),
    )
    return result


def compare(y):
    pairs = []
    for arm in [1, 2]:
        for k in range(5):
            a = np.arange(8 * k, 8 * k + 8) if k < 4 else np.arange(32)
            b = a + arm * 32
            x, z = y["success"][a], y["success"][b]
            d = y["read"][a] - y["read"][b]
            w, loss = int((x & ~z).sum()), int((~x & z).sum())
            pairs.append(
                dict(
                    reference=ARMS[arm],
                    field=FIELDS[k] if k < 4 else "all_descriptive",
                    wins=w,
                    losses=loss,
                    both=int((x & z).sum()),
                    neither=int((~x & ~z).sum()),
                    net=w - loss,
                    delta_read=float(d.mean()),
                    median_delta_read=float(np.median(d)),
                    mcnemar=binomtest(w, w + loss).pvalue
                    if k < 4 and w + loss
                    else (1.0 if k < 4 else ""),
                    wilcoxon=wilcoxon(d, method="exact").pvalue
                    if k < 4 and d.all() and len(set(abs(d))) == 8
                    else ("" if k == 4 else exact_signed_p(d)),
                )
            )
    tests = [
        (p, key)
        for p in pairs
        if p["field"] != "all_descriptive"
        for key in ("mcnemar", "wilcoxon")
    ]
    adj = 0.0
    for i, (p, key) in enumerate(sorted(tests, key=lambda t: t[0][t[1]])):
        adj = max(adj, min(1.0, (len(tests) - i) * p[key]))
        p[key + "_holm"] = adj
    for p in pairs:
        for key in ("mcnemar_holm", "wilcoxon_holm"):
            p.setdefault(key, "")
    return pairs


def exact_signed_p(d):
    from scipy.stats import rankdata
    from itertools import product

    d = d[d != 0]
    r = rankdata(abs(d))
    return float(
        np.mean(
            [
                abs(r @ np.asarray(z)) >= abs(r @ np.sign(d))
                for z in product([-1, 1], repeat=len(r))
            ]
        )
    )


def summarize(y, i):
    idx = slice(i * 32, i * 32 + 32)

    def pack(index):
        part = {
            k: int(t[index].sum()) if t.dtype.kind in "biu" else float(t[index].mean())
            for k, t in y.items()
        }
        live = y["upright"][index]
        part["upright_read"] = (
            float(y["read"][index][live].mean()) if live.any() else None
        )
        part["fast_count"] = int((y["read"][index] >= 40).sum())
        return part

    return {
        "all": pack(idx),
        "fields": {
            name: pack(slice(i * 32 + 8 * k, i * 32 + 8 * k + 8))
            for k, name in enumerate(FIELDS)
        },
    }


def produce(write=False):
    check("dev")
    with np.load(R / "dev.npz") as data:
        x, h, t = data["rows"], data["digest"], data["latency"]
    y = derived(x)
    pairs = compare(y)
    records = []
    for i, a in enumerate(x):
        fall = np.flatnonzero(a[:, 21])
        end = fall[0] if fall.size else 330
        records.append(
            dict(
                arm=ARMS[i // 32],
                field=FIELDS[i // 8 % 4],
                seed=8001 + i % 8,
                **{
                    k: int(z[i]) if z.dtype.kind in "biu" else float(z[i])
                    for k, z in y.items()
                },
                first_fall_s=a[end, 21] / 50 if end < 330 else "",
                prefall_balance_sq=a[end - 1, 16] if end else "",
                peak_balance_sq_before_fall=a[:end, 16].max() if end else "",
                p99_ms=t[i],
                sha256=h[i].tobytes().hex(),
            )
        )
    arms = {arm: summarize(y, i) for i, arm in enumerate(ARMS)}
    full, no, rnd = [arms[arm]["all"]["success"] for arm in ARMS]
    health = {
        body: {
            "up60": int(y["up60"][i : i + 8].sum()),
            "mm_s": float(y["health"][i : i + 8].mean()),
        }
        for i, body in [(0, "Quad8"), (24, "Crawler6")]
    }
    gates = {
        **{b + "_up": v["up60"] >= 7 for b, v in health.items()},
        **{b + "_speed": v["mm_s"] >= 80 for b, v in health.items()},
        "core": full >= 24,
        "gain_vs_frozen": full - no >= 6,
        "gain_vs_random": full - rnd >= 12,
    }
    with np.load(R / "training.npz") as tr, np.load(R / "selection.npz") as sel:
        train = dict(
            generations=len(tr["secs"]),
            lives=tr["genes"].shape[0] * 128,
            short=int((tr["secs"] == 180).sum()),
            long=int((tr["secs"] == 330).sum()),
            selection_lives=len(sel["c"]),
            winner=str(tr["tags"][int(sel["best"])]),
            wall_s=float(sel["wall"]),
        )
        selection = []
        for i, (name, v) in enumerate(zip(tr["tags"], sel["values"])):
            c = sel["c"][32 * i : 32 * i + 32]
            selection.append(
                dict(
                    candidate=str(name),
                    mean_fitness=v,
                    selected=int(i == int(sel["best"])),
                    up60=int(c[:, 5].sum()),
                    upright=int(c[:, 7].sum()),
                    success=int(c[:, 8].sum()),
                    quad_health=c[:8, 0].mean(),
                    crawler_health=c[24:, 0].mean(),
                    read=c[:, 3].mean(),
                )
            )
    summary = dict(
        stage="S1.5-B1",
        training=train,
        payload_bytes=240,
        file_bytes=F.stat().st_size,
        gate1=dict(
            health=health,
            net_vs_no=full - no,
            net_vs_random=full - rnd,
            criteria=gates,
            science_pass=all(gates.values()),
        ),
        arms=arms,
        blind_opened=False,
        gate2=None,
    )
    files = {
        "per_seed.csv": table(records),
        "paired.csv": table(pairs),
        "summary.json": dump(summary),
        "selection.csv": table(selection),
    }
    for name, s in files.items():
        if write:
            (R / name).write_text(s)
        else:
            assert (R / name).read_text() == s, name
    return summary


if __name__ == "__main__":
    print(dump(produce(True)["gate1"]))

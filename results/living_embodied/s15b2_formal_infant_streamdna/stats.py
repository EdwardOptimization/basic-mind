"""All dev endpoints from second-resolution records. No environment calls."""

from itertools import combinations
from math import comb
from scipy.stats import rankdata
import csv
import io
import json
import numpy as np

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


def wilson(k, n):
    from scipy.stats import norm

    z = norm.ppf(0.975)
    mid = k + z * z / 2
    rad = z * np.sqrt(k * (1 - k / n) + z * z / 4)
    return [max(0.0, (mid - rad) / (n + z * z)), min(1.0, (mid + rad) / (n + z * z))]


def signflip(d, ranks):
    # Two-sided conditional distribution, integer multiplicities, including ties.
    d = d[d != 0]
    if not len(d):
        return 1.0
    weights = (rankdata(abs(d)) * 2 if ranks else abs(d)).astype(int)
    bound = min(weights[d > 0].sum(), weights[d < 0].sum())
    count = [1] + [0] * bound
    for w in weights:
        for i in range(bound, w - 1, -1):
            count[i] += count[i - w]
    return min(1.0, 2 * sum(count) / 2 ** len(d))


def analyze(split, arms, fields, n, rows):
    # Values keyed by (arm, field, seed), no positional joins across arms.
    store = {(z["arm"], z["field"], z["seed"]): z for z in rows}
    seeds = sorted(set(z["seed"] for z in rows))
    assert len(store) == len(rows) == len(arms) * len(fields) * n and len(seeds) == n

    def array(name):
        return np.array(
            [[[store[a, f, s][name] for s in seeds] for f in fields] for a in arms]
        )

    v = array("read")
    up = array("upright")
    assert np.isfinite(v).all()
    pack = {a: {} for a in arms}
    pairs = []
    for mode, key in [("main", "success"), ("strict", "with_capture")]:
        passed = array(key).astype(int)
        groups = {f: (passed[:, k], v[:, k], up[:, k]) for k, f in enumerate(fields)}

        def combined(x, op):
            return op(x[:, :4], axis=1)

        groups["core_pooled"] = tuple(
            x[:, :4].reshape(len(arms), -1) for x in (passed, v, up)
        )
        groups["core_all4"] = (
            combined(passed, np.min),
            combined(v, np.mean),
            combined(up, np.min),
        )
        for field, (b, r, u) in groups.items():
            for i, a in enumerate(arms):
                k = int(b[i].sum())
                record = pack[a].setdefault(
                    field, dict(n=len(b[i]), read=r[i].mean(), upright=int(u[i].sum()))
                )
                record[key] = k
                record[key + "_ci95"] = wilson(k, len(b[i]))
            for i, j in combinations(range(len(arms)), 2):
                d = b[i] - b[j]
                dv = r[i] - r[j]
                win, loss = int(sum(d > 0)), int(sum(d < 0))
                m = win + loss
                p = min(
                    1.0, 2 * sum(comb(m, k) for k in range(min(win, loss) + 1)) / 2**m
                )
                rec = dict(
                    split=split,
                    mode=mode,
                    arm=arms[i],
                    reference=arms[j],
                    field=field,
                    n=len(d),
                    wins=win,
                    losses=loss,
                    both=int((b[i] * b[j]).sum()),
                    neither=int(((1 - b[i]) * (1 - b[j])).sum()),
                    net=win - loss,
                    delta_read=dv.mean(),
                    median_delta_read=np.median(dv),
                    mcnemar=p,
                    wilcoxon=signflip(dv, True),
                    cluster=signflip(d.reshape(4, n).sum(0), False)
                    if field == "core_pooled"
                    else "",
                )
                pairs.append(rec)
    tests = [
        (p, k) for p in pairs for k in ("mcnemar", "wilcoxon", "cluster") if p[k] != ""
    ]
    adj = 0.0
    for rank, (p, k) in enumerate(sorted(tests, key=lambda t: t[0][t[1]])):
        adj = min(1.0, max(adj, p[k] * (len(tests) - rank)))
        p[k + "_holm"] = adj
    for p in pairs:
        for k in ("mcnemar", "wilcoxon", "cluster"):
            p.setdefault(k + "_holm", "")
        p["family_size"] = len(tests)
    return pack, pairs


def dev_records():
    check("dev")
    with np.load(R / "dev.npz") as d:
        x, h, t = d["rows"], d["digest"], d["latency"]
    y = derived(x)
    return [
        dict(
            arm=ARMS[i // 32],
            field=FIELDS[i // 8 % 4],
            seed=8001 + i % 8,
            **{
                k: int(a[i]) if a.dtype.kind in "biu" else float(a[i])
                for k, a in y.items()
            },
            early=x[i, 60:90, 0].mean() * 20,
            late=x[i, 240:270, 0].mean() * 20,
            first_fall_s=next((z / 50 for z in x[i, :, 21] if z), ""),
            p99_ms=t[i],
            sha256=h[i].tobytes().hex(),
        )
        for i in range(96)
    ]


def training():
    with np.load(R / "selection.npz") as sel:
        wall = float(sel["wall"])
    data = list(csv.DictReader((R / "selection.csv").open()))
    repeats = []
    for rep in range(2):
        subset = [z for z in data if z["candidate"].startswith(f"rep{rep}_")]
        ok = [z for z in subset if int(z["eligible"])]
        repeats.append(
            dict(
                rep=rep,
                seed=151011 + rep,
                candidates=len(subset),
                eligible=len(ok),
                winner=max(ok, key=lambda z: float(z["score"]))["candidate"]
                if ok
                else None,
            )
        )
    winners = [z["candidate"] for z in data if int(z["selected"])]
    return dict(
        repeats=repeats,
        discovered=sum(r["eligible"] > 0 for r in repeats),
        generations_per_rep=200,
        lives=51200,
        selection_lives=len(data) * 32,
        wall_s=wall,
        winner=winners[0] if winners else None,
    )


def develop():
    rows = dev_records()
    arms, pairs = analyze("dev", ARMS, FIELDS, 8, rows)
    full, no, rnd = [arms[a]["core_pooled"]["success"] for a in ARMS]
    health = {}
    for b, i in [("Quad8", 0), ("Crawler6", 24)]:
        health[b] = dict(
            up60=sum(z["up60"] for z in rows[i : i + 8]),
            mm_s=np.mean([z["health"] for z in rows[i : i + 8]]),
        )
    gates = {
        **{b + "_up": v["up60"] >= 7 for b, v in health.items()},
        **{b + "_speed": v["mm_s"] >= 80 for b, v in health.items()},
        "core": full >= 24,
        "gain_vs_frozen": full - no >= 6,
        "gain_vs_random": full - rnd >= 12,
    }
    gate = dict(
        health=health,
        net_vs_no=full - no,
        net_vs_random=full - rnd,
        criteria=gates,
        science_pass=all(gates.values()),
    )
    summary = dict(
        stage="S1.5-B2",
        training=training(),
        payload_bytes=240,
        file_bytes=F.stat().st_size,
        gate1=gate,
        dev=arms,
        blind_opened=False,
        gate2=None,
    )
    return summary, rows, pairs


def save(name, content, write):
    if write:
        (R / name).write_text(content)
    else:
        assert (R / name).read_text() == content, name


def publish(summary, dev, pairs, blind, write):
    save("dev_per_seed.csv", table(dev), write)
    save(
        "blind_per_seed.csv",
        table(blind)
        if blind
        else "arm,field,seed,upright,read,captures,success,with_capture\n",
        write,
    )
    save("paired_holm.csv", table(pairs), write)
    save("summary.json", dump(summary), write)

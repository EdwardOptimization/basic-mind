from base import *
import csv, json


def write_csv(name, rows, fields=None):
    with open("results/" + name + ".csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=fields or rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def exact(diff):
    from scipy.stats import rankdata, t as student

    d = np.asarray(diff, float)
    n = len(d)
    assert n == 16 and np.all(np.isfinite(d))
    se = d.std(ddof=1) / np.sqrt(n)
    pt = 2 * student.sf(abs(d.mean() / se), n - 1) if se else float(d.mean() == 0)
    nz = d[d != 0]
    r = rankdata(abs(nz)) * 2
    observed = abs(r @ np.sign(nz))
    sums = np.zeros(1)
    for v in r:
        sums = np.concatenate((sums + v, sums - v))
    return float(pt), float(np.mean(abs(sums) >= observed))


def holm(p):
    k = np.argsort(p)
    a = np.empty(len(k))
    a[k] = np.minimum(
        1, np.maximum.accumulate(np.array(p)[k] * np.arange(len(k), 0, -1))
    )
    return a


def contrasts(rows, rear=None):
    from dev import names

    def vector(table, i, m):
        d = {r["seed"]: r[m] for r in table if r["arm"] == names[i]}
        assert sorted(d) == list(range(301, 317) if rear else range(101, 105))
        return np.array([d[s] for s in sorted(d)])

    tests = [
        (1, 1, "late"),
        (1, 1, "cap"),
        (1, 3, "pure"),
        (1, 0, "rise"),
        (2, 2, "late"),
        (2, 2, "cap"),
        (3, 4, "late"),
        (3, 4, "pure"),
        (4, 1, "late"),
        (4, 1, "cap"),
    ]
    out = []
    for group, op, metric in tests:
        table = rear if group == 4 else rows
        r = dict(
            claim=f"C{group}",
            metric=metric,
            against=names[op] if op else "zero",
            n=0,
            mean_diff="",
            p_t="",
            p_w="",
            holm_t="",
            holm_w="",
            supported="",
            status="sealed",
        )
        if table:
            d = vector(table, 0, metric) - (vector(table, op, metric) if op else 0)
            r.update(
                n=len(d),
                mean_diff=d.mean(),
                status="formal" if rear else "descriptive_dev",
            )
            if rear:
                r["p_t"], r["p_w"] = exact(d)
        out.append(r)
    if rear:
        for key in ["t", "w"]:
            for r, p in zip(out, holm([r["p_" + key] for r in out])):
                r["holm_" + key] = p
        for r in out:
            r["supported"] = r["mean_diff"] > 0 and max(r["holm_t"], r["holm_w"]) < 0.05
    return out


def evaluate(rows, evo):
    from dev import names

    def v(metric, i=0):
        return np.array([r[metric] for r in rows if r["arm"] == names[i]])

    good = v("fallen") == 0
    gain = float(evo[-1]["val_pure"]) - float(evo[0]["val_pure"])
    values = dict(
        healthy_min=v("healthy").min(),
        upright_min=v("up").min(),
        updates_max=v("updates").max(),
        storm_total=v("storm").sum(),
        lag_survivors=v("lag")[good].max(initial=0),
        forget_total=v("forget").sum(),
        p99_max=v("p99").max(),
        validation_gain=gain,
        late=v("late").mean(),
        vs_explore=(v("late") - v("late", 1)).mean(),
        vs_random=(v("late") - v("late", 2)).mean(),
        pure=v("pure").mean(),
        rise=v("rise").mean(),
    )
    limits = [450, 1, 0.01, 1, 200, 0, 0.5, 25, 85, 35, 35, 70, 25]
    res = {}
    for (k, x), t in zip(values.items(), limits):
        ok = (
            x < t
            if k == "p99_max"
            else x <= t
            if k in ["updates_max", "storm_total", "lag_survivors", "forget_total"]
            else x >= t
        )
        res[k] = dict(value=float(x), limit=t, passed=bool(ok))
    return res

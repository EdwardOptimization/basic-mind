"""Thirty registered one-sided contrasts. No landscape access, clock optimization or model selection."""

from check134 import *
from pairs5 import ClusterSample, nearest
from fractions import Fraction
import csv

BATTLES = {"solo": PANEL[:3], "pvp": PANEL[3:6]}
NANO = 10**9


def tab(path, rows):
    with Path(path).open("x", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mode(root):
    return load(root / "dispatch/plan.json")["kind"]


def take(root, panel, arm, fields=("summary", "post")):
    kind = mode(root)
    rows = {k: [] for k in fields}
    for i in range(len(slices(kind))):
        loc = root / f"rtx{i}"
        cfg = load(root / "dispatch" / f"chunk{i}.json")["panels"][panel]
        for lo in range(cfg["lo"], cfg["hi"], cfg["step"]):
            with np.load(loc / "small" / piece_name(panel, arm, lo), allow_pickle=False) as packet:
                for name in rows:
                    rows[name].append(packet[name])
    return {name: np.concatenate(groups) for name, groups in rows.items()}


def focal(data, offset=0):
    source = next(iter(data.values()))
    n, p = source.shape[:2]
    assert 0 <= offset < p
    indices = np.arange(n)
    return {name: arr[indices, (indices + offset) % p] for name, arr in data.items()}


def table(root, panel, fields=("summary", "post")):
    x = {}
    for name in arms(panel):
        data = take(root, panel, name, fields)
        if panel[0] == "p" and name == "main":
            for j, k in enumerate(SIX):
                x[k] = focal(data, j)
        else:
            x[name] = focal(data)
    return x


def contrast_matrix(root):
    assert mode(root) in ("sandbox", FORMAL)
    return {p: table(root, p) for p in PANEL}


def s(row, k):
    return row["summary"][:, M[k]].astype("i8").reshape(16, -1)


def y(row, k):
    return row["post"][:, Y[k]].astype("i8").reshape(16, -1)


def annual(x):
    return x.sum(-1, dtype="i8")


def net(row):
    good = s(row, "dead") == 0
    gain = np.maximum(0, s(row, "energy") - 288000) * good
    eq(good, s(row, "energy") > 0)
    eq(gain, s(row, "surplus"))
    return gain


def rate(num, den):
    assert num.shape == den.shape == (16,)
    return [Fraction(int(u), int(v)) if v else None for u, v in zip(num, den)]


def nano(x):
    return [None if v is None else nearest(v.numerator, v.denominator) for v in x]


def ratio_value(q):
    return None if q is None else float(q)


def correction(items, title, v, denom, signal=1):
    assert len(v) == 16
    items.append(dict(name=title, measure=v, denominator=int(denom), activity=int(signal)))


def battle_items(cluster, schedule, items):
    for comp in (MERIT, TARGET):
        for arena, panels in BATTLES.items():
            k = len(net(cluster[panels[0]]["main"])[0])
            for who in comp:
                delta = np.zeros(16, "i8")
                activity = 0
                for p in panels:
                    x = cluster[p]["main"]
                    v = cluster[p][who]
                    assert net(x).shape == net(v).shape == (16, k)
                    delta += annual(net(x) - net(v))
                    if who == "unsynapse":
                        activity += y(x, "post_use").sum()
                    elif who == "scramble_tags":
                        activity += y(v, "post_tag").sum()
                    elif who == "stop":
                        eligible = s(x, "mitosis") - s(v, "mitosis")
                        assert np.all(eligible >= 0)
                        activity += eligible.sum()
                    elif who == "lone":
                        activity += np.count_nonzero(y(v, "post_cell") > y(v, "post_n"))
                    elif who == "noplan":
                        activity += y(x, "post_queries").sum()
                    else:
                        activity += net(x).size
                correction(items, f"{arena}.{who}", delta.tolist(), 3 * k * 240, activity)
    for arena, panels in BATTLES.items():
        d = [Fraction() for _ in range(16)]
        signal = 0
        for p in panels:
            x = cluster[p]["main"]
            b = cluster[p]["unsynapse"]
            planned = length(p) // 32 - schedule[p]["first"].astype("i8").reshape(16, -1) // 32
            num = annual(y(x, "post_1") - y(b, "post_1"))
            den = annual(planned)
            assert np.all(den > 0) and np.all(y(x, "post_first") <= planned)
            for i, z in enumerate(rate(num, den)):
                d[i] += z / 3
            signal += y(x, "post_hit").sum()
        correction(items, arena + ".first", nano(d), NANO, signal)


def structure(cf, label, high, low, var, items, active=1):
    left, right = cf[high], cf[low]
    ok = (s(left, "dead") == 0) & (s(right, "dead") == 0)
    assert np.all(y(left, "end_n")[ok] == 1024) and np.all(y(right, "end_n")[ok] == 1024)

    def raw(group, col):
        return y(group, col)

    def diff(col):
        return annual((raw(left, col) - raw(right, col)) * ok)

    num, scale = {
        "size": (diff("end_c"), 1),
        "connections": (diff("end_e"), 1),
        "cellbytes": (40 * diff("end_c"), 1),
        "edgebytes": (10 * diff("end_e"), 1),
        "expense": (diff("end_lock") + diff("end_paid"), 240),
    }[var]
    den = annual(ok) * 1024 * scale
    title = "comfort." + label
    correction(items, title, nano(rate(num, den)), NANO, active)
    items[-1]["pairs"] = annual(ok).tolist()


def comfort_items(cf, items):
    a, b = cf["turn"], cf["noprune"]
    undamaged = (s(a, "dead") == 0) & (s(b, "dead") == 0)
    cell = annual(y(a, "post_die") * undamaged)
    trim = annual(y(a, "post_shear") * undamaged)
    on = y(a, "post_die").sum()
    link = y(a, "post_shear").sum()
    structure(cf, "size", "complex", "simple", "size", items)
    structure(cf, "connections", "complex", "simple", "connections", items)
    for var, active in (("cellbytes", on), ("edgebytes", on + link), ("expense", on + link)):
        structure(cf, var, "noprune", "turn", var, items, active)

    def r_effect(name, short, signal):
        correction(
            items,
            "comfort." + short,
            annual(net(a) - net(cf[name])).tolist(),
            240 * net(a).shape[1],
            signal,
        )

    r_effect("noprune", "return", on + link)
    structure(cf, "onlyedge", "noedgeprune", "turn", "edgebytes", items, link)
    r_effect("noedgeprune", "edge_return", link)

    def window(x, moment, measure):
        return annual(y(x, moment + "_" + measure) * undamaged)

    records = []
    for j in range(16):
        records.append(
            dict(
                cluster=j,
                pairs=int(annual(undamaged)[j]),
                retired=int(cell[j]),
                trimmed=int(trim[j]),
                turn=int(annual(s(a, "dead") == 0)[j]),
                noprune=int(annual(s(b, "dead") == 0)[j]),
                **{u + "_" + v: int(window(a, u, v)[j]) for u in ["pre", "end"] for v in "nce"},
            )
        )
    return records


def stats(items):
    assert len(items) == 30
    sample = ClusterSample(16, 200000, 134571, 30)
    out = []
    for index, v in enumerate(items):
        raw = v["measure"]
        # Empty strata invalidate the full contrast. The all-zero row in the
        # arithmetic certificate is only a sentinel, never a point estimate.
        valid = None not in raw
        arithmetic = sample.test(raw if valid else [0] * 16, v["denominator"])
        ok = bool(valid and arithmetic["passes"] and v["activity"] > 0)
        out.append(
            dict(
                slot=index + 1,
                label=v["name"],
                observed=valid,
                supported=ok,
                activity=v["activity"],
                clusters=raw,
                pairs=v.get("pairs"),
                **arithmetic,
            )
        )
    assert len({r["label"] for r in out}) == 30
    return out


def decision(tests, turn):
    assert len(turn) == 16

    def passed(i, j):
        return sum(t["supported"] for t in tests[i:j])

    count = lambda k: sum(r[k] for r in turn)

    def shrink(measure):
        return all(r["pairs"] > 0 for r in turn) and count("pre_" + measure) * count("end_n") > count(
            "end_" + measure
        ) * count("pre_n")

    other = dict(
        active_cells=count("retired") > 0,
        active_synapses=count("trimmed") > 0,
        cell_down=shrink("c"),
        edge_down=shrink("e"),
        survival=count("turn") >= count("noprune"),
    )
    return dict(
        passed=passed(0, 30),
        total=30,
        solo=passed(0, 5),
        six=passed(5, 10),
        dual=passed(0, 10) == 10,
        forks=passed(10, 20),
        alias=passed(20, 22),
        scaling=passed(22, 24),
        joint_return=passed(24, 28),
        trigger=other,
        shrink=passed(24, 28) == 4 and all(other.values()),
        edge=passed(28, 30),
        uniform=passed(0, 30) == 30 and all(other.values()),
    )


def evaluate(root, out):
    out.mkdir()
    kind = mode(root)
    panels = contrast_matrix(root)
    numbers = []
    battle_items(panels, {p: read(root, p, kind) for p in PANEL}, numbers)
    change = comfort_items(panels["comfort"], numbers)
    tests = stats(numbers)
    verdict = decision(tests, change)
    verdict.update(kind=kind, logic="v5-30", bank=load(root / "dispatch/chunk0.json")["bank"])
    save(out / "tests.json", tests)
    save(out / "verdict.json", verdict)
    tab(out / "turn.csv", change)
    sheet = []
    for r in tests:
        sheet.append(
            dict(
                id=r["slot"],
                label=r["label"],
                valid=r["observed"],
                hits=r["activity"],
                **{
                    k: r[k] if r["observed"] else None
                    for k in ("mean", "positive", "zero", "negative", "p_ge", "p", "p_corrected", "lower")
                },
                support=r["supported"],
                scale=r["scale"],
                **{f"c{i:02d}": v for i, v in enumerate(r["clusters"])},
            )
        )
    tab(out / "coupled.csv", sheet)
    print("certificates", len(tests), verdict["kind"], sha(out / "tests.json"))


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))

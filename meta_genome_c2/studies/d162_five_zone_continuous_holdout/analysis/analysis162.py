"""Derive readable mechanism ledgers from the committed all-birth blocks. No further arena calls."""

from score162 import *
from collections import Counter
from itertools import chain

BATTLE = [("solo", range(3)), ("pvp", range(3, 6))]


def amount(v):
    return float(np.mean(v, dtype=np.float64) / 240)


def tranche(a):
    q = {k: a[..., i].astype(np.int64) for k, i in INDEX.items()}
    pre = np.where(q["PRE_CASH"] > 0, q["PRE_CASH"], q["CASH"]) - 620 * 240
    net = q["CASH"] - 620 * 240
    clawback = q["R"] - net
    assert (clawback >= 0).all()
    side = {
        k: amount(q[k])
        for k in [
            "R",
            "EARLY",
            "LAST",
            "PAIN",
            "RENT",
            "CONSTRUCTION",
            "WIRING",
            "MOTION",
        ]
    }
    side.update(clip=amount(clawback), pre_net=amount(pre), post_net=amount(net - pre))
    assert abs(side["R"] - side["pre_net"] - side["post_net"] - side["clip"]) < 1e-7
    return side


def decompose(db, tests, target):
    rows = []
    for field, ps in BATTLE:
        for label in [*RIVAL, *CUT]:
            sets = [
                (
                    db.matched[p, label] if label in RIVAL else db.panels[p]["main"],
                    db.panels[p][label],
                )
                for p in ps
            ]
            assert all(x.shape == y.shape for x, y in sets)
            diffs = []
            for p, (m, r) in zip(ps, sets):
                a, b = tranche(m), tranche(r)
                delta = {key: a[key] - b[key] for key in a}
                diffs.append(delta)
                rows.append(
                    dict(
                        field=field,
                        panel=PANEL[p],
                        arm=label,
                        kind="battle" if label in RIVAL else "fork",
                        births=len(m) * m.shape[1],
                        left=a["R"],
                        right=b["R"],
                        **delta,
                    )
                )
            estimated = {k: float(np.mean([z[k] for z in diffs])) for k in delta}
            official = tests[field, label]
            assert abs(estimated["R"] - official["delta"]) < 1e-6
            assert (
                abs(
                    estimated["R"]
                    - estimated["EARLY"]
                    - estimated["LAST"]
                    + sum(
                        estimated[q]
                        for q in ["PAIN", "RENT", "MOTION", "CONSTRUCTION", "WIRING"]
                    )
                    - estimated["clip"]
                )
                < 1e-6
            )
            rows.append(
                dict(
                    field=field,
                    panel="equal",
                    arm=label,
                    kind=official["group"],
                    births=sum(x.shape[0] * x.shape[1] for x, y in sets),
                    left=official["left"],
                    right=official["right"],
                    **estimated,
                )
            )
    write_csv(target / "economics.csv", rows)
    return [r for r in rows if r["panel"] == "equal"]


def counts(db, ps, arm, vs=None):
    raw = np.concatenate(
        [
            (db.matched[p, vs] if vs else db.panels[p][arm]).reshape(-1, WIDTH)
            for p in ps
        ]
    )
    fields = {
        name: int(raw[:, i].sum(dtype="i8"))
        for i, name in enumerate(FIELDS162[: INDEX["ELIG0"]])
    }
    fields["GAP_MAX"] = int(raw[:, INDEX["GAP_MAX"]].max())
    fields["births"] = len(raw)
    fields["planned"] = sum(
        (db.matched[p, vs] if vs else db.panels[p][arm]).shape[1] * 16 * LAPS[p]
        for p in ps
    )
    fields["planned_post"] = sum(
        (db.matched[p, vs] if vs else db.panels[p][arm]).shape[1]
        * 16
        * (LAPS[p] - (20 if p < 6 else 48))
        for p in ps
    )
    return fields


def memory_pairs(db, ps):
    freq = [0] * 3
    for p in ps:
        e = db.panels[p]["main"]
        for life in e.reshape(-1, WIDTH):
            for base in range(INDEX["ELIG0"], WIDTH, 4):
                valid, far, near, hits = map(int, life[base : base + 4])
                if not valid:
                    continue
                for level in (0, 1):
                    seq = [[], []]
                    for i in range(20):
                        if (valid >> i) & 1 and ((near >> i) & 1) == level:
                            seq[(far >> i) & 1].append((hits >> i) & 1)
                    for a, b in zip(*seq):
                        freq[a + b] += 1
    z = counts(db, ps, "main")
    assert sum(freq) * 2 == z["PAIRS"] and freq[1] + freq[2] * 2 == z["GOOD"]
    return freq


def produce(root, out):
    db = Tables(root)
    tests = json.loads((root / "score/tests.json").read_text())["tests"]
    index = {(q["field"], q["name"]): q for q in tests}
    rows = decompose(db, index, out)
    roster = []
    for p in range(7):
        for name, vec in db.panels[p].items():
            row = counts(db, [p], name)
            roster.append(dict(panel=PANEL[p], arm=name, **row))
    write_csv(out / "panel.csv", roster)
    cohorts = []
    for field, ps in BATTLE:
        for c in range(16):
            v = np.concatenate([db.panels[p]["main"][c] for p in ps])
            stats = {
                name: int(v[:, i].sum(dtype="i8"))
                for i, name in enumerate(FIELDS162[: INDEX["ELIG0"]])
            }
            stats["GAP_MAX"] = int(v[:, INDEX["GAP_MAX"]].max())
            cohorts.append(dict(field=field, cluster=c, births=len(v), **stats))
    write_csv(out / "clusters.csv", cohorts)
    result = {}
    for tag, ps in BATTLE:
        result[tag] = {arm: counts(db, ps, arm) for arm in db.panels[ps[0]]}
        result[tag]["matched_tuned"] = counts(db, ps, "main", "tuned")
        result[tag]["pair_outcomes"] = memory_pairs(db, ps)
    result["structure"] = {arm: counts(db, [6], arm) for arm in HABITAT}
    result["gates"] = {
        k: [
            sum(q["pass_gate"] for q in tests if q["group"] == k),
            sum(q["group"] == k for q in tests),
        ]
        for k in ("battle", "fork", "contact", "memory", "structure")
    }
    put(out / "mechanism.json", result)
    return result, rows


if __name__ == "__main__":
    p = Path(sys.argv[1])
    z, r = produce(p, p / "score")
    print(z["gates"])
    for field, _ in BATTLE:
        print(
            field,
            z[field]["pair_outcomes"],
            next(q for q in r if q["field"] == field and q["arm"] == "tuned"),
        )

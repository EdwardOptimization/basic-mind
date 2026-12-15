"""Prespecified score sheets plus descriptive decompositions. Reads only completed evidence."""

import csv
import io
import json
from collections import defaultdict

import numpy as np
from .panel import R, ARMS, AB, LAYERS, PRIMARY, verify
from .evidence import read, chosen
from .inference import (
    outcome,
    tests,
    paired,
    blocks,
    group_sums,
    sign_null,
    ci_points,
    FAMILY,
)


def collect():
    assert (R / "primary/DONE.json").exists()
    design = verify()["panel"]
    c = {k: dict(**r, arms={}) for k, r in design["targets"].items()}
    ab = defaultdict(dict)
    for task in sorted(design["jobs"]):
        data = read(R / "primary" / task / "metrics.json")
        src = {}
        for i, e in enumerate(data["episodes"]):
            k, a = e["key"], e["arm"]
            rec = dict(**e, job=task, index=i, trace=data["hashes"]["real"][i])
            if task.startswith("AB"):
                ab[k][a] = rec
            elif a.startswith("att1"):
                src[k, a[-1]] = rec
                c[k]["first" + a[-1]] = rec
            else:
                plan, prior, online = ARMS[a]
                first = plan[-2]
                p = data["decisions"][k][plan]
                res = p["result"]
                source = p["source"]
                target = src[k, first]
                donor = src[source, first]
                y = outcome(target, rec)
                alt = outcome(donor, rec)
                j = 0 if prior else chosen(res)
                c[k]["arms"][a] = dict(
                    **y,
                    acquire=first,
                    awake=online,
                    plan=plan,
                    donor=source,
                    donor_joint=alt["joint"],
                    donor_any_broken=alt["any_broken"],
                    selected=j,
                    plan_change=int(j != 0),
                    theta=rec["theta"],
                    trace=rec["trace"],
                    episode=rec,
                )
    assert len(c) == 144 and len(ab) == 120
    assert all(set(t["arms"]) == set(ARMS) for t in c.values()) and all(
        set(t) == set(AB) for t in ab.values()
    )
    return c, dict(ab)


def score_rows(c):
    long = []
    for k, r in sorted(c.items()):
        for arm, x in r["arms"].items():
            sample = x["episode"]
            long.append(
                dict(
                    target=k,
                    world=sample["world"],
                    layer=r["layer"],
                    seed=r["seed"],
                    index=r["i"],
                    arm=arm,
                    role="main" if arm in PRIMARY else "diagnostic",
                    **{a: b for a, b in x.items() if a not in ("episode", "theta")},
                    theta=x["theta"],
                    first_trace=r["first" + x["acquire"]]["trace"],
                    donor_trace=c[x["donor"]]["first" + x["acquire"]]["trace"],
                    peak_N=sample["peak_robot_force"],
                    bystander=sample["collateral_fragile_broken"],
                    job=sample["job"],
                    episode_index=sample["index"],
                )
            )
    counts = []
    for level in ("ALL", *LAYERS):
        for arm in ARMS:
            items = [
                r
                for r in long
                if r["arm"] == arm and (level == "ALL" or r["layer"] == level)
            ]
            fields = (
                "solved",
                "broken",
                "joint",
                "any_broken",
                "first_solved",
                "first_broken",
                "first_only",
                "both_broken",
                "lost",
                "rescued",
                "plan_change",
                "donor_joint",
                "donor_any_broken",
            )
            counts.append(
                dict(
                    layer=level,
                    arm=arm,
                    n=len(items),
                    **{k: sum(r[k] for r in items) for k in fields},
                )
            )
    return long, counts


def contrast(c, keys, a, b, y):
    rows = [(c[k]["arms"][a], c[k]["arms"][b]) for k in keys]
    d = [x[y] - z[y] for x, z in rows]
    wd = paired(d)
    comp = blocks(keys, c, "component")
    sd = group_sums(d, comp)
    p = sign_null(sd)
    return dict(
        left=a,
        right=b,
        metric=y,
        L=sum(x[y] for x, z in rows),
        R=sum(z[y] for x, z in rows),
        **wd,
        component_p=p[0],
        component_p_two=p[1],
    )


def causal(c):
    keys = sorted(c)
    factors = []
    diffs = []
    swaps = []
    coeffs = {
        "acquisition": [-1, -1, 1, 1],
        "utilization": [-1, 1, -1, 1],
        "interaction": [1, -1, -1, 1],
    }
    for layer in ("ALL", *LAYERS):
        sub = [k for k in keys if layer == "ALL" or c[k]["layer"] == layer]
        comp = blocks(sub, c, "component")
        for metric in ("solved", "joint", "broken", "any_broken"):
            for name, weights in coeffs.items():
                d = [
                    sum(
                        w * c[k]["arms"][a][metric]
                        for a, w in zip(("00", "03", "30", "33"), weights, strict=True)
                    )
                    for k in sub
                ]
                divisor = 1 if name == "interaction" else 2
                lo, hi = ci_points(d, comp, divisor)
                factors.append(
                    dict(
                        layer=layer,
                        metric=metric,
                        term=name,
                        n=len(d),
                        worlds=sum(d) / divisor,
                        pp=100 * sum(d) / divisor / len(d),
                        ci_lo_pp=lo,
                        ci_hi_pp=hi,
                        p_two=sign_null(group_sums(d, comp))[1],
                    )
                )
        for name, a, b, y in FAMILY:
            diffs.append(dict(layer=layer, id=name, **contrast(c, sub, a, b, y)))
        for a, b in (
            ("03", "0P3"),
            ("03", "03E0"),
            ("03E0", "00"),
            ("0P3", "0P0"),
            ("30", "00"),
            ("33", "30"),
            ("33", "3P3"),
            ("03", "33"),
            ("03", "00"),
            ("X03", "X0P3"),
            ("X33", "X3P3"),
            ("0P3", "X0P3"),
            ("3P3", "X3P3"),
            ("03", "X03"),
            ("33", "X33"),
        ):
            for y in ("solved", "joint", "broken", "any_broken"):
                diffs.append(
                    dict(layer=layer, id="descriptive", **contrast(c, sub, a, b, y))
                )
        for real, perm, pa, pb in (
            ("03", "X03", "0P3", "X0P3"),
            ("33", "X33", "3P3", "X3P3"),
        ):
            pairs = [c[k]["arms"] for k in sub]

            def net(a, b):
                return sum(r[a]["solved"] - r[b]["solved"] for r in pairs)

            direct = net(real, perm)
            prior = net(pa, pb)
            assert direct == prior + net(real, pa) - net(perm, pb)

            def changed(a, b, field):
                return sum(r[a][field] != r[b][field] for r in pairs)

            def both(x, y):
                return sum(
                    (r[real]["plan_change"], r[perm]["plan_change"]) == (x, y)
                    for r in pairs
                )

            swaps.append(
                dict(
                    layer=layer,
                    match=real,
                    permuted=perm,
                    n=len(pairs),
                    prior_difference=prior,
                    search_gain_match=net(real, pa),
                    search_gain_permuted=net(perm, pb),
                    search_difference=direct - prior,
                    total_difference=direct,
                    different_prior=changed(pa, pb, "theta"),
                    different_plan=changed(real, perm, "theta"),
                    different_real_trajectory=changed(real, perm, "trace"),
                    neither=both(0, 0),
                    only_match=both(1, 0),
                    only_permuted=both(0, 1),
                    both=both(1, 1),
                    mean_theta_L2=float(
                        np.mean(
                            [
                                np.linalg.norm(
                                    np.subtract(r[real]["theta"], r[perm]["theta"])
                                )
                                for r in pairs
                            ]
                        )
                    ),
                )
            )
    accounting = []
    for layer in ("ALL", *LAYERS):
        sub = [c[k]["arms"] for k in keys if layer == "ALL" or c[k]["layer"] == layer]
        for pair in (("03", "33"), ("00", "30")):
            for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
                t = [
                    (r[pair[0]], r[pair[1]])
                    for r in sub
                    if (r[pair[0]]["first_broken"], r[pair[1]]["first_broken"])
                    == (x, y)
                ]
                accounting.append(
                    dict(
                        layer=layer,
                        use=pair[0][1],
                        G0_d1=x,
                        G3D_d1=y,
                        n=len(t),
                        G0_s2=sum(a["solved"] for a, b in t),
                        G3D_s2=sum(b["solved"] for a, b in t),
                        G0_joint=sum(a["joint"] for a, b in t),
                        G3D_joint=sum(b["joint"] for a, b in t),
                        delta_joint=sum(a["joint"] - b["joint"] for a, b in t),
                    )
                )
    return factors, diffs, swaps, accounting


def supplemental(ab):
    sheet, comparisons = [], []
    for panel in "AB":
        klist = [k for k in sorted(ab) if k.startswith(panel)]
        assert len(klist) == 60
        for layer in [
            "all",
            *(["frag", "heavy"] if panel == "A" else []),
            *range(18200, 18210),
        ]:
            keys = [
                k
                for k in klist
                if layer == "all" or str(layer) in ab[k]["G3D"]["world"]
            ]
            for arm in AB:
                rows = [ab[k][arm] for k in keys]
                sheet.append(
                    dict(
                        suite=panel,
                        panel=str(layer),
                        arm=arm,
                        n=len(rows),
                        solved=sum(r["success"] for r in rows),
                        broken=sum(
                            int(r["damaged"] or r["collateral_fragile_broken"])
                            for r in rows
                        ),
                        cleared=sum(r["stage1_cleared"] for r in rows),
                        unlocked=sum(r["latch_unlocked"] for r in rows),
                        collateral=sum(r["collateral_fragile_broken"] for r in rows),
                    )
                )
        for b in AB[1:]:
            for metric in ("success", "damaged", "latch_unlocked"):
                d = [int(ab[k]["G3D"][metric]) - int(ab[k][b][metric]) for k in klist]
                test = paired(d)
                test.update(
                    seed_p_two=sign_null(group_sums(d, [k[1:6] for k in klist]))[1]
                )
                comparisons.append(dict(suite=panel, right=b, metric=metric, **test))
    return sheet, comparisons


def outputs():
    c, ab = collect()
    long, counts = score_rows(c)
    fx, pairs, swaps, account = causal(c)
    abscore, paired_ab = supplemental(ab)
    core = tests(c)
    first = [
        dict(**r["first" + v], layer=r["layer"], seed=r["seed"], native_index=r["i"])
        for k, r in sorted(c.items())
        for v in "03"
    ]
    return {
        "worlds.csv": long,
        "scorecard.csv": counts,
        "first_attempts.csv": first,
        "paired_tests.json": core,
        "paired_tests.csv": [
            {k: v for k, v in t.items() if k != "block_sums"} for t in core
        ],
        "factorial.csv": fx,
        "contrasts.csv": pairs,
        "mismatch.csv": swaps,
        "acquisition.csv": account,
        "ab_worlds.csv": [v for k in sorted(ab) for v in ab[k].values()],
        "ab_scorecard.csv": abscore,
        "ab_paired.csv": paired_ab,
    }


def serialize(name, rows):
    if name.endswith(".csv"):
        f = io.StringIO(newline="")
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return f.getvalue().encode()
    return (
        json.dumps(rows, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode()


def export(data, check=False):
    for name, doc in data.items():
        path = R / name
        payload = serialize(name, doc)
        if check:
            assert path.read_bytes() == payload, name
        else:
            path.write_bytes(payload)


if __name__ == "__main__":
    export(outputs())

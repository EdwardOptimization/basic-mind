"""Interpretive readouts from fixed real trajectories. No new comparisons in the seven-test family."""

import numpy as np
from .analysis import collect, export
from .inference import paired, blocks, group_sums, sign_null
from .panel import LAYERS, ARMS
from .risk import rank

# Signs are decoded from the preregistered factory index after evaluation only.
QUADS = ((1, 1), (-1, 1), (-1, -1), (1, -1))


def donor_direction(c):
    records = []
    for key, t in sorted(c.items()):
        if t["i"] < 4:
            continue
        target = QUADS[t["i"] - 4]
        for arm, u in t["arms"].items():
            source = QUADS[c[u["donor"]]["i"] - 4]
            xy = np.array(u["theta"][:2])
            records.append(
                dict(
                    key=key,
                    layer=t["layer"],
                    arm=arm,
                    source=u["donor"],
                    target_quadrant=t["i"] - 4,
                    source_quadrant=c[u["donor"]]["i"] - 4,
                    theta_x=xy[0],
                    theta_y=xy[1],
                    target_sign=int(np.all(target == np.sign(xy))),
                    source_sign=int(np.all(source == np.sign(xy))),
                    dot_target=float(np.dot(xy, target)),
                    second=u["solved"],
                )
            )
    return records


def extra_contrasts(c):
    terms = []
    for sub in ["all", "drawer", "push", "side", "peg", "side+", "side-", *LAYERS]:
        keys = sorted(
            k
            for k, t in c.items()
            if sub in ("all", t["layer"])
            or sub == ("drawer" if t["i"] < 4 else "peg")
            or (sub == "side" and t["i"] in (2, 3))
            or (sub == "push" and t["i"] < 2)
            or (sub == "side+" and t["i"] == 2)
            or (sub == "side-" and t["i"] == 3)
        )
        for contrast, arm1, arm2 in [
            ("G0_vs_G3D_first", "03", "33"),
            ("G0_vs_G3D_use3", "03", "33"),
            ("G0_vs_G3D_use0", "00", "30"),
            ("match_0", "03", "X03"),
            ("match_3", "33", "X33"),
            ("search_0", "03", "0P3"),
            ("search_3", "33", "3P3"),
            ("use_after_0", "03", "00"),
            ("use_after_3", "33", "30"),
            ("awake_only", "03", "03E0"),
            ("planning_only", "03E0", "00"),
            ("blind_0", "0P3", "X0P3"),
            ("blind_3", "3P3", "X3P3"),
        ]:
            for metric in (
                ("first_solved", "first_broken")
                if contrast.endswith("first")
                else ("solved", "joint", "broken", "any_broken")
            ):
                a, b = (
                    [c[k]["arms"][arm][metric] for k in keys] for arm in (arm1, arm2)
                )
                d = [u - v for u, v in zip(a, b, strict=True)]
                q = sign_null(group_sums(d, blocks(keys, c, "component")))
                terms.append(
                    dict(
                        panel=sub,
                        contrast=contrast,
                        left=arm1,
                        right=arm2,
                        metric=metric,
                        L=sum(a),
                        R=sum(b),
                        **paired(d),
                        component_p_two=q[1],
                    )
                )
    return terms


def conditional(rows):
    out = []
    for arm in ARMS:
        for field in ["upper", "kin", "seen", "skin"]:
            subset = [r for r in rows if r["arm"] == arm]
            pooled = rank(subset, field)
            strata = [
                rank([r for r in subset if r["layer"] == layer], field)
                for layer in LAYERS
            ]
            w = sum(x["wins"] for x in strata)
            t = sum(x["ties"] for x in strata)
            n = sum(x["pairs"] for x in strata)
            between = pooled["pairs"] - n
            out.append(
                dict(
                    arm=arm,
                    score=field,
                    pooled=pooled["auc"],
                    pairs=pooled["pairs"],
                    within=(w + t / 2) / n if n else None,
                    within_pairs=n,
                    between=(pooled["wins"] - w + (pooled["ties"] - t) / 2) / between
                    if between
                    else None,
                    between_pairs=between,
                )
            )
    return out


def mismatch_contrast(c):
    out = []
    for sub in ("ALL", *LAYERS):
        keys = sorted(k for k, t in c.items() if sub == "ALL" or t["layer"] == sub)
        for a, b, p, q in (("03", "X03", "0P3", "X0P3"), ("33", "X33", "3P3", "X3P3")):
            for metric in ("solved", "joint"):
                d = []
                for k in keys:
                    t = c[k]["arms"]
                    d.append(t[a][metric] - t[b][metric] - t[p][metric] + t[q][metric])
                out.append(
                    dict(
                        panel=sub,
                        metric=metric,
                        match=a,
                        perm=b,
                        n=len(keys),
                        search_increment=sum(d),
                        component_p_two=sign_null(
                            group_sums(d, blocks(keys, c, "component"))
                        )[1],
                    )
                )
    return out


def same_prior(c):
    # For one observed history the context encoder is fixed. Pairwise crossover provides
    # an independent readout of the same history from the reciprocal donor trial.
    out = []
    for a, p, donor in (("03", "0P3", "X0P3"), ("33", "3P3", "X3P3")):
        for k, t in sorted(c.items()):
            match = t["arms"][p]
            other = c[t["donor"]]["arms"][donor]
            assert match["theta"] == other["theta"]
            out.append(
                dict(
                    key=k,
                    arm=a,
                    donor=t["donor"],
                    prior_reproduced=1,
                    acquisition_ok=int(not match["first_broken"]),
                    match_prior=match["solved"],
                    match_search=t["arms"][a]["solved"],
                    other_target_prior=other["solved"],
                )
            )
    return out


def outputs(risk_rows=None):
    if risk_rows is None:
        from .risk import measures

        risk_rows = measures()
    c, _ = collect()
    return {
        "sign_transfer.csv": donor_direction(c),
        "exploratory.csv": extra_contrasts(c),
        "conditional_auc.csv": conditional(risk_rows),
        "search_increment.csv": mismatch_contrast(c),
        "reciprocal_prior.csv": same_prior(c),
    }


if __name__ == "__main__":
    export(outputs())

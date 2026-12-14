"""Secondary descriptive contrasts using sealed counters only. No changes to the 62 tests."""

from score154 import *
from collections import Counter


def ratio(n, d):
    return n / d if d else None


def totals(arr):
    def add(tag):
        return int(arr[..., INDEX[tag]].sum(dtype=np.int64))

    p = {
        tag: add(tag)
        for tag in FIELDS154[: INDEX["EARLY0"]]
        if tag not in ("MIN_DELAY", "MAX_DELAY")
    }
    lag = arr[..., INDEX["MIN_DELAY"]]
    p.update(
        births=int(np.prod(arr.shape[:-1])),
        alive=int((arr[..., INDEX["CASH"]] > 0).sum()),
        positive=int((arr[..., INDEX["R"]] > 0).sum()),
        min_delay=int(lag[lag > 0].min()) if (lag > 0).any() else None,
        max_delay=int(arr[..., INDEX["MAX_DELAY"]].max()),
    )
    p["clip"] = p["R"] - p["EAT"] + p["PAIN"] + p["BILL"]
    p["rent"] = p["BILL"] - p["MOVE"] - p["WIRE"] - p["BUILD"]
    assert p["clip"] >= 0 and p["rent"] >= 0
    return p


def compact(a):
    q = lambda n, d: ratio(
        n if not isinstance(n, str) else a[n], d if not isinstance(d, str) else a[d]
    )
    return dict(
        survival=q("alive", "births"),
        positive_share=q("positive", "births"),
        return_cal=q("R", a["births"] * 240),
        eligible_hit=q("HIT", "ELIG"),
        dual_share=q("DUAL", "ELIG"),
        paired_hit=q("GOOD", "PAIRS"),
        pair_coverage=q("PAIRS", "ELIG"),
        dual_correct=q("DUAL_HIT", "DUAL"),
        b_access=q("B_DIRECT", "ELIG"),
        c_access=q("C_DIRECT", "ELIG"),
        same_slot=q(2 * a["SAME_ADDR"], "PAIRS"),
        b_persistent=q("B_FIRE", "ELIG"),
        nonzero_context=q("POST_CTX", "POST_ACT"),
        dual_gain_possible=q("DUAL_SEPARABLE", "DUAL"),
        delay=q("TOTAL_DELAY", "ELIG"),
        both_correct=q(2 * a["BOTH_OK"], "PAIRS"),
        loop_floor=q(2 * a["RETURNED"] + a["STALL_BACK"], "POST_ACT"),
        loop_total=q(a["POST_ENTER"] + a["BACK"], "POST_ACT"),
        back_among_still=q("STALL_BACK", "STALLS"),
        back_still=q("STALL_BACK", "BACK"),
        still=q("STALLS", "POST_ACT"),
        hall_still=q("HALL_STALL", "HALL"),
        nonback_still=q(a["STALLS"] - a["STALL_BACK"], a["POST_ACT"] - a["BACK"]),
        quick_reentry=q("POST_AGAIN", "BACK_NEXT"),
        quick_same=q("AGAIN_REUSE", "BACK_REUSE"),
        quick_changed=q("AGAIN_SWITCH", a["BACK_NEXT"] - a["BACK_REUSE"]),
        positive_repeats=q("AGAIN_POS", "AGAIN_REUSE"),
        same_bank_share=q("BACK_REUSE", "BACK_NEXT"),
    )


def review(root, out):
    db = Tables(root)
    tests = json.loads((root / "score/tests.json").read_text())["tests"]
    bykey = {(t["field"], t["name"]): t for t in tests}
    contrasts = []
    fields = []
    clusters = []
    phase = []
    structure = []
    for field, ps in [("solo", range(3)), ("pvp", range(3, 6))]:
        for arm in db.panels[ps[0]]:
            data = np.concatenate([db.panels[p][arm] for p in ps], axis=1)
            z = totals(data)
            fields.append(dict(field=field, arm=arm, **z, **compact(z)))
            for c in range(16):
                sub = totals(data[c])
                clusters.append(
                    dict(field=field, arm=arm, cluster=c, **sub, **compact(sub))
                )
            for p in ps:
                sub = totals(db.panels[p][arm])
                phase.append(
                    dict(field=field, panel=PANEL[p], arm=arm, **sub, **compact(sub))
                )
            if arm not in [*RIVAL, *CUT]:
                continue
            ref = np.concatenate(
                [
                    (db.matched[p, arm] if arm in RIVAL else db.panels[p]["main"])
                    for p in ps
                ],
                axis=1,
            )
            assert data.shape == ref.shape
            a = totals(ref)
            keys = ["R", "EAT", "PAIN", "BILL", "MOVE", "WIRE", "BUILD", "rent", "clip"]
            delta = {k: (a[k] - z[k]) / (240 * a["births"]) for k in keys}
            assert (
                abs(
                    delta["EAT"]
                    - delta["PAIN"]
                    - delta["BILL"]
                    + delta["clip"]
                    - delta["R"]
                )
                < 1e-7
            )
            assert (
                abs(
                    delta["BILL"]
                    - sum(delta[k] for k in ["MOVE", "WIRE", "BUILD", "rent"])
                )
                < 1e-7
            )
            assert abs(delta["R"] - bykey[field, arm]["delta"]) < 1e-8
            contrasts.append(
                dict(
                    field=field,
                    arm=arm,
                    main_survived=a["alive"],
                    other_survived=z["alive"],
                    births=z["births"],
                    **delta,
                )
            )
    for arm in HABITAT:
        vals = db.panels[6][arm]
        ref = db.panels[6]["relax"]
        live = vals[:, :, INDEX["CASH"]] > 0
        for group, mask in [
            ("all", np.ones_like(live)),
            ("survived", live),
            ("common_relax", live & (ref[:, :, INDEX["CASH"]] > 0)),
            ("common_noprune", live & (db.col(6, "noprune", "CASH") > 0)),
        ]:
            if not mask.any():
                continue
            z = totals(vals[mask])
            pre, post = 16 * 56 * z["births"], 24 * 56 * z["births"]
            structure.append(
                dict(
                    arm=arm,
                    group=group,
                    n=z["births"],
                    alive=z["alive"],
                    R=z["R"] / 240 / z["births"],
                    pre_cells=z["PRE_N"] / pre,
                    end_cells=z["END_N"] / post,
                    pre_edges=z["PRE_E"] / pre,
                    end_edges=z["END_E"] / post,
                    new_cells=z["POST_NEW"],
                    new_edges=z["POST_WIRE"],
                    deleted_cells=z["POST_CUTCELL"],
                    deleted_edges=z["POST_CUTLINK"],
                    late_rent=z["TAX_LATE"] / 240 / z["births"],
                    late_live_bytes=(82 * z["END_N"] + 3 * z["END_E"]) / post,
                )
            )
    for f, x in [
        ("matched_energy", contrasts),
        ("overview", fields),
        ("clusters", clusters),
        ("by_panel", phase),
        ("recycling", structure),
    ]:
        write_csv(out / (f + ".csv"), x)
    put(out / "main.json", [q for q in fields if q["arm"] == "main"])
    print(
        "Rows", len(fields), len(clusters), len(phase), len(contrasts), len(structure)
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    review(path, path / "score")

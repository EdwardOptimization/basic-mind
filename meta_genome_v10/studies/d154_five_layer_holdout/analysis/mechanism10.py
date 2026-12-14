"""Post hoc accounting using the fixed receipts only. No additional significance tests."""

import csv
import json
from pathlib import Path
import sys
import numpy as np
from score154 import Tables, RIVAL, CUT, INDEX, write_csv
from lab10 import sha


def rows(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def check_baseline(where, upstream):
    manifest = where / "upstream.manifest"
    (entry,) = [
        line
        for line in upstream.read_text().splitlines()
        if "/development_d150_" in line
    ]
    assert entry.split()[-1] == sha(manifest)
    locked = {
        rel.removeprefix("./"): digest
        for digest, rel in (
            line.split("  ", 1) for line in manifest.read_text().splitlines()
        )
    }
    subset = list((where / "score").glob("*"))
    assert len(subset) == 7
    subset.extend((where / "diagnostics").glob("*"))
    assert len(subset) == 10
    for f in subset:
        assert sha(f) == locked[f.relative_to(where).as_posix()]


def historical(old, root, out):
    comp, masks = [], []
    for version, path in [("v9", old), ("v10", root)]:
        score = path / "score"
        data = json.loads((score / "main.json").read_bytes())
        money = {
            r["field"]: r
            for r in rows(score / "direct_calories.csv")
            if r["group"] == "all"
        }
        assert len(data) == 2
        for d in data:
            field = d["field"]
            ac = money[field]
            assert int(ac["R_ticks"]) == d["R"]

            def add(key, numerator, denominator):
                assert 0 <= numerator <= denominator
                comp.append(
                    dict(
                        field=field,
                        version=version,
                        metric=key,
                        numerator=numerator,
                        denominator=denominator,
                        ratio=numerator / denominator if denominator else None,
                    )
                )

            add("survived", d["alive"], d["births"])
            add("post_started", int(ac["started"]), int(ac["scheduled"]))
            add("post_reentry", d["POST_AGAIN"], d["BACK_NEXT"])
            add("post_loop_floor", 2 * d["RETURNED"] + d["STALL_BACK"], d["POST_ACT"])
            add("post_retreat_stall", d["STALL_BACK"], d["BACK"])
            add("post_stall", d["STALLS"], d["POST_ACT"])
            add("post_arrival", d["ARRIVE"], int(ac["started"]))
            add("eligible_on_arrival", d["ELIG"], d["ARRIVE"])
            add("written_b", d["B_WRITTEN"], d["ELIG"])
            add("retained_per_write", d["B_STILL"], d["B_WRITTEN"])
            add("valid_per_write", d["B_FIRE"], d["B_WRITTEN"])
            add("read_per_eligible", d["B_DIRECT"], d["ELIG"])
            add("silent_in_read", d["B_SILENT"], d["B_DIRECT"])
            add("dual", d["DUAL"], d["ELIG"])
            add("both_address_bits", d["DUAL_SEPARABLE"], d["DUAL"])
            add("four_addresses", d["DUAL_MAP4"], d["DUAL"])
            add("paired_success", d["GOOD"], d["PAIRS"])
            if version in ("v9", "v10"):
                add("silent_sources_per_write_cell", d["B_QUIET_N"], d["B_SOURCE_N"])
                add("silent_present_on_write", d["B_QUIET_WRITE"], d["B_WRITTEN"])
                add("retained_quiet", d["B_QUIET_STILL"], d["B_QUIET_WRITE"])
                add("valid_quiet", d["B_QUIET_FIRE"], d["B_QUIET_WRITE"])
                add("both_action_flips", d["DUAL_ACT_BOTH"], d["DUAL"])
                add("bump", d["POST_BUMP"], d["POST_ACT"])
                add("repeat_bump", d["POST_WALL_RETRY"], d["POST_WALL_NEXT"])
        parents = [r for r in rows(score / "mask_founders.csv") if r["axis"] == "main"]
        assert len(parents) == 16
        nzero = sum(int(p["g" + str(i)]) == 0 for p in parents for i in range(112, 116))
        (sel,) = (r for r in rows(score / "selection.csv") if r["axis"] == "main")
        pop = [r for r in rows(score / "mask_gen.csv") if r["axis"] == "main"]
        assert len(pop) == 256 and int(pop[-1]["best_zero"]) == nzero
        assert all(
            int(r["genes"]) == 12288 and i == int(r["generation"])
            for i, r in enumerate(pop)
        )
        assert np.isclose(
            float(sel["final"]) - float(sel["initial"]),
            sum(float(sel[k]) for k in ["selection", "sampling", "mutation"]),
        )
        masks.append(
            dict(
                version=version,
                initial=int(pop[0]["zeros"]),
                terminal=int(pop[-1]["zeros"]),
                denom=12288,
                champion_zero=nzero,
                champion_n=64,
                selection_pp_per_gen=float(sel["selection"]) / 255,
                selection_pp=sel["selection"],
                sampling_pp=sel["sampling"],
                mutation_pp=sel["mutation"],
                net_pp=sel["net"],
                positive_clusters=sel["clusters_positive"],
            )
        )
    write_csv(out / "comparison.csv", comp)
    write_csv(out / "masks.csv", masks)


def pair_ledger(db, root, out):
    records = []
    energy = {
        (r["field"], r["arm"]): r for r in rows(root / "score/matched_energy.csv")
    }
    for field, ps in [("solo", range(3)), ("pvp", range(3, 6))]:
        for ctl in RIVAL + list(CUT):
            both = []
            for side in ("main", ctl):
                x = np.concatenate(
                    [
                        db.matched[p, ctl]
                        if ctl in RIVAL and side == "main"
                        else db.panels[p][side]
                        for p in ps
                    ],
                    axis=1,
                )

                def col(key):
                    return x[..., INDEX[key]].astype(np.int64)

                def total(key):
                    return int(col(key).sum())

                def ratio(k, den):
                    return total(k) / total(den) if total(den) else None

                n = x.shape[0] * x.shape[1]
                unit = n * 240
                gross = col("EAT") - col("PAIN") - col("BILL")
                late = col("POST_GAIN") - col("POST_PAIN") - col("POST_TAX")
                assert np.array_equal(gross + 76800, col("CASH"))
                assert np.array_equal(np.maximum(gross, 0), col("R"))
                start = int(((col("POST_LIVE") + 55) // 56).sum())
                entry = dict(
                    field=field,
                    comparison=ctl,
                    role=side,
                    births=n,
                    survived=int((col("CASH") > 0).sum()),
                    R=total("R") / unit,
                    EAT=total("EAT") / unit,
                    PAIN=total("PAIN") / unit,
                    BILL=total("BILL") / unit,
                    clip=(total("R") - int(gross.sum())) / unit,
                    early_net=float((gross - late).sum()) / unit,
                    post_net=float(late.sum()) / unit,
                    post_food=total("POST_GAIN") / unit,
                    post_pain=total("POST_PAIN") / unit,
                    post_bill=total("POST_TAX") / unit,
                    post_starts=start,
                    post_actions=total("POST_ACT"),
                    post_food_per_start=total("POST_GAIN") / (240 * start)
                    if start
                    else None,
                    post_cells=ratio("POST_RENT_N", "POST_LIVE"),
                    post_links=ratio("POST_RENT_E", "POST_LIVE"),
                    post_silent_per_start=total("POST_MUTE") / start if start else None,
                    post_contact=total("POST_FOOD"),
                    post_damage=total("POST_HARM"),
                    post_damage_rate=ratio("POST_HARM", "POST_ACT"),
                    post_tried_greedy=ratio("POST_HARM_GREEDY", "POST_HARM"),
                    post_wall=ratio("POST_BUMP", "POST_ACT"),
                    wall_repetition=ratio("POST_WALL_RETRY", "POST_WALL_NEXT"),
                    reentry=ratio("POST_AGAIN", "BACK_NEXT"),
                    post_still=ratio("STALLS", "POST_ACT"),
                    post_loop_floor=(2 * total("RETURNED") + total("STALL_BACK"))
                    / max(1, total("POST_ACT")),
                    post_eligible=total("ELIG"),
                    post_dual=total("DUAL"),
                    post_hit=total("HIT"),
                )
                both.append(entry)
                records.append(entry)
            ledger = energy[field, ctl]
            assert both[0]["births"] == both[1]["births"] == int(ledger["births"])
            for key in ("EAT", "PAIN", "BILL", "clip", "R"):
                assert abs(both[0][key] - both[1][key] - float(ledger[key])) < 1e-8
            if ctl in CUT and ctl != "stop":
                assert both[0]["early_net"] == both[1]["early_net"]
    write_csv(out / "paired.csv", records)


def shrink(db, out):
    result = []
    for k in ("relax", "noprune", "keep_cells", "keep_edges", "complex", "easy"):
        for c in range(16):

            def col(key):
                return db.col(6, k, key)[c].astype(np.int64)

            alive = col("CASH") > 0
            common = alive & (db.col(6, "relax", "CASH")[c] > 0)

            def avg(key, laps):
                return int(col(key)[common].sum()) / (56 * laps * int(common.sum()))

            assert common.any()
            entry = dict(
                arm=k,
                cluster=c,
                survived=int(alive.sum()),
                joint_relax=int(common.sum()),
                pre_cells=avg("PRE_N", 16),
                late_cells=avg("END_N", 24),
                pre_links=avg("PRE_E", 16),
                late_links=avg("END_E", 24),
                deletions=int(col("POST_CUTCELL")[common].sum()),
                snips=int(col("POST_CUTLINK")[common].sum()),
            )
            result.append(entry)
    write_csv(out / "shrink.csv", result)


def audit(root, old, out):
    historical(old, root, out)
    db = Tables(root)
    pair_ledger(db, root, out)
    shrink(db, out)
    import detail10

    detail10.audit(root, old, out, db)
    print(
        "Descriptive cross-version ratios, matched ledgers and live-pair contraction verified."
    )


if __name__ == "__main__":
    g = Path(sys.argv[1])
    old = g / "baseline/v9"
    check_baseline(old, g / "logs/upstream_final.txt")
    audit(g, old, g / "diagnostics")

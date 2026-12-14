"""No rollouts. Reconstruct the roster, trace sample attestations, accounting and paired trials."""

from design154 import *
from collections import Counter
import csv


def check_one(root, c, p, modes, data, info, trace):
    j, ix = plan(c, p, modes)
    n = sample_count(c, p)
    key = f"c{c:02}p{p}"
    q = trace[key]
    assert data.shape == (*ix.shape, WIDTH) and data.dtype == np.int32
    assert info[key] == dict(
        input=sha(j, ix), summary=sha(data), shape=list(data.shape)
    )
    assert q["input"] == sha(j[:n], ix[:n]) and q["result"] == sha(data[:n])
    assert (
        q["positions"] == ix[:n].size * 56 * LAPS[p]
        and len(q["fields_then_pools"]) == 8
    )

    def val(k):
        return data[..., INDEX[k]]

    def test(test, name):
        if not np.all(test):
            raise ValueError((c, p, name, np.flatnonzero(~test)[:6]))

    test(val("R") == np.maximum(0, val("CASH") - 76800), "R")
    test(val("CASH") == 76800 + val("EAT") - val("PAIN") - val("BILL"), "ledger")
    test((val("DEAD") > 0) == (val("CASH") <= 0), "death")
    test((val("TIME") == LAPS[p] * 56) | (val("DEAD") > 0), "horizon")
    test(
        val("POST_LIVE") == np.maximum(0, val("TIME") - (j[:, :, 1, None] >> 8)),
        "switch",
    )
    test(
        (val("PEAK_N") <= 20)
        & (val("LAST_N") >= 1)
        & (val("PEAK_E") <= 80)
        & (val("LAST_E") <= val("LAST_N") * 4),
        "capacity",
    )
    test(
        val("BILL") >= 96 * val("TIME") + val("BUILD") + val("WIRE") + val("MOVE"),
        "rent",
    )
    test(val("MILK") <= 3840, "yolk")
    test(val("WIRE") == (val("EDGE") + (val("DEAD") == 3)) * 60, "bonds")
    test(
        val("BUILD") + val("MILK") == (val("NEW") + (val("DEAD") == 2)) * 480,
        "synthesis",
    )
    test(val("BACK") == val("STALL_BACK") + val("RETURNED"), "safe exit")
    test(val("POST_HARM_CROSS_TRIED") <= val("POST_HARM_TRIED"), "shared visits")
    test(
        val("POST_HARM_CROSS") - val("POST_HARM_CROSS_TRIED") <= val("POST_HARM_RENEW"),
        "untried cross-row hits",
    )
    test(
        val("POST_HARM_RENEW") <= val("POST_HARM") - val("POST_HARM_TRIED"),
        "first local hits",
    )
    test(
        (val("POST_PAIN") >= 24 * 240 * val("POST_HARM"))
        & (val("POST_PAIN") <= 48 * 240 * val("POST_HARM")),
        "injury cost",
    )
    test(
        val("POST_DEAD_ACTIONS") == val("POST_ENTER") + val("BACK"),
        "all pocket actions",
    )
    test(val("POST_WALL_56") * 56 <= val("POST_BUMP"), "full blocked laps")
    test(val("POST_WALL_MAX") <= 56, "run resets at lap")
    test(val("PREVIEW_ERR") == 0, "reconstructed decision")
    test(val("B_WRITTEN") <= val("B_SOURCE_N"), "writer count")
    test(val("B_QUIET_WRITE") <= val("B_QUIET_N"), "silent writer count")
    test(val("B_SOURCE_N") <= 20 * val("B_WRITTEN"), "bounded writers")
    test(val("B_QUIET_N") <= 20 * val("B_QUIET_WRITE"), "bounded silent writers")
    test(
        val("B_SOURCE_N") - val("B_QUIET_N") <= val("B_WRITTEN"),
        "at most one motor writer",
    )
    test(val("POST_WALL_RETRY") <= val("POST_WALL_NEXT"), "wall retry")
    test(
        val("POST_LOOP") - val("LOOP_REUSE")
        >= val("LOOP_AGAIN") - val("LOOP_SAME_AGAIN"),
        "loop reentry",
    )
    test(
        val("POST_AGAIN") - val("LOOP_AGAIN") <= val("BACK_NEXT") - val("POST_LOOP"),
        "return with no closure",
    )
    test(
        val("POST_AGAIN") == val("AGAIN_REUSE") + val("AGAIN_SWITCH"),
        "reentry partition",
    )
    test(val("BACK_NEXT") - val("BACK_REUSE") >= val("AGAIN_SWITCH"), "reentry subset")
    test(val("RETURNED") <= val("POST_ENTER"), "no invented returns")
    test(val("BACK") + val("POST_ENTER") <= val("POST_ACT"), "excursion subset")
    test(val("SAME_BANK") * 2 <= val("PAIRS"), "unique pairing")
    test(val("SPLIT_ACT") * 2 <= val("PAIRS"), "pair actions")
    test(val("BOTH_OK") <= val("SPLIT_ACT"), "opposite answer")
    test(val("BOTH_OK") * 2 <= val("GOOD"), "both correct")
    test(val("GOOD") - val("BOTH_OK") <= val("PAIRS") // 2, "pair denominator")
    test(val("POST_STAY_RUN") * 10 <= val("STALLS"), "still run count")
    for names in [
        "LONG_READ LONG_FIRE LONG_STILL LONG_QUIET LONG_WRITTEN LONG_ELIG ELIG",
        "LONG_B_FIRE LONG_B_STILL LONG_WRITTEN",
        "LONG_DUAL LONG_B_FIRE B_FIRE",
        "LONG_QUIET B_QUIET_WRITE",
        "LONG_STILL B_QUIET_STILL",
        "LONG_READ B_FROM_QUIET",
        "POST_HARM_POS_UP POST_HARM_UP POST_HARM_CREDIT POST_HARM",
        "POST_HARM_GOAL_POS POST_HARM_CREDIT",
        "POST_HARM_POS_UP POST_HARM_POS POST_HARM_CREDIT",
        "POST_B_SILENT_FRESH POST_B_DEPART POST_ACT",
        "GOOD PAIRS ELIG ARRIVE POST_ACT ACT TIME",
        "DUAL_HIT DUAL B_DIRECT B_LINK B_WRITTEN ELIG",
        "DUAL C_DIRECT C_LINK C_WRITTEN ELIG",
        "HIT ELIG",
        "SAME_ADDR SAME_BANK",
        "POST_HALL_RUN POST_STAY_RUN",
        "POST_AGAIN POST_ENTER",
        "POST_AGAIN BACK_NEXT RETURNED",
        "AGAIN_POS AGAIN_REUSE BACK_REUSE BACK_NEXT",
        "AGAIN_POS BACK_ENTRY_POS BACK_REUSE",
        "AGAIN_SWITCH POST_AGAIN",
        "DUAL_BASE DUAL",
        "ELIG_CONTEXT ELIG",
        "DUAL_MAP4_HIT DUAL_MAP4 DUAL_SEPARABLE DUAL_FAR DUAL",
        "DUAL_SEPARABLE DUAL_NEAR DUAL",
        "DUAL_MAP4_HIT DUAL_HIT HIT",
        "BC_QUIET DUAL",
        "BOTH_CODE DUAL",
        "B_POSTCODE B_DIRECT",
        "C_POSTCODE C_DIRECT",
        "TAG_MOVED POST_ACT",
        "POST_Q_WRITE QWRITE",
        "POST_CTX CTX_USED",
        "POST_BOOT BOOT_USED",
        "POST_CTX POST_READ",
        "POST_BOOT POST_ACT",
        "B_FIRE B_STILL B_WRITTEN",
        "B_SILENT B_DIRECT",
        "C_SILENT C_DIRECT",
        "POST_MULTI POST_SEEN POST_ACT",
        "HALL_STALL HALL",
        "STALL_BACK STALLS POST_ACT",
        "LOCK4_OK LOCK4",
        "POST_QUIET POST_READ",
        "POST_NONROOT POST_ACT",
        "POST_WALL_RETRY POST_WALL_NEXT POST_BUMP POST_ACT",
        "POST_HARM_GREEDY POST_HARM_TRIED POST_HARM DAMAGE",
        "POST_HARM_RENEW POST_HARM_REPEATED POST_HARM",
        "POST_HARM_CROSS_TRIED POST_HARM_CROSS POST_HARM_SAME POST_HARM_REPEATED",
        "POST_HARM_CROSS_RESID POST_HARM_CROSS",
        "POST_HARM_CROSS_RESID POST_HARM_RESID POST_BASE_DIFF",
        "POST_BASE_DIFF POST_RESID POST_CTX",
        "LOOP_SAME_AGAIN LOOP_REUSE POST_LOOP BACK_NEXT",
        "LOOP_SAME_AGAIN LOOP_AGAIN POST_AGAIN",
        "LOOP_SAME_AGAIN AGAIN_REUSE",
        "LOOP_REUSE BACK_REUSE",
        "B_FROM_QUIET B_DIRECT B_WRITTEN",
        "B_QUIET_FIRE B_QUIET_STILL B_QUIET_WRITE B_WRITTEN",
        "B_QUIET_FIRE B_FIRE",
        "B_QUIET_STILL B_STILL",
        "B_QUIET_N B_SOURCE_N",
        "B_FROM_QUIET B_QUIET_STILL",
        "POST_BROAD POST_Q_WRITE",
        "DUAL_ACT_XOR DUAL_ACT_BOTH DUAL_ACT_B DUAL_FAR",
        "DUAL_ACT_BOTH DUAL_ACT_C DUAL_NEAR",
        "DUAL_ACT_BOTH DUAL_SEPARABLE",
        "DUAL_BASE_DIFF ELIG_BASE_DIFF POST_BASE_DIFF",
        "DUAL_BASE_DIFF DUAL",
        "ELIG_BASE_DIFF ELIG_CONTEXT",
    ]:
        items = names.split()
        for x, y in zip(items, items[1:]):
            test((val(x) >= 0) & (val(x) <= val(y)), x + "<=" + y)
    # Rich L3 is mandatory, L4 is allowed to take its one-step poor exit.
    # 20 hall moves + 4 L3 + 1 L4 + 1 C doorway + 1 terminal attempt.
    test((val("ELIG") == 0) | (val("MIN_DELAY") >= 27), "minimum distance")
    test(val("MAX_DELAY") < 56, "within lap")
    test(val("PAIRS") % 2 == 0, "pair count")
    for label in ["FIFTH", "SUCCESS", "BOTH"]:
        arr = data[..., INDEX[label + "0"] : INDEX[label + "0"] + 5].astype("<u4")
        bits = np.unpackbits(arr.view("u1"), axis=-1, bitorder="little")
        test(
            bits.sum(-1) == val(dict(FIFTH="ELIG", SUCCESS="HIT", BOTH="DUAL")[label]),
            label + " count",
        )
        test(bits[..., LAPS[p] :] == 0, "lap domain")
        if label == "FIFTH":
            allowed = bits
        else:
            test(bits <= allowed, "valid")
    names = arms(p)
    for a, k in enumerate(names):
        if k not in CUT and not (p == 6 and k not in ("relax", "easy")):
            continue
        for name in (
            ["EARLY0", "EARLY1"]
            if k == "stop"
            else [
                "EARLY0",
                "EARLY1",
                "SWITCH0",
                "SWITCH1",
                "SWITCH_N",
                "SWITCH_E",
                "SWITCH_TAG",
                "SWITCH_DIFF",
                "SWITCH_MUTE",
            ]
        ):
            test(val(name)[:, a] == val(name)[:, 0], k + " " + name)

        def active(key):
            return val(key)[np.arange(len(ix)), a, j[:, a, 5]]

        blocked = {
            "stop": ["ANY_MORE"],
            "lone": [
                "POST_WIRE",
                "POST_READ",
                "POST_NEW",
                "POST_CUTLINK",
                "POST_CUTCELL",
            ],
            "pool_ctx": ["POST_CTX", "POST_RESID", "POST_BASE_DIFF"],
            "echo": ["POST_LOOP"],
            "unhold": ["POST_PROTECTED"],
            "no_relax": ["POST_RELAX"],
            "unbounded": ["POST_BOUNDED"],
            "unstable": ["POST_GUARD"],
            "no_bootstrap": ["POST_BOOT"],
            "mute_silent": ["POST_QUIET", "BC_QUIET"],
            "single_spine": ["POST_MULTI", "DUAL"],
            "unsynapse": ["POST_WIRE", "POST_READ", "ELIG_CONTEXT", "DUAL"],
            "flatten_grn": ["POST_HETERO", "POST_MUTE"],
            "freeze_edges_intact": ["POST_WIRE"],
            "freeze_edges_scrambled": ["POST_WIRE"],
            "noprune": ["POST_CUTCELL", "POST_CUTLINK"],
            "keep_edges": ["POST_CUTLINK"],
            "keep_cells": ["POST_CUTCELL"],
        }
        for item in blocked.get(k, []):
            if k == "flatten_grn" and item in ("POST_HETERO", "POST_MUTE"):
                # A fatal rent payment precedes any intervention or action. Keep this birth
                # and check *more* fields: both records must be identical in their entirety.
                fatal = (
                    (active("POST_LIVE") == 1)
                    & (active("DEAD") == 1)
                    & (active("POST_ACT") == 0)
                )
                if fatal.any():
                    direct = data[fatal, a, :, :]
                    control = data[fatal, 0, :, :]
                    equal(direct, control, "pre-intervention rent death")
                    test(
                        active(item)[fatal]
                        == active(
                            "SWITCH_DIFF" if item == "POST_HETERO" else "SWITCH_MUTE"
                        )[fatal],
                        "unchanged phenotype before intervention",
                    )
                    test(
                        active("POST_TAX")[fatal]
                        == 96
                        + 4 * active("SWITCH_N")[fatal]
                        + active("SWITCH_E")[fatal],
                        "sole rent",
                    )
                test(active(item)[~fatal] == 0, k + " " + item)
            else:
                test(active(item) == 0, k + " " + item)
    labels = ix >> 16
    test((labels != 1) | (val("PEAK_N") == 1), "unicell")
    test((labels != 2) | (val("PEAK_E") == 0), "no synapses")
    test((labels != 8) | (val("MULTI") == 0), "single spine")
    test((labels != 4) | (val("POST_HETERO") == 0), "no differentiation")
    if p == 6:
        test(
            val("TAX_LATE")
            == np.maximum(0, val("TIME") - 72 * 56) * 96
            + val("END_N") * 4
            + val("END_E"),
            "last rent",
        )
    return [
        int(val(k).sum(dtype=np.int64))
        for k in ["TIME", "ACT", "POST_ACT", "ELIG", "DUAL", "BILL"]
    ]


def audit(root):
    loc = root / "local"
    cloud = root / "cloud/out"
    genes, modes = deployment(root / "inputs")
    config = docket(modes)
    assert config == json.loads((root / "design.json").read_text())
    manifests = []
    traces = []
    for d, expected, allspots in [
        (loc, set(range(10)), 16),
        (cloud, {0, *range(10, 16)}, 7),
    ]:
        assert set(int(x.stem[1:]) for x in d.glob("c??.npz")) == expected
        manifests.append(json.loads((d / "blocks.json").read_text()))
        traces.append(json.loads((d / "spot.json").read_text()))
        assert (
            len(manifests[-1]) == len(expected) * 7 and len(traces[-1]) == allspots * 7
        )
        assert (
            sum(x["positions"] for x in traces[-1].values())
            == json.loads((d / "spot_time.json").read_text())["positions"]
        )
    assert config["sample"] >= 50_000_000 and config["worlds"] == 7152
    assert json.loads((loc / "spot_time.json").read_text())["scalar"] is True
    assert json.loads((cloud / "spot_time.json").read_text())["scalar"] is False
    assert all(traces[0][key] == v for key, v in traces[1].items())
    assert sum(x["positions"] for x in traces[0].values()) == config["sample"]
    for p in range(7):
        key = f"c00p{p}"
        assert manifests[0][key] == manifests[1][key]
    stats = np.zeros(6, np.int64)
    checks = []
    for c in range(16):
        which = int(c >= 10)
        folder = cloud if which else loc
        with np.load(folder / f"c{c:02}.npz") as f:
            assert len(f.files) == 7
            for p in range(7):
                value = f[f"p{p}"]
                if not c:
                    with np.load(cloud / "c00.npz") as alt:
                        equal(value, alt[f"p{p}"], ("cluster0", p))
                stats += check_one(
                    root, c, p, modes, value, manifests[which], traces[0]
                )
                checks.append(
                    [
                        c,
                        p,
                        sha(value),
                        sha(
                            json.dumps(
                                traces[0][f"c{c:02}p{p}"], sort_keys=True
                            ).encode()
                        ),
                    ]
                )
    # Every cluster across all three combat panels, reconstruct ordinal pairs from lap bits.
    pairing = ordinal_audit(root, modes)
    report = dict(
        checks=checks,
        worlds=config["worlds"],
        rows=config["rows"],
        positions=config["total"],
        sample=config["sample"],
        shared_cluster=0,
        cross_card_samples=len(traces[1]),
        paired_lives=pairing,
        fields=FIELDS,
        private_bytes=POOL,
        online=WIDTH,
        summary=stats.tolist(),
        differences=0,
    )
    put(root / "audit.json", report)
    print({k: v for k, v in report.items() if k != "checks"})


def ordinal_audit(root, modes):
    # This uses only committed first-shot bitsets and external world keys. No recurrent controller.
    checked = 0
    for c in range(16):
        directory = root / ("local" if c < 10 else "cloud/out")
        with np.load(directory / f"c{c:02}.npz") as src:
            for p in range(6):
                j, _ = plan(c, p, modes)
                v = src[f"p{p}"]
                eligible = v[..., INDEX["ELIG"]]
                active = eligible > 0
                one = v[active]
                parents = np.broadcast_to(j[:, :, 0, None], v.shape[:3])[active]
                if not len(one):
                    continue

                def bits(start):
                    u = one[:, INDEX[start] : INDEX[start] + 5].astype("<u4")
                    return np.unpackbits(u.view("u1"), axis=1, bitorder="little")

                eligible, success, dual = (
                    bits("FIFTH0"),
                    bits("SUCCESS0"),
                    bits("BOTH0"),
                )
                jdx, rounds = np.nonzero(eligible)
                trials = np.zeros(len(one), np.int32)
                correct = np.zeros_like(trials)
                both = np.zeros_like(trials)
                counts = Counter()
                ok = Counter()
                by_world = {}
                for row, t in zip(jdx.tolist(), rounds.tolist()):
                    w = int(parents[row])
                    if w not in by_world:
                        by_world[w] = phase_boundaries(w, p)
                    segment = sum(t >= z for z in by_world[w])
                    assert segment
                    state = noise(w, t, 84)
                    cell = (row, segment, (state >> 4) & 1)
                    b = (state >> 5) & 1
                    pick = (cell, b)
                    index = counts[pick]
                    counts[pick] += 1
                    ok[cell, b, index] = int(success[row, t])
                    if counts[cell, b ^ 1] > index:
                        trials[row] += 2
                        correct[row] += ok[cell, b, index] + ok[cell, b ^ 1, index]
                        both[row] += ok[cell, b, index] * ok[cell, b ^ 1, index]
                equal(trials, one[:, INDEX["PAIRS"]], "ordinal denominator")
                equal(correct, one[:, INDEX["GOOD"]], "ordinal accuracy")
                equal(both, one[:, INDEX["BOTH_OK"]], "both correct")
                assert np.all((success & dual).sum(1) == one[:, INDEX["DUAL_HIT"]])
                checked += len(one)
    return checked


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())

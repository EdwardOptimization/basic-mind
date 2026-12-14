"""Secondary diagnostics from sealed event summaries. No new policies, worlds, tests or selection."""

import json
from pathlib import Path
from collections import Counter
import numpy as np
from design154 import INDEX, PANEL, RIVAL, CUT
from score154 import write_csv


def quiet_sample(f, body, dna, world, after, row):
    """Explain all silent acceptance failures on the prespecified real streams, without resimulation."""
    from design154 import basekey

    key = basekey(world)
    texture = f[:, 1].astype("int64") - 1
    site = ((texture - (key >> 17)) * pow(key | 1, -1, 256)) & 255
    b = np.flatnonzero(
        (np.arange(len(f)) >= after) & (f[:, 3] > 1) & np.isin(site, [40, 41])
    )
    assert len(b) == row[INDEX["POST_B_DEPART"]] and (f[b, 4] == 1).all()
    cells = body[b, 40:].reshape(len(b), 20, 94)
    live = (body[b, 4:8].copy().view("<u4") >> np.arange(20)) & 1
    silent = (live != 0) & (cells[:, :, 13] == 0)
    wrote = cells[:, :, 2].astype("int64") + (cells[:, :, 3].astype("int64") << 8)
    now = f[b, 0, None].astype("int64")
    exact = wrote == now
    width = 2 + cells[:, :, 12].astype("int64") ** 2 // 8
    margin = cells[:, :, 14].astype("int64") + int(dna[110])
    distance = np.asarray([k.bit_count() for k in range(256)])[
        cells[:, :, 10] ^ texture[b, None]
    ]
    eligible = (
        silent
        & (margin >= 0)
        & (margin + int(int(dna[108]) / 4) >= distance * (3 + cells[:, :, 11] // 4))
    )
    fired = eligible & exact
    locked = eligible & ~exact
    assert np.all((wrote[locked] != 0) & ((now - wrote)[locked] <= width[locked]))
    assert (f[b, 28] == fired.sum(1)).all() and (f[b, 51] == locked.sum(1)).all()
    assert np.count_nonzero(fired.any(1)) == row[INDEX["POST_B_SILENT_FRESH"]]
    assert np.count_nonzero(locked.any(1)) == row[INDEX["POST_B_SILENT_DENIED"]]
    empty = ~silent.any(1)
    miss = silent.any(1) & ~eligible.any(1)
    busy = eligible.any(1) & ~fired.any(1)
    ok = fired.any(1)
    assert np.all(empty.astype("i4") + miss + busy + ok == 1)
    # Does the protected incumbent describe the b surface? This is NOT an additional b write.
    old_same = locked & (cells[:, :, 19] == texture[b, None])
    return dict(
        departures=len(b),
        no_silent=int(empty.sum()),
        none_admitted=int(miss.sum()),
        all_held=int(busy.sum()),
        held_with_same_code=int((busy & old_same.any(1)).sum()),
        written=int(ok.sum()),
        any_long_cell=int((silent & (width >= 33)).any(1).sum()),
        written_long=int((fired & (width >= 33)).any(1).sum()),
        total_silent=int(silent.sum()),
        long_silent=int((silent & (width >= 33)).sum()),
        slots_full=int((live.sum(1) == 20).sum()),
    )


def audit(root, old, out, db):
    from mechanism10 import rows

    # These tables keep each signed difference in physical energy separate from truncation at zero.
    gains = []
    for ver, r in [("v9", old), ("v10", root)]:
        loc = old / "diagnostics" if ver == "v9" else out
        pairs = {
            (x["field"], x["comparison"], x["role"]): x
            for x in rows(loc / "paired.csv")
        }
        met = {(x["field"], x["arm"]): x for x in rows(r / "score/matched_energy.csv")}
        for (field, arm), money in met.items():
            left, right = pairs[field, arm, "main"], pairs[field, arm, arm]
            delta = {
                k: float(left[k]) - float(right[k])
                for k in ("early_net", "post_net", "R", "clip", "EAT", "PAIN", "BILL")
            }
            for k in ("R", "clip", "EAT", "PAIN", "BILL"):
                assert abs(delta[k] - float(money[k])) < 1e-7
            assert (
                abs(delta["R"] - delta["clip"] - delta["early_net"] - delta["post_net"])
                < 1e-7
            )
            if arm in CUT and arm != "stop":
                assert delta["early_net"] == 0
            gains.append(
                dict(
                    version=ver,
                    field=field,
                    control=arm,
                    births=money["births"],
                    **delta,
                )
            )
    write_csv(out / "net.csv", gains)
    # Named marks are sums over the main seat or the opponent's own actual seats.
    view = []
    by_founder = []
    keys = """POST_BUMP POST_WALL_NEXT POST_WALL_RETRY POST_WALL_56 POST_ACT POST_HARM POST_HARM_TRIED POST_HARM_GREEDY POST_HARM_CREDIT POST_HARM_POS POST_HARM_POS_UP POST_HARM_UP POST_HARM_GOAL_POS POST_UNCOVER POST_GUARD POST_RELAX POST_BOUNDED POST_MUTE POST_Q_WRITE POST_READ POST_MULTI POST_QUIET POST_PROTECTED POST_B_DEPART POST_B_SILENT_FRESH POST_B_SILENT_DENIED POST_RENT_N POST_RENT_E POST_LIVE POST_WIRE POST_NEW POST_CTX POST_RESID POST_BASE_DIFF POST_DEAD_ACTIONS STALLS STALL_BACK POST_AGAIN BACK_NEXT POST_STAY_RUN POST_HALL_RUN ARRIVE ELIG HIT B_WRITTEN B_QUIET_WRITE B_QUIET_STILL B_QUIET_FIRE B_FROM_QUIET B_STILL B_FIRE B_DIRECT C_DIRECT B_LINK C_LINK C_FIRE EMIT_BOTH DUAL DUAL_HIT BC_QUIET DUAL_SEPARABLE DUAL_MAP4 DUAL_ACT_BOTH DUAL_ACT_XOR LONG_ELIG LONG_WRITTEN LONG_B_STILL LONG_B_FIRE LONG_QUIET LONG_STILL LONG_FIRE LONG_READ LONG_DUAL GOOD PAIRS BOTH_OK SAME_ADDR SPLIT_ACT""".split()
    focus = []
    for field, ps in (("solo", range(3)), ("pvp", range(3, 6))):
        for arm in ["main", *RIVAL, *CUT]:
            raw = np.concatenate([db.panels[p][arm] for p in ps], axis=1)

            def col(key):
                return raw[..., INDEX[key]].astype("int64")

            assert raw.shape[0] == 16
            waves = np.stack([col(k).sum(1) for k in keys], axis=1)
            agg = {k: int(x) for k, x in zip(keys, waves.sum(0), strict=True)}
            starts = ((col("POST_LIVE") + 55) // 56).sum(1)
            peaks = col("POST_WALL_MAX").max(1)
            lives = (col("CASH") > 0).sum(1)
            if arm == "main":
                main = next(
                    x
                    for x in json.loads((root / "score/main.json").read_bytes())
                    if x["field"] == field
                )
                assert all(main[k] == v for k, v in agg.items())
                assert agg["POST_HARM_CREDIT"] == agg["POST_BOUNDED"]
            view.append(
                dict(
                    field=field,
                    arm=arm,
                    births=col("R").size,
                    alive=int(lives.sum()),
                    started=int(starts.sum()),
                    longest_bump_run=int(peaks.max()),
                    **agg,
                )
            )
            for c in range(16):
                by_founder.append(
                    dict(
                        field=field,
                        arm=arm,
                        cluster=c,
                        births=raw.shape[1],
                        alive=int(lives[c]),
                        started=int(starts[c]),
                        longest_bump_run=int(peaks[c]),
                        **dict(zip(keys, waves[c], strict=True)),
                    )
                )
        # Pair main with the actual opponent and retain all panels, including repeats and disagreeing signs.
        for p in ps:
            for arm in RIVAL:
                a, b = db.matched[p, arm], db.panels[p][arm]
                assert a.shape == b.shape

                def arr(x, k):
                    return x[..., INDEX[k]].astype("int64")

                def piece(x):
                    net = arr(x, "CASH") - 76800
                    late = (
                        arr(x, "POST_GAIN") - arr(x, "POST_TAX") - arr(x, "POST_PAIN")
                    )
                    return (
                        np.stack(
                            [net - late, late, arr(x, "R") - net, arr(x, "R")], axis=-1
                        ).mean(1)
                        / 240
                    )

                z = piece(a) - piece(b)
                assert np.allclose(z[:, :3].sum(1), z[:, 3])
                focus.append(
                    dict(
                        field=field,
                        opponent=arm,
                        panel=PANEL[p],
                        wins=int((z[:, 3] > 0).sum()),
                        **dict(
                            zip(("early", "late", "clip", "R"), z.mean(0), strict=True)
                        ),
                    )
                )
    write_csv(out / "state.csv", view)
    write_csv(out / "state_cluster.csv", by_founder)
    write_csv(out / "encounters.csv", focus)
    for d in gains:
        if d["version"] == "v10" and d["control"] in RIVAL:
            group = [
                x
                for x in focus
                if (x["field"], x["opponent"]) == (d["field"], d["control"])
            ]
            assert len(group) == 3
            for k, alias in [
                ("R", "R"),
                ("early", "early_net"),
                ("late", "post_net"),
                ("clip", "clip"),
            ]:
                assert abs(sum(x[k] for x in group) / 3 - d[alias]) < 1e-7


def paired_doors(f, world, panel, row, labels):
    """Only on the recorded, post-decision trace. No link to the controller or the simulator.
    Classify mistakes that even a perfect memory of b cannot rescue at a fixed action pair.
    The successful action must belong to the two-way support of the known physical permutation.
    """
    from design154 import basekey, phase_boundaries, noise
    from collections import defaultdict

    key = basekey(world)
    site = ((f[:, 1].astype("int64") - 1 - (key >> 17)) * pow(key | 1, -1, 256)) & 255
    assert len(site) % 56 == 0
    index = defaultdict(list)
    edges = phase_boundaries(world, panel)
    # Decode the static actuator permutation independently for the two possible b's.
    perm = list(range(1, 6))
    mix = noise(world, 4, 167)
    for n in (5, 4, 3, 2):
        mix, j = divmod(mix, n)
        perm[n - 1], perm[j] = perm[j], perm[n - 1]
    step = 1 + noise(world, 4, 169) % 4
    events = []
    for lap in range(edges[0], len(site) // 56):

        def has(tag):
            return (int(row[INDEX[tag + "0"] + lap // 32]) >> (lap % 32)) & 1

        if not has("FIFTH"):
            continue
        seq = np.arange(lap * 56, (lap + 1) * 56)
        valid = f[seq, 3] > 0
        t = seq[valid & (site[seq] == 36)][0]
        prev = seq[(seq < t) & valid]
        at_b = prev[(site[prev] >= 40) & (site[prev] <= 41) & (f[prev, 3] > 1)][-1]
        assert site[t - 1] in (32, 33)
        b, c = int(site[at_b] - 40), int(site[t - 1] - 32)
        segment = sum(e <= lap for e in edges)
        law = segment if panel % 3 == 2 else segment % 2
        doors = [perm[(2 * i - law * step) % 5] for i in (0, 1)]
        poison = perm[(4 - law * step) % 5]
        a = int(f[t, 3]) - 1
        kind = (
            "correct"
            if a == doors[b ^ c]
            else "opposite"
            if a in doors
            else "toxic"
            if a == poison
            else "stall"
            if a == 0
            else "wall"
        )
        assert int(kind == "correct") == has("SUCCESS")
        assert (
            f[t, 4]
            in dict(correct=(5, 7), opposite=(3,), toxic=(6,), stall=(4,), wall=(3,))[
                kind
            ]
        )
        e = dict(
            **labels,
            lap=lap,
            tick=int(t + 1),
            segment=segment,
            b=b,
            c=c,
            delay=int(t - at_b),
            action=a,
            answer=doors[b ^ c],
            other_answer=doors[1 - (b ^ c)],
            response=kind,
            dual=has("BOTH"),
            paired=0,
            partner=-1,
        )
        index[segment, c, b].append(e)
        events.append(e)
    for segment in range(1, len(edges) + 1):
        for c in [0, 1]:
            for left, right in zip(index[segment, c, 0], index[segment, c, 1]):
                left["paired"] = right["paired"] = 1
                left["partner"] = right["lap"]
                right["partner"] = left["lap"]
                assert (
                    left["answer"] == right["other_answer"]
                    and left["other_answer"] == right["answer"]
                )
    assert len(events) == row[INDEX["ELIG"]]
    for k, flag in [
        ("HIT", lambda e: e["response"] == "correct"),
        ("PAIRS", lambda e: e["paired"]),
        ("GOOD", lambda e: e["paired"] and e["response"] == "correct"),
        ("LONG_ELIG", lambda e: e["delay"] >= 33),
        ("DUAL", lambda e: e["dual"]),
    ]:
        assert sum(flag(e) for e in events) == row[INDEX[k]]
    return events

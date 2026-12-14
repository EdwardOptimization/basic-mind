"""Read the already committed fifth-lock bitsets. No simulation or construction of new trials."""

from score154 import *
from collections import Counter
from itertools import product


def projection(genome, w):
    # Upper bound at fixed wiring, after hypothetically binding one distinct spine per cue.
    # All incoming source availability, affinity and motor gates are relaxed.
    key = basekey(w)

    def texture(i):
        return ((key | 1) * i + (key >> 17)) & 255

    def sensitive(i):
        changed = texture(i) ^ texture(i + 1)
        return [
            j
            for j, m in enumerate(genome[112:116])
            if (changed & int(m) & 255).bit_count() % 2
        ]

    far, near = sensitive(40), sensitive(32)
    pairs = [(j, k) for j, k in product(far, near) if j != k]
    coeff = [1 + (int(x) & 1) for x in genome[116:120]]
    return len(far), len(near), len(pairs), sum(coeff[i] != coeff[j] for i, j in pairs)


def bitset(row, name):
    return sum(
        (int(row[INDEX[name + str(pos)]]) & 0xFFFFFFFF) << (32 * pos)
        for pos in range(5)
    )


def check(root, out):
    db = Tables(root)
    details = []
    coverage = []
    strata = []
    for field, ps in [("solo", range(3)), ("pvp", range(3, 6))]:
        for arm in db.panels[ps[0]]:
            total = Counter()
            for p in ps:
                for c in range(16):
                    tasks, idx = plan(c, p, db.modes)
                    worlds = tasks[:, 0, 0]
                    if p >= 3 and arm in RIVAL:
                        pick = np.any(
                            (idx[:, 0, :] & 65535) % 10 == AXES.index(arm), axis=1
                        )
                        worlds = worlds[pick]
                    genome = db.dna[c, AXES.index(arm) if arm in AXES else 0]
                    local = Counter()
                    for i, (w, row) in enumerate(
                        zip(worlds, db.panels[p][arm][c], strict=True)
                    ):
                        w = int(w)
                        n, win, both = [
                            bitset(row, k) for k in ["FIFTH", "SUCCESS", "BOTH"]
                        ]
                        assert n.bit_count() == row[INDEX["ELIG"]]
                        if not n:
                            continue
                        mfar, mnear, mpair, mfour = projection(genome, w)
                        cycle = phase_boundaries(w, p)
                        occurrences = Counter()
                        solved = Counter()
                        setbits = Counter()
                        while n:
                            t = (n & -n).bit_length() - 1
                            n ^= 1 << t
                            cue = noise(w, t, 84)
                            b, near = (cue >> 5) & 1, (cue >> 4) & 1
                            stage = sum(t >= v for v in cycle)
                            assert stage > 0
                            key = (stage, b, near)
                            correct = bool(win & (1 << t))
                            dual = bool(both & (1 << t))
                            local["trials"] += 1
                            local["correct"] += int(correct)
                            local["direct_both"] += int(dual)
                            local["many_far"] += int(mfar > 0)
                            local["many_near"] += int(mnear > 0)
                            local["any_pair_possible"] += int(mpair > 0)
                            local["any_four_possible"] += int(mfour > 0)
                            local["both_possible_read"] += int(dual and mpair > 0)
                            local["repeat"] += int(bool(occurrences[key]))
                            local["repeat_hit"] += int(
                                bool(occurrences[key]) and correct
                            )
                            local["prior_correct"] += int(bool(solved[key]))
                            local["repeat_success_after_success"] += int(
                                bool(solved[key]) and correct
                            )
                            if arm in ["main", "private"]:
                                details.append(
                                    dict(
                                        field=field,
                                        panel=PANEL[p],
                                        arm=arm,
                                        cluster=c,
                                        world=w,
                                        rotation=(i % 6 if p >= 3 else 0),
                                        trip=t,
                                        segment=stage,
                                        b=b,
                                        c=near,
                                        correct=int(correct),
                                        both=int(dual),
                                        previous=occurrences[key],
                                        previous_correct=solved[key],
                                        sensitive_lanes_b=mfar,
                                        sensitive_lanes_c=mnear,
                                        pair_assignments=mpair,
                                        four_row_assignments=mfour,
                                    )
                                )
                            solved[key] += int(correct)
                            occurrences[key] += 1
                            setbits[stage] |= 1 << (b + 2 * near)
                        local["active_lives"] += 1
                        local["active_segments"] += len(setbits)
                        local["complete_segments"] += sum(
                            x == 15 for x in setbits.values()
                        )
                        local["max_repeated_cells"] += sum(
                            v >= 4 for v in occurrences.values()
                        )
                    for tag, stat in [
                        ("ELIG", "trials"),
                        ("DUAL", "direct_both"),
                        ("HIT", "correct"),
                    ]:
                        assert local[stat] == int(db.col(p, arm, tag)[c].sum())
                    assert (
                        int(db.col(p, arm, "DUAL_SEPARABLE")[c].sum())
                        <= local["both_possible_read"]
                    )
                    strata.append(
                        dict(
                            field=field,
                            panel=PANEL[p],
                            arm=arm,
                            cluster=c,
                            eligible=local["trials"],
                            matched=int(db.col(p, arm, "PAIRS")[c].sum()),
                            prior_eligible=local["repeat"],
                            prior_correct=local["prior_correct"],
                            both_possible=local["any_pair_possible"],
                            direct_both=local["direct_both"],
                        )
                    )
                    total.update(local)
            coverage.append(dict(field=field, arm=arm, **total))
    for name, group in [
        ("cue_ledger", details),
        ("opportunities", coverage),
        ("strata", strata),
    ]:
        names = list(dict.fromkeys(key for row in group for key in row))
        write_csv(
            out / (name + ".csv"),
            [{col: row.get(col, 0) for col in names} for row in group],
        )
    print(
        "Post-switch first attempts on both-latch fifth locks, by continuous law. No new trials."
    )
    for row in coverage:
        if row["arm"] in ["main", "private"]:
            print(row)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    check(root, root / "score")

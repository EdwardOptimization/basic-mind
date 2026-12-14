"""Post-test opportunity accounting. Never simulate, impute new paths or alter scores.
A ceiling on direct fifth-plate calories foregone at *observed* missed first choices,
holding upstream access fixed. This is not a bound on counterfactual lifetime R.
"""

from pathlib import Path
import sys
from fractions import Fraction as F
import numpy as np
from design146 import INDEX, LAPS, RIVAL, PANEL, AXES, plan, phase_boundaries
from score146 import Tables, write_csv


def access(root, out):
    db = Tables(root)
    records = []
    for field, begin in [("solo", 0), ("pvp", 3)]:
        for p in range(begin, begin + 3):
            worlds = np.empty_like(db.hours[p])
            matches = {r: np.zeros_like(worlds, dtype=bool) for r in RIVAL}
            for c in range(16):
                job, ix = plan(c, p, db.modes)
                worlds[c] = job[:, 0, 0]
                for r in RIVAL:
                    matches[r][c] = (
                        np.any((ix[:, 0, :] & 65535) % 10 == AXES.index(r), axis=1)
                        if begin
                        else True
                    )
            for r in RIVAL:
                assert np.all(matches[r].sum(axis=1) == (90 if begin else 96))
                assert np.array_equal(
                    db.panels[p]["main"][matches[r]],
                    db.matched[p, r].reshape(-1, len(INDEX)),
                )
            flag = np.ones_like(worlds, dtype=bool)
            for group, arm, arr, mask in [
                ("all", "main", db.panels[p]["main"], flag)
            ] + [
                (r, a, data, matches[r])
                for r in RIVAL
                for a, data in [("main", db.matched[p, r]), (r, db.panels[p][r])]
            ]:

                def col(f):
                    return arr[..., INDEX[f]].astype(np.int64).ravel()

                def total(f):
                    return int(col(f).sum())

                ids = worlds[mask]
                n = ids.size
                after = db.hours[p][mask]
                post = col("POST_LIVE")
                starts = (post + 55) // 56
                assert np.all(
                    post == np.maximum(0, col("TIME") - (LAPS[p] - after) * 56)
                )
                assert np.all(
                    (starts <= after)
                    & (starts >= col("ARRIVE"))
                    & (col("ARRIVE") >= col("ELIG"))
                )
                assert np.array_equal(col("SWITCH_N") > 0, post > 0)
                hits = misses = cap = 0
                for i in np.flatnonzero(col("ELIG")):
                    row = arr.reshape(n, -1)[i]

                    def tickset(tag):
                        return {
                            32 * a + h
                            for a in range(5)
                            for h in range(32)
                            if (int(row[INDEX[tag + str(a)]]) >> h) & 1
                        }

                    elig = tickset("FIFTH")
                    won = tickset("SUCCESS")
                    assert (
                        won <= elig
                        and len(elig) == row[INDEX["ELIG"]]
                        and len(won) == row[INDEX["HIT"]]
                    )
                    edges = phase_boundaries(int(ids[i]), p)
                    assert all(edges[0] <= t < edges[0] + starts[i] for t in elig)
                    hits += len(won)
                    misses += len(elig - won)
                    # All B segments have a 320-cal plate. A and C have 480.
                    for t in elig - won:
                        s = sum(t >= x for x in edges)
                        cap += 320 if s % 2 else 480
                assert hits == total("HIT") and hits + misses == total("ELIG")
                records.append(
                    dict(
                        field=field,
                        panel=PANEL[p],
                        group=group,
                        arm=arm,
                        births=n,
                        alive_entering_switch=int((post > 0).sum()),
                        scheduled=int(after.sum()),
                        started=int(starts.sum()),
                        unstarted=int((after - starts).sum()),
                        arrived=total("ARRIVE"),
                        eligible=hits + misses,
                        hit=hits,
                        missed=misses,
                        max_direct_cal=cap,
                        R_ticks=total("R"),
                    )
                )
    summary = []
    for field in ("solo", "pvp"):
        for group in ["all", *RIVAL]:
            item = [r for r in records if r["field"] == field and r["group"] == group]
            main = [r for r in item if r["arm"] == "main"]
            assert len(main) == 3

            def pooled(sub):
                return {key: sum(r[key] for r in sub) for key in list(main[0])[4:]}

            m = pooled(main)
            n = m["births"]
            assert all(r["births"] * 3 == n for r in main)
            cap = F(m["max_direct_cal"], n)
            gap = None
            if group != "all":
                other = pooled([r for r in item if r["arm"] == group])
                assert n == other["births"] and m["scheduled"] == other["scheduled"]
                gap = F(other["R_ticks"] - m["R_ticks"], 240 * n)
            line = dict(
                field=field,
                group=group,
                **m,
                cap_per_birth=float(cap),
                gap_per_birth=float(gap) if gap is not None else None,
                share_of_positive_gap=float(cap / gap)
                if gap is not None and gap > 0
                else None,
            )
            if group in ("all", "tuned", "nosynapse"):
                print(line)
            summary.append(line)
    write_csv(out / "access.csv", records)
    write_csv(out / "direct_calories.csv", summary)


if __name__ == "__main__":
    q = Path(sys.argv[1])
    access(q, q / "score")

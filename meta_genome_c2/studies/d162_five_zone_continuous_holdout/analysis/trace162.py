"""Read the existing registered first-three-row CPU witness only. No additional test seeds.
Track physical elapsed steps after a cue, cell slots actually driving, and easy lane misses.
All evidence linked to the prior fields+private-pool commitment. Statistics are descriptive.
"""

from pathlib import Path
import sys, json, tempfile
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from score162 import write_csv
import final162 as sim


def lane(c, h, p, r, e, m):
    x = e[:, 72].reshape(-1, 88).astype("i8")
    y = e[:, 73].reshape(-1, 88).astype("i8")
    active = (e[:, 3] > 0).reshape(-1, 88)
    assert active.sum() == m[sim.INDEX["ACT"]]
    u = e[:, 60].reshape(-1, 88)
    motor = e[active.ravel(), 19]
    assert (motor > 0).all()
    assert (e[active.ravel(), 68] == 0).all()
    y_pos = e[:, 53:55].reshape(-1, 88, 2)
    blind = ((y_pos == 127).all(2) & active).sum()
    # The 96-calorie disk sits at (12*256+1280,0) with radius 532.
    paid = (e[:, 6] == 2).reshape(-1, 88).any(axis=1)
    end = 4352
    d2 = np.where(active, (x - end) ** 2 + y * y, 10**10)
    at = d2.min(axis=1) <= 532**2
    assert (at == paid).all() and paid.sum() * 96 * 240 == m[sim.INDEX["LAST"]]
    cleared = ((x > end + 532) & active).any(axis=1)
    pos = (x >= end) & active
    selects = pos.any(1) & ~paid
    ys = y[np.arange(len(pos)), pos.argmax(1)][selects]
    return dict(
        cluster=c,
        row=h,
        open=int(m[sim.INDEX["OPEN"]]),
        active=int(active.sum()),
        both_clipped=int(blind),
        sat_x=int(((u == 127) & active).sum()),
        reached=int(paid.sum()),
        passed_unfed=int(cleared.sum()),
        crossed_unfed=int(len(ys)),
        to_positive=int((ys > 0).sum()),
        to_negative=int((ys < 0).sum()),
        min_abs_y=int(np.abs(ys).min()) if len(ys) else -1,
        max_abs_y=int(np.abs(ys).max()) if len(ys) else -1,
    )


def physical(c, h, p, r, e, m):
    valid = e[:, 3] > 0
    z = e[valid]
    assert len(z) == m[sim.INDEX["ACT"]]
    t = z[:, 0]
    contacts = (
        (t > 1760)
        & ((z[:, 85] > 0) | ((z[:, 6] == 2) & (z[:, 4] == 5)))
        & (z[:, 12] == 0)
    )
    term = np.flatnonzero(contacts)
    c_idx = np.flatnonzero(z[:, 68] == 2)
    last = c_idx[np.searchsorted(c_idx, term, side="right") - 1] if len(term) else term
    assert (((t[term] - 1) // 88) == ((t[last] - 1) // 88)).all()
    gaps = t[term] - t[last] - 1
    assert (gaps >= 7).all()
    assert (z[term, 58:60] == 0).all()
    for wall, k in enumerate(("DISK_", "WALL_")):
        subset = (z[term, 85] > 0) == bool(wall)
        assert subset.sum() == m[sim.INDEX[k + "CONTACT"]]
        assert gaps[subset].sum() == m[sim.INDEX[k + "GAP_TOT"]]
    crossings = np.flatnonzero((z[:, 69] > 0) & (t > 1760))
    first, zfar = np.flatnonzero(z[:, 68] == 2), np.flatnonzero(z[:, 68] == 1)
    clean = []
    for j in crossings:
        a = t[j]
        lap = (a - 1) // 88
        b = zfar[np.searchsorted(zfar, j, side="right") - 1]
        n = first[np.searchsorted(first, b, side="right")]
        assert (t[b] - 1) // 88 == lap and n <= j
        clean.append(int(t[n] - t[b] - 1))
    assert len(clean) == m[sim.INDEX["QUAL"]] and sum(clean) == m[sim.INDEX["GAP_SUM"]]
    return dict(
        cluster=c,
        row=h,
        panel=p,
        role=r,
        birth_actions=len(z),
        root=int((z[:, 19] == 1).sum()),
        leases_used=int(len(np.unique(z[:, 19]))),
        crosses=len(clean),
        first_gap_min=min(clean, default=-1),
        first_gap_max=max(clean, default=-1),
        paid=int(len(term)),
        flight_min=int(gaps.min()) if len(term) else -1,
        flight_max=int(gaps.max()) if len(term) else -1,
    )


def prove(g, out):
    dna, modes = sim.deployment(g / "inputs")
    records = json.loads((g / "local/spot.json").read_text())
    lanes = []
    estimates = []
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(8) as pool:
        cpu = sim.Runner(sim.build(Path(td), "cpu", True), sim.WIDTH)
        for c in range(16):
            for p in (0, 1, 2, 6):
                k = f"c{c:02}p{p}"
                n = sim.sample_count(c, p)
                jobs, ids = sim.plan(c, p, modes)
                jobs, ids = jobs[:n], ids[:n]
                expected = records[k]
                assert sim.sha(jobs, ids) == expected["input"]
                result, fields, body = cpu(
                    dna, jobs.reshape(-1, 6), ids.reshape(-1, 1), sim.LAPS[p] * 88, True
                )
                assert sim.sha(result) == expected["result"]
                assert (
                    sim.commitment(pool, fields, body) == expected["fields_then_pools"]
                )
                for h in range(n):
                    roles = ("easy",) if p == 6 else ("main", "tuned")
                    for name in roles:
                        i = sim.arms(p).index(name) + h * len(sim.arms(p))
                        rec = (
                            lane(c, h, p, name, fields[:, i, 0], result[i, 0])
                            if p == 6
                            else physical(c, h, p, name, fields[:, i, 0], result[i, 0])
                        )
                        (lanes if p == 6 else estimates).append(rec)
                del fields, body, result
    write_csv(out / "easy_spot.csv", lanes)
    write_csv(out / "intervals.csv", estimates)
    return len(lanes), len(estimates)


if __name__ == "__main__":
    g = Path(sys.argv[1])
    print(prove(g, g / "score"))

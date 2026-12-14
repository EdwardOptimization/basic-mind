"""Independent arm and cluster check from raw financial columns and inverse PVP seat rotation.
Read only NumPy archives and two JSON files. No campaign module is imported.
"""

import numpy as np, itertools, sys, json
from pathlib import Path
from fractions import Fraction as Q

if not __debug__:
    raise RuntimeError("verification needs assertions")
root = Path(sys.argv[1]).resolve()
tests = json.loads((root / "score/tests.json").read_text())["tests"]
design = json.loads((root / "design.json").read_text())
col = {n: j for j, n in enumerate(design["columns"])}
others = ["blank", "nodiff", "nosynapse", "sham", "singlespine", "tuned", "unicell"]
lineups = list(itertools.combinations(others, 5))
assert len(lineups) == 21
assert len(tests) == 48
total = valid = 0
for c in range(16):
    with np.load(root / ("local" if c < 10 else "cloud/out") / ("c%02d.npz" % c)) as z:
        exposures = [z["p%d" % p] for p in range(7)]
        for p, m in enumerate(exposures):
            assert (
                m[..., col["CASH"]] - 620 * 240
                == m[..., col["EARLY"]]
                + m[..., col["LAST"]]
                - m[..., col["PAIN"]]
                - sum(
                    m[..., col[k]] for k in ["MOTION", "RENT", "CONSTRUCTION", "WIRING"]
                )
            ).all()
            assert (
                m[..., col["R"]] == np.maximum(0, m[..., col["CASH"]] - 620 * 240)
            ).all()
            assert not ((m[..., col["DEAD"]] > 0) & (m[..., col["R"]] > 0)).any()
            if 3 <= p <= 5:
                exposures[p] = np.stack(
                    [np.roll(v, -(k % 6), axis=1) for k, v in enumerate(m)]
                )
            total += np.prod(m.shape[:-1])

        def single(t, p):
            m = exposures[p]
            name = t["name"]
            group = t["group"]
            positions = design["arms"][p]

            def d(k, who, what, den=240):
                return Q(int(k[who, :, col[what]].sum()), len(k[who]) * den)

            if p == 6:
                a = m[:, :, 0].transpose((1, 0, 2))
                if name in (
                    "complex_cells",
                    "complex_links",
                    "save_body",
                    "save_links",
                ):
                    i, j = (1, 2) if name.startswith("complex") else (3, 0)
                    ok = (a[i, :, 1] > 0) & (a[j, :, 1] > 0)
                    if not ok.any():
                        return None
                    k = col["END_E" if "links" in name else "END_N"]
                    scale = {"save_body": 86, "save_links": 3}.get(name, 1)
                    return Q(
                        int((a[i, ok, k] - a[j, ok, k]).sum()) * scale,
                        int(ok.sum()) * 24 * 88,
                    )
                return d(a, 0, "R") - d(a, positions.index(name), "R")
            if group == "battle" and p >= 3:
                z = m[:, 0, :, :].reshape((21, 6, 6, -1))
                dy = 0
                for i, ls in enumerate(lineups):
                    if name in ls:
                        dy += int(
                            (z[i, :, 0, 0] - z[i, :, 1 + ls.index(name), 0]).sum()
                        )
                return Q(dy, 90 * 240)
            a = m[:, :, 0].transpose((1, 0, 2))
            if group == "battle" or group == "fork":
                return d(a, 0, "R") - d(a, positions.index(name), "R")
            if group == "contact":
                return d(a, positions.index("unbounded"), "PAIN") - d(a, 0, "PAIN")
            if name == "per_lap":
                count = (40, 120, 40)[p % 3]
                return d(a, 0, "HIT", count) - d(
                    a, positions.index("single_spine"), "HIT", count
                )
            assert name == "opposite_b"
            return Q(
                int(a[0, :, col["GOOD"]].sum()), int(a[0, :, col["PAIRS"]].sum())
            ) - Q(1, 2)

        for t in tests:
            panels = {"solo": [0, 1, 2], "pvp": [3, 4, 5], "change": [6]}[t["field"]]
            measured = [single(t, p) for p in panels]
            value = (
                round(sum(measured) * 10**9 / len(panels))
                if None not in measured
                else None
            )
            assert value == t["contrasts"][c], (c, t["name"], value, t["contrasts"][c])
            valid += value != None
assert valid == 762 and total == 541440
print(
    "standalone raw-arm reconstruction, inverse seat rotation, 541440 energy books and all 48x16 contrasts checked including 6 missing. No differences."
)

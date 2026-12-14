"""Post-registration description on the frozen deployment. No new worlds, optimization or gates.
Intersect factual arrival masks before pairing the two competitors. Read common signals only.
"""

from pathlib import Path
import sys, json
import numpy as np
from score162 import Tables, INDEX as K, LAPS, combine, write_csv, put


def pairs(l, r):
    # A block is 20 scheduled laps per animal. Opponents have the same impulses b and c.
    # Return counts per side on the *same* two physical laps for each opposite-b pair.
    out = np.zeros((2, 12), dtype=np.int64)
    for a, b in zip(l, r, strict=True):
        for j in range(K["ELIG1"], len(a), 4):
            both = int(a[j] & b[j])
            if not both:
                continue
            assert (both & int(a[j + 1] ^ b[j + 1])) == 0
            assert (both & int(a[j + 2] ^ b[j + 2])) == 0
            for h, x in enumerate((a, b)):
                acc = int(x[j + 3])
                out[h, 0] += both.bit_count()
                out[h, 1] += (both & acc).bit_count()
                for begin in (0, 15):
                    group = both & (31 << begin)
                    slot = 4 if begin == 0 else 6
                    out[h, slot] += group.bit_count()
                    out[h, slot + 1] += (group & acc).bit_count()
                # Keep matching end-of-segment opportunities in both bodies for each ordinal.
                opening = both & (both >> 15) & 31
                out[h, 8] += opening.bit_count()
                out[h, 9] += (opening & acc).bit_count()
                out[h, 10] += opening.bit_count()
                out[h, 11] += ((opening << 15) & acc).bit_count()
            for near in (0, 1):
                group = both & (int(a[j + 2]) if near else ~int(a[j + 2]))
                low = group & ~int(a[j + 1])
                high = group & int(a[j + 1])
                while low and high:
                    p = (low & -low) | (high & -high)
                    low &= low - 1
                    high &= high - 1
                    for h, x in enumerate((a, b)):
                        out[h, 2] += 2
                        out[h, 3] += (p & int(x[j + 3])).bit_count()
    assert np.array_equal(out[0, ::2], out[1, ::2])
    return out


def reachability(data, dest):
    """Conservative upper bound on the very first mitosis in the six battle panels.
    See MECHANISM.md. Treat stress, gap and projection as independent maxima,
    which can only overestimate possible recruitment.
    """
    near_clear = 108 + 200 + 127 + 124 + 127
    near_strip = 127 + 127 + 124 + 127 + (125 * 119) // 128 + (125 * 38) // 128
    limit = max(near_clear, near_strip)
    assert limit == 686
    rows = []
    for tag, index in [("main", 0), ("tuned", 9)]:
        for c, seq in enumerate(data.dna[:, index].astype(int)):
            g = list(map(int, seq))
            assert max(map(abs, g)) <= 48
            x, y, u, v, w = g[92:97]
            ceiling = (
                x
                + limit * (48 + y) // 256
                + 255 * (48 + u) // 256
                + 127 * max(v, 0) // 64
                - (48 + w) // 32
                - 16
            )
            facts = {
                k: sum(int(data.panels[p][tag][c, :, K[k]].sum()) for p in range(6))
                for k in ["CHILD", "BONDS", "LONG_B", "READ_B", "RESID_B"]
            }
            assert ceiling > 0 or not any(facts.values())
            rows.append(
                dict(
                    role=tag,
                    cluster=c,
                    bias=x,
                    novelty=y,
                    stress=u,
                    salience=v,
                    rent=w,
                    nonzero_spines=sum(n != 0 for n in g[108:112]),
                    max_gap=limit,
                    upper=ceiling,
                    blocked=int(ceiling <= 0),
                    **facts,
                )
            )
    write_csv(dest / "reach.csv", rows)


def summarize(root, dest):
    data = Tables(root)
    reachability(data, dest)
    both = []
    columns = "common common_right pair pair_right leading leading_right trailing trailing_right first_same first_same_right last_same last_same_right".split()
    counters = "CHILD BONDS TIME MOTORS SILENT DEAD POST_OPEN POST_RIDGE_LAP POST_SHEAR POST_RIDGE QUAL HIT PAIRS GOOD READ_B POST_DISK POST_EMPTY_DISK POST_RICH_LAP POST_EMPTY_EARLY DISK_ACTOR WALL_ACTOR POST_WORK DISK_CLEAR7 WALL_CLEAR7 DISK_CONTACT WALL_CONTACT DISK_PHIZ WALL_PHIZ".split()
    for key, ps in [("solo", range(3)), ("pvp", range(3, 6))]:
        for p in ps:
            a = data.matched[p, "tuned"]
            b = data.panels[p]["tuned"]
            assert a.shape == b.shape
            for c in range(16):
                sample = pairs(a[c], b[c])
                for i, (tag, obs) in enumerate([("main", a[c]), ("tuned", b[c])]):
                    stamps = obs[:, K["PRE_CASH"]]
                    row = dict(
                        field=key,
                        panel=p,
                        cluster=c,
                        role=tag,
                        births=len(obs),
                        post_planned=len(obs) * (LAPS[p] - 20),
                        alive_at_change=int((stamps > 0).sum()),
                        profitable=int((obs[:, K["R"]] > 0).sum()),
                        **dict(zip(columns, map(int, sample[i]))),
                    )
                    row.update(
                        {x: int(obs[:, K[x]].sum(dtype=np.int64)) for x in counters}
                    )
                    assert row["pair"] <= row["common"] <= row["QUAL"]
                    assert row["DISK_CONTACT"] == row["DISK_CLEAR7"]
                    assert row["WALL_CONTACT"] == row["WALL_CLEAR7"]
                    both.append(row)
    write_csv(dest / "overlap.csv", both)
    results = {}
    for key, ps in [("solo", range(3)), ("pvp", range(3, 6))]:
        rates = {}
        for tag in ("main", "tuned"):
            rows = [x for x in both if x["field"] == key and x["role"] == tag]
            assert len(rows) == 48
            nonzero = sum(x["pair"] > 0 for x in rows)
            whole = data.opportunities(ps, tag, "PAIRS", "GOOD")
            rates[tag] = {
                "valid_panels": nonzero,
                "whole_equal": float(combine(whole)) if None not in whole else None,
                "whole_valid": sum(v is not None for v in whole),
            }
            for k in (
                "births",
                "post_planned",
                "alive_at_change",
                "profitable",
                *columns,
                *counters,
            ):
                rates[tag][k] = sum(x[k] for x in rows)
        results[key] = rates
    easy = []
    for i, r in enumerate(data.panels[6]["easy"]):
        train = data.panels[6]["complex"][i]
        easy.append(
            dict(
                cluster=i,
                survived=int((r[:, K["CASH"]] > 0).sum()),
                both=int(((r[:, K["CASH"]] > 0) & (train[:, K["CASH"]] > 0)).sum()),
                **{
                    k: int(r[:, K[k]].sum(dtype="i8"))
                    for k in (
                        "OPEN",
                        "CHILD",
                        "BONDS",
                        "ACT",
                        "HITWALL",
                        "BLOCKED",
                        "PAIN",
                        "EARLY",
                        "LAST",
                        "RENT",
                        "MOTION",
                        "R",
                    )
                },
            )
        )
    write_csv(dest / "easy.csv", easy)
    put(dest / "overlap.json", results)
    return results


if __name__ == "__main__":
    g = Path(sys.argv[1])
    print(json.dumps(summarize(g, g / "score"), indent=2))

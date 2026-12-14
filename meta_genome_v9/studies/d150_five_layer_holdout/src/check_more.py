"""Independent recomputation from NPZ, without importing the scorer or roster code.
Covers the 14 tests not reconstructed by tablecheck. Also check audit exceptions.
"""

from fractions import Fraction as F
import json
import sys
from pathlib import Path

import numpy as np


def laps_left(w, length):
    # Integer mixing at boundary j=1, not a rollout.
    x = (2654435761 * w + 0x57A81CBD + 0x9E3779B9 + 0x5A992D31 * 71) % 2**32
    x = (x ^ (x >> 16)) * 0x7FEB352D % 2**32
    x = (x ^ (x >> 15)) * 0x846CA68B % 2**32
    return length - 20 - (x ^ (x >> 16)) % 3


def verify(root):
    schema = json.loads((root / "design.json").read_text())
    tests = json.loads((root / "score/tests.json").read_text())["tests"]
    check = {
        (r["field"], r["name"]): r["contrasts"]
        for r in tests
        if r["group"] in {"tags", "memory", "structure"}
    }
    assert len(check) == 14
    positions = [0, 0]
    hits = [0, 0]
    checked = missing = deaths = 0
    prior = []

    def compare(k, c, items):
        nonlocal checked, missing
        z = None if None in items else round(sum(items) * 10**9 / len(items))
        assert z == check[k][c], (k, c, items, z, check[k][c])
        missing += z is None
        checked += 1

    for c in range(16):
        path = root / ("local" if c <= 9 else "cloud/out") / f"c{c:02}.npz"
        with np.load(path) as data:
            for mode, label in enumerate(["solo", "pvp"]):
                m = [96, 126][mode]
                width = [1, 6][mode]
                items = {k: [] for k in ["specific", "repair", "per_lap", "opposite_b"]}
                for j, life in enumerate([72, 144, 72]):
                    p = mode * 3 + j
                    k = np.arange(m)
                    block = data[f"p{p}"][k, :, k % width].astype("int64")
                    assert block.shape == (
                        m,
                        len(schema["arms"][p]),
                        len(schema["columns"]),
                    )

                    def get(arm, name):
                        return block[
                            :,
                            schema["arms"][p].index(arm),
                            schema["columns"].index(name),
                        ]

                    def tot(name, arm="main"):
                        return int(sum(get(arm, name)))

                    frozen = tot("R", "freeze_edges_intact") - tot(
                        "R", "freeze_edges_scrambled"
                    )
                    plastic = tot("R") - tot("R", "plastic_scrambled")
                    items["specific"].append(F(frozen, 240 * m))
                    items["repair"].append(F(frozen - plastic, 240 * m))
                    origin = 1_150_000_000 + p * 1_000_000 + c * 10_000
                    planned = sum(
                        laps_left(origin + r // width, life) for r in range(m)
                    )
                    hits[mode] += tot("HIT")
                    positions[mode] += planned
                    items["per_lap"].append(
                        F(tot("HIT") - tot("HIT", "single_spine"), planned)
                    )
                    pairs = tot("PAIRS")
                    assert pairs % 2 == 0 and 0 <= tot("GOOD") <= pairs
                    items["opposite_b"].append(
                        F(tot("GOOD"), pairs) - F(1, 2) if pairs else None
                    )

                    def flat(n):
                        return get("flatten_grn", n)

                    f = schema["arms"][p].index("flatten_grn")
                    short = (
                        (flat("POST_LIVE") == 1)
                        & (flat("DEAD") == 1)
                        & (flat("POST_ACT") == 0)
                    )
                    deaths += int(sum(short))
                    for i in np.flatnonzero(short):
                        assert np.array_equal(data[f"p{p}"][i, 0], data[f"p{p}"][i, f])
                        assert (
                            flat("POST_TAX")[i]
                            == 96 + 4 * flat("SWITCH_N")[i] + flat("SWITCH_E")[i]
                        )
                    viol = (flat("POST_MUTE") != 0) | (flat("POST_HETERO") != 0)
                    assert np.all(~viol | short)
                    for i in np.flatnonzero(viol):
                        prior.append(
                            (
                                c,
                                p,
                                int(i),
                                origin + int(i) // width,
                                int(flat("CASH")[i]),
                                int(flat("POST_TAX")[i]),
                            )
                        )
                for key, vals in items.items():
                    compare((label, key), c, vals)
            change = dict(
                zip(
                    schema["arms"][6],
                    data["p6"][:, :, 0, :].astype("int64").transpose(1, 0, 2),
                    strict=True,
                )
            )

            def col(role, field):
                return change[role][:, schema["columns"].index(field)]

            for name, l, r, meter, cost in [
                ("complex_cells", "complex", "easy", "END_N", 1),
                ("complex_links", "complex", "easy", "END_E", 1),
                ("save_body", "noprune", "relax", "END_N", 82),
                ("save_links", "noprune", "relax", "END_E", 3),
            ]:
                alive = np.minimum(col(l, "CASH"), col(r, "CASH")) > 0
                n = int(sum(alive))
                net = int(sum((col(l, meter) - col(r, meter))[alive]))
                compare(("change", name), c, [F(net * cost, 1344 * n) if n else None])
            for other in ["noprune", "keep_edges"]:
                compare(
                    ("change", other),
                    c,
                    [F(int(sum(col("relax", "R") - col(other, "R"))), 96 * 240)],
                )
    assert checked == 224
    assert len(prior) <= deaths
    print(
        "Tags, long memory and structural founder contrasts",
        checked,
        "exact, including",
        missing,
        "undefined",
    )
    print(
        "Planned post-switch laps",
        positions,
        "correct",
        hits,
        "pooled rates",
        [n / d for n, d in zip(hits, positions)],
    )
    print(
        "First-post-switch fatal rental rows",
        deaths,
        "with pre-intervention phenotype",
        prior,
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

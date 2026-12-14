"""Read-only independent cross-check of main contrasts and human-readable table cells."""

from pathlib import Path
import csv, sys, json, itertools, math
import numpy as np
from fractions import Fraction


def verify(root):
    tests = json.loads((root / "score/tests.json").read_text())["tests"]
    by_key = {(t["group"], t["field"], t["name"]): t for t in tests}
    report_rows = []
    for line in (root / "REPORT.md").read_text().splitlines():
        if line.startswith(("|单机|", "|六人|")):
            items = line.strip("|").split("|")
            if len(items) != 9:
                continue
            test = by_key["battle", "solo" if items[0] == "单机" else "pvp", items[1]]
            for idx, name in [
                (2, "left"),
                (3, "right"),
                (4, "delta"),
                (5, "lower"),
                (6, "wins"),
                (7, "p_corr"),
            ]:
                got = float(items[idx].replace("−", "-").replace(",", ""))
                assert abs(got - test[name]) <= (0.0000051 if idx == 7 else 0.00501), (
                    name,
                    items,
                    test[name],
                )
            assert (items[8] == "是") == test["pass_gate"]
            report_rows.append((items[0], items[1]))
    assert len(set(report_rows)) == 14
    order = [
        "main",
        "sham",
        "unicell",
        "nosynapse",
        "nodiff",
        "singlespine",
        "private",
        "neutral",
        "blank",
        "tuned",
    ]
    opponents = sorted(set(order) - {"main", "private", "neutral"})
    teams = list(itertools.combinations(opponents, 5))
    variants = [
        "flatten_grn",
        "single_spine",
        "unsynapse",
        "freeze_edges_intact",
        "freeze_edges_scrambled",
        "plastic_scrambled",
        "stop",
        "lone",
        "mute_silent",
        "pool_ctx",
        "no_bootstrap",
        "echo",
        "unhold",
        "no_relax",
        "unbounded",
        "all_near",
        "unstable",
    ]
    checked = 0
    for c in range(16):
        with np.load(
            root / ("local" if c < 10 else "cloud/out") / f"c{c:02d}.npz"
        ) as z:
            for tag, offset in [("solo", 0), ("pvp", 3)]:
                energy = [
                    z["p" + str(p)][..., 0].astype(np.int64)
                    for p in range(offset, offset + 3)
                ]
                for other in opponents + variants:
                    truth = by_key[
                        "battle" if other in opponents else "fork", tag, other
                    ]
                    differences = []
                    for a in energy:
                        if not offset:
                            delta = (
                                a[:, 0, 0] - a[:, (order + variants).index(other), 0]
                            )
                        else:
                            delta = []
                            for i, group in enumerate(teams):
                                if other in opponents and other not in group:
                                    continue
                                for seat in range(6):
                                    row = a[i * 6 + seat]
                                    if other in opponents:
                                        alt = row[
                                            0, (seat + 1 + group.index(other)) % 6
                                        ]
                                    else:
                                        alt = row[1 + variants.index(other), seat]
                                    delta.append(row[0, seat] - alt)
                            assert len(delta) == (90 if other in opponents else 126)
                        differences.append(Fraction(int(sum(delta)), len(delta) * 240))
                    expected = round(sum(differences) * 10**9 / 3)
                    assert expected == truth["contrasts"][c], (c, tag, other)
                    checked += 1
    print(
        "Independent roster, cyclic seats and same-history R contrasts",
        checked,
        "exact, report rows",
        len(report_rows),
        "match",
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

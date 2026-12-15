"""Compact, dependency-free, offline paired viewer built from the audited result files."""

import csv
import json
from .panel import R, HERE, ARMS, LAYERS


def build():
    def table(stem):
        with (R / (stem + ".csv")).open() as f:
            return list(csv.DictReader(f))

    observations = {(r["key"], r["arm"]): r for r in table("risk_worlds")}
    fields = (
        "solved",
        "joint",
        "broken",
        "any_broken",
        "first_broken",
        "first_solved",
        "plan_change",
    )
    columns = (
        "peak_N",
        "limit_N",
        "peak_t",
        "peak_sub",
        "upper",
        "seen",
        "kin",
        "admitted",
    )
    data = {}
    for r in table("worlds"):
        k, a = r["target"], r["arm"]
        m = observations[k, a]
        rec = data.setdefault(
            k, {"k": k, "s": r["layer"], "i": int(r["index"]), "a": {}}
        )
        rec["a"][a] = [
            *(int(r[j]) for j in fields),
            *(round(float(m[j]), 5) for j in columns),
            r["donor"],
        ]
    bundle = dict(arms=list(ARMS), layers=list(LAYERS), worlds=list(data.values()))
    return (
        (HERE / "paired.html")
        .read_text()
        .replace("__BUNDLE__", json.dumps(bundle, separators=(",", ":")))
    )


if __name__ == "__main__":
    (R / "paired_view.html").write_text(build())

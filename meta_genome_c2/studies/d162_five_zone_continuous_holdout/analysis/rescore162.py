"""Independent tail via subset sums and inversion, bootstrap via cluster frequency counts."""

import numpy as np
from pathlib import Path
import json, csv, sys
from math import isclose


def sums(z):
    pool = [0]
    for item in z:
        pool = pool + [a + item for a in pool]
    return pool


def check(path):
    payload = json.loads((path / "tests.json").read_text())
    csvrows = list(csv.DictReader((path / "gates.csv").open()))
    assert len(csvrows) == len(payload["tests"]) == 48
    choices = (
        np.random.default_rng(162951).integers(16, size=3200000).reshape(200000, 16)
    )
    freq = np.stack([(choices == i).sum(1) for i in range(16)], axis=1)
    delta = 199999 * 0.05 / 48
    decided = valid = 0
    for v, row in zip(payload["tests"], csvrows):
        assert all(str(v[k]) == row[k] for k in row if v[k] is not None)
        x = v["contrasts"]
        assert len(x) == 16
        if None in x:
            assert "incomplete" in v["reason"] and v["p"] is None and not v["pass_gate"]
            continue
        valid += 1
        # Sum(sign*d) >= sum(d) iff sum over flipped subset <= 0.
        a, b = sums(x[:8]), np.sort(sums(x[8:]))
        extreme = int(np.searchsorted(b, -np.asarray(a), side="right").sum())
        assert extreme == v["tail"] and min(1, extreme * 48 / (2**16)) == v["p_corr"]
        samples = np.sort(freq @ np.asarray(x, dtype=np.int64))
        low = (
            np.interp(
                delta,
                np.arange(int(delta), int(delta) + 2),
                samples[int(delta) : int(delta) + 2],
            )
            / 16e9
        )
        assert isclose(v["lower"], low, rel_tol=1e-12, abs_tol=1e-11)
        passed = (
            sum(x) > 0
            and low > 0
            and 48 * extreme / 65536 <= 0.05
            and (v["targets"] is None or sum(v["targets"]) > 0)
        )
        assert bool(passed) == v["pass_gate"]
        decided += int(passed)
    assert decided == payload["passed"]
    print(
        "48 CSV/JSON rows. Independent subset tails and frequency bootstrap:",
        valid,
        "defined,",
        48 - valid,
        "incomplete,",
        decided,
        "passed, discrepancies=0",
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))

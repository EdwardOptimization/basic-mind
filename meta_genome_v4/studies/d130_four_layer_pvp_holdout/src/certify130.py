"""Second implementation of every primary statistic. Only consumes frozen compact blocks.
No imports from the simulator, roster generator, first scorer, or cluster library.
"""

import numpy as np
from fractions import Fraction
from pathlib import Path
import sys, json, hashlib, math
from numpy.testing import assert_array_equal as eq


def read(root):
    return json.loads(root.read_text())


def columns(folder, panel, name, slot):
    files = sorted((folder / "small").glob(f"{panel}-{name}-*.npz"))
    assert files
    scalar = []
    bills = []
    current = 0
    for file in files:
        with np.load(file) as d:
            a = d["summary"]
            b = d["book"]
            n, t = a.shape[:2]
            assert int(file.stem.split("-")[-1]) == current
            assert t == (6 if panel.startswith("p_") else 1)
            row = np.arange(n)
            seek = (current + row + slot) % t
            scalar.append(a[row, seek, :])
            bills.append(b[row, :, seek, :])
            current += n
    total = np.concatenate(scalar).astype("i8")
    f = np.concatenate(bills).astype("i8")
    eq(total[:, 0], f[:, -1, 52])
    value = f[..., 6].sum(axis=1) - f[..., [8, 10, 11, 12, 13, 15]].sum(axis=(1, 2))
    eq(value, total[:, 0] - 43200)
    eq(f[..., 8].sum(axis=1), total[:, 13])
    return f, np.column_stack(
        [
            np.clip(value, 0, None),
            f[..., 8].sum(axis=1),
            (value > -43200),
            f[..., 1].sum(axis=1),
            f[:, 4:, 27].sum(axis=1),
        ]
    )


def verify(root, folder, scored, out):
    results = read(scored / "tests.json")
    answer = read(scored / "verdict.json")
    assert len(results) == 22
    fixture = read(root / "request.json")["fixture"]
    assert fixture == answer["fixture"]
    sets = {}
    sidechecks = {}
    for tag, group in [("solo", "s_"), ("pvp", "p_")]:
        totals = {}
        for r in ["aba", "repeat", "abc"]:
            name = group + r
            for role in ["main", "tuned", "unicell", "blank", "sham", "stop", "unwire", "lone", "noplan"]:
                line = role
                slot = 0
                if tag == "pvp" and role in ["tuned", "unicell", "blank", "sham"]:
                    slot = ["main", "tuned", "unicell", "blank", "sham"].index(role)
                    line = "main"
                book, x = columns(folder, name, line, slot)
                assert (
                    len(x) == (16 if group == "s_" else 96)
                    if fixture
                    else len(x) == (4096 if group == "s_" else 3072)
                )
                totals.setdefault(role, []).append(x.reshape(16, -1, 5))
        z = {k: np.hstack(v) for k, v in totals.items()}
        unit = z["main"].shape[1] * 60
        for role in z:
            if role != "main":
                sets[tag + "_" + role] = ((z["main"][:, :, 0] - z[role][:, :, 0]).sum(axis=1).tolist(), unit)
        full = z["main"].sum(axis=(0, 1))
        null = z["noplan"].sum(axis=(0, 1))
        assert null[4] == 0
        sidechecks[tag] = dict(
            alive_delta=int(full[2] - null[2]),
            actions_delta=int(full[3] - null[3]),
            post_change_reroute=int(full[4]),
        )
        sets[tag + "_injury"] = ((z["noplan"][:, :, 1] - z["main"][:, :, 1]).sum(axis=1).tolist(), unit)
    home = {}
    for name in ("complex", "simple", "turn", "noprune"):
        b, x = columns(folder, "comfort", name, 0)
        assert b.shape[1] == 12 and len(b) == (16 if fixture else 4096)
        home[name] = b.reshape(16, -1, 12, 55)

    def both(first, second):
        return (home[first][:, :, -1, 52] > 0) & (home[second][:, :, -1, 52] > 0)

    def tally(x, time, cols):
        return x[:, :, time][:, :, :, cols].sum(axis=(2, 3))

    pair = both("turn", "noprune")
    scale = both("complex", "simple")
    start = slice(5, 6)
    last = slice(10, 12)

    def ratio(m, values, denom):
        return [
            round(Fraction(sum(map(int, v[ok])) * 10**9, int(ok.sum()) * denom)) if ok.sum() else None
            for ok, v in zip(m, values)
        ]

    active = tally(home["turn"], last, [15])
    blocks = tally(home["noprune"], last, [15])
    other = tally(home["complex"], last, [15]) - tally(home["simple"], last, [15])
    energy = tally(home["noprune"], last, [13, 15]) - tally(home["turn"], last, [13, 15])
    sets["comfort_scale"] = (ratio(scale, other, 768), 10**9)
    sets["comfort_space"] = (ratio(pair, (blocks - active) * 40, 768), 10**9)
    sets["comfort_energy"] = (ratio(pair, energy, 46080), 10**9)
    r = lambda q: np.clip(q[:, :, -1, 52] - 43200, 0, None)
    sets["comfort_R"] = (
        (r(home["turn"]) - r(home["noprune"])).sum(axis=1).tolist(),
        home["turn"].shape[1] * 60,
    )
    contraction = ratio(pair, 40 * (2 * tally(home["turn"], start, [15]) - active), 768)
    deaths = {k: int((x[:, :, -1, 52] <= 0).sum()) for k, x in home.items()}
    recovered = int(tally(home["turn"], slice(6, 12), [18])[pair].sum())
    details = read(scored / "comfort.json")
    assert details["pair_counts"] == pair.sum(axis=1).tolist()
    assert details["scale_counts"] == scale.sum(axis=1).tolist()
    assert details["shrink_nanobytes"] == contraction and int(sum(details["post_prunes"])) == recovered
    assert set(sets) == set(results)
    raw = np.random.default_rng(130417).choice(16, (200000, 16), replace=True)
    support = {}
    cert = {}
    for name, (nums, den) in sets.items():
        x = results[name]
        assert x["raw"] == nums and x["scale"] == den
        if None in nums:
            assert not x["available"] and not x["passes"]
            support[name] = False
            cert[name] = dict(empty=True)
            continue
        # A sign flip reaches the observed score iff the sum of flipped coordinates is nonpositive.
        subsets = [0]
        for delta in nums:
            subsets += [v + delta for v in subsets]
        ge = sum(v <= 0 for v in subsets)
        assert ge == x["p_ge"] and x["p_denominator"] == 65536
        v = np.array(nums, "i8")
        sample = np.take(v, raw).sum(axis=1)
        assert hashlib.sha256(sample.tobytes()).hexdigest() == x["bootstrap_hash"]
        q = float(np.quantile(sample, 0.05 / 22, method="linear") / (16 * den))
        assert math.isclose(q, x["lower"], rel_tol=1e-10, abs_tol=1e-8)
        eq(float(np.sum(v) / (16 * den)), x["mean"])
        assert min(1.0, 22 * ge / 65536) == x["p_corrected"]
        support[name] = bool(ge * 22 * 20 <= 65536 and q > 0 and sum(nums) > 0)
        assert support[name] == x["passes"]
        cert[name] = dict(passed=support[name], p_ge=ge, lower=q)
    for side, counters in sidechecks.items():
        good = counters["post_change_reroute"] > 0 and (
            support[side + "_noplan"]
            or (support[side + "_injury"] and min(counters["alive_delta"], counters["actions_delta"]) >= 0)
        )
        assert dict(**counters, supported=good) == answer["planning"][side]
        assert (
            support[side + "_unwire"] == answer["wiring"][side]
            and support[side + "_lone"] == answer["lone"][side]
        )
        assert support[side + "_stop"] == answer["growth"][side]
    bothwins = all(
        support[a + "_" + b] for a in ["solo", "pvp"] for b in ["tuned", "unicell", "blank", "sham"]
    )
    healthy = (
        deaths["turn"] <= deaths["noprune"]
        and recovered > 0
        and None not in contraction
        and sum(contraction) > 0
    )
    downsized = healthy and all(support["comfort_" + item] for item in ["space", "energy", "R"])
    assert (
        answer["dual"] == bothwins
        and answer["economy"] == downsized
        and answer["scaling"] == support["comfort_scale"]
    )
    assert answer["paired_tests"] == sum(support.values())
    with out.open("x") as f:
        json.dump(
            dict(fixture=fixture, results=cert, equality=True, discrepancies=0), f, indent=1, sort_keys=True
        )
    print(
        "independent checks verified",
        len(cert),
        "missing denominator",
        sum("empty" in r for r in cert.values()),
    )


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))

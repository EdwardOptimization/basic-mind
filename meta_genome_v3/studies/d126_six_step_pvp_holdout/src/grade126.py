"""The complete preregistered test family, isolated from simulation.
Each integer vector has exactly one value per founder. No arm or metric selection."""

import csv, math
from frame126 import *
from paired import test_effect, independent, ONE, ratio, rounded


def table(file, rows):
    with file.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def rotate(p, sums):
    assert sums.shape[0] == 16 and sums.shape[1] == len(layout(p))
    if not team(p):
        return sums
    # Physical seat k contains actor k-r. Pull each 6-seat line back to actor order.
    teams = sums.reshape(16, 6, 3, 6, *sums.shape[2:])
    restored = sum(np.roll(teams[:, r], -r, axis=2) for r in range(6))
    return restored.reshape(16, 18, *sums.shape[2:])


def comfort_inputs(raw):
    assert raw.shape[1:] == (3, 18, 80)
    matched = (raw[:, 0, 0, 27] == 1) & (raw[:, 1, 0, 27] == 1)
    a = raw[matched, 0]
    b = raw[matched, 1]
    return np.asarray(
        [
            len(a),
            a[:, 4, 22].sum(),
            b[:, 4, 22].sum(),
            a[:, 4, 5].sum() + a[:, 4, 36].sum(),
            b[:, 4, 5].sum() + b[:, 4, 36].sum(),
            a[:, 3, 22].sum(),
            a[:, 2, 40].sum(),
        ],
        dtype="i8",
    )


def decompose(rolled, comfort):
    # Canonical axes: [founder, role, window, metric]. PVP rows are three modes x six roles.
    tests = []

    def add(tag, vec, unit, measure):
        if vec is not None:
            vec = np.asarray(vec)
            assert vec.shape == (16,) and vec.dtype.kind == "i"
        tests.append((tag, vec, unit, measure))

    zero = []
    for mode, p in (("solo", 0), ("pvp", 3)):
        z = sum(rolled[j][:, :6] for j in range(p, p + 3))
        denom = 3 * (512 if p == 0 else 64 * 6)
        for j in (1, 2, 4, 5):
            add(f"{mode}.R.{ROLES[j]}", z[:, 0, 0, 1] - z[:, j, 0, 1], denom * 64, "energy/birth")
        ratio_diff = None
        if np.all(z[:, [0, 2], 2, 3] > 0):
            rr = ratio(z[:, [0, 2], 2, 38], z[:, [0, 2], 2, 3])
            ratio_diff = rr[:, 1] - rr[:, 0]
        zero.append((mode + ".zero", ratio_diff, ONE // 100, "percentage_points"))
    a = sum(rolled[p] for p in (0, 1, 2))
    add("plan.R", a[:, 0, 0, 1] - a[:, 10, 0, 1], 1536 * 64, "energy/birth")
    add("plan.damage", a[:, 10, 0, 9] - a[:, 0, 0, 9], 1536 * 64, "damage/birth")
    add("plan.death", a[:, 0, 0, 27] - a[:, 10, 0, 27], 1, "deaths/1536")
    add("branch.R", a[:, 0, 0, 1] - a[:, 11, 0, 1], 1536 * 64, "energy/birth")
    c = rolled[6]
    add("prune.R", c[:, 0, 0, 1] - c[:, 1, 0, 1], 512 * 64, "energy/birth")
    count = comfort[:, 0]
    downsized = None
    for k, tag, scale, unit in [(1, "prune.bytes", 1, "bytes/tick"), (3, "prune.cost", 64, "energy/tick")]:
        d = None
        if np.all(count > 0):
            last = count * 6 * 256 * scale
            d = ratio(comfort[:, k + 1], last) - ratio(comfort[:, k], last)
            if k == 1:
                downsized = ratio(comfort[:, 5], count * 6 * 128) - ratio(comfort[:, 1], last)
        add(tag, d, ONE, unit)
    for item in zero:
        add(*item)
    assert len(tests) == 17
    # Independent nonstatistical conditions remain mandatory also if a statistical test fails.
    idle = []
    for p in range(6):
        open_moves = int(rolled[p][:, 0, 2, 3].sum())
        closed = int(rolled[p][:, 0, 2, 38].sum())
        idle.append(
            dict(
                panel=PANELS[p],
                moves=open_moves,
                zero=closed,
                share=None if not open_moves else closed / open_moves,
                under=bool(open_moves and closed * 20 < open_moves),
            )
        )
    other = dict(
        zero_panels=idle,
        exposure_delta=int(a[:, 0, 0, 3].sum() - a[:, 10, 0, 3].sum()),
        survival_delta=int(a[:, 0, 0, 27].sum() - a[:, 10, 0, 27].sum()),
        comfort_alive_delta=int(c[:, 0, 0, 27].sum() - c[:, 1, 0, 27].sum()),
        matched=int(count.sum()),
        paired_prunes=int(comfort[:, 6].sum()),
        own_decline=None if downsized is None else int(downsized.sum()) / (16 * ONE),
    )
    return tests, other


def decision(tests, conditions):
    lines = []
    by_seed = []
    good = {}
    for name, d, unit, measure in tests:
        if d is None:
            result = dict(
                effect=None,
                lower=None,
                tails=None,
                p=None,
                adjusted=None,
                wins=None,
                ties=None,
                losses=None,
                passes=False,
            )
        else:
            result = test_effect(d, unit)
            t, b, pass2 = independent(d, unit)
            assert t == result["tails"] and pass2 == result["passes"]
            assert math.isclose(b, result["lower"], abs_tol=1e-9, rel_tol=1e-11)
        good[name] = result["passes"]
        lines.append(dict(test=name, unit=measure, **result))
        by_seed.extend(
            dict(
                test=name,
                founder=i,
                numerator=None if d is None else int(d[i]),
                denominator=unit,
                difference=None if d is None else int(d[i]) / unit,
            )
            for i in range(16)
        )
    assert len(good) == 17
    eight = all(good[k] for k in good if k.startswith(("solo.R.", "pvp.R.")))
    no_idle = good["solo.zero"] and good["pvp.zero"] and all(q["under"] for q in conditions["zero_panels"])
    planning = (
        good["plan.R"]
        or good["plan.death"]
        or (good["plan.damage"] and conditions["exposure_delta"] >= 0 and conditions["survival_delta"] >= 0)
    )
    downsizing = (
        good["prune.R"]
        and good["prune.cost"]
        and good["prune.bytes"]
        and conditions["comfort_alive_delta"] >= 0
        and conditions["paired_prunes"] > 0
        and conditions["own_decline"] is not None
        and conditions["own_decline"] > 0
    )
    result = dict(
        comparisons=eight,
        low_inactivity=no_idle,
        competition=eight and no_idle,
        lookahead=planning,
        branching=good["branch.R"],
        apoptosis=downsizing,
        **conditions,
    )
    result["scientific_joint"] = bool(result["competition"] and planning and result["branching"] and downsizing)
    result["passed_directions"] = int(sum(good.values()))
    return lines, by_seed, result


def second_vectors(raw, comfort):
    # Different layout and unit conversion. Input only from compact tick accounting.
    land = []
    direct = []
    for p, z in enumerate(raw):
        assert z.dtype == np.int64
        if p < 3:
            land.append(z)
        elif p < 6:
            labels = np.array(layout(p))[:, 0]
            index = np.arange(108) // 6 % 3
            direct.append(np.stack([z[:, (labels == a) & (index == 0)].sum(axis=1) for a in range(6)], axis=1))
    home = np.sum(land, axis=0)
    party = np.sum(direct, axis=0)
    differences = {}
    for tag, data, n in (("solo", home, 1536), ("pvp", party, 1152)):
        for actor in [1, 2, 4, 5]:
            differences[tag + ".R." + ROLES[actor]] = (
                np.subtract(data[:, 0, 1], data[:, actor, 1]).tolist(),
                64 * n,
            )
        diff = None
        if data[:, [2, 0], 13].min() > 0:
            diff = [rounded(x[2, 14], x[2, 13]) - rounded(x[0, 14], x[0, 13]) for x in data]
        differences[tag + ".zero"] = (diff, 10_000_000)
    for name, col, minuend, sub, factor in [
        ("plan.R", 1, 0, 10, 98304),
        ("plan.damage", 5, 10, 0, 98304),
        ("plan.death", 2, 0, 10, 1),
        ("branch.R", 1, 0, 11, 98304),
    ]:
        differences[name] = ([int(b[minuend, col] - b[sub, col]) for b in home], factor)
    differences["prune.R"] = ((raw[6][:, 0, 1] - raw[6][:, 1, 1]).tolist(), 32768)
    for name, column, k in (("prune.cost", 3, 98304), ("prune.bytes", 1, 1536)):
        differences[name] = (
            None
            if min(comfort[:, 0]) == 0
            else [rounded(v[column + 1], int(v[0]) * k) - rounded(v[column], int(v[0]) * k) for v in comfort],
            ONE,
        )
    return differences


def finalize(root, raw, comfort, decoded, standalone):
    complete = [rotate(p, z) for p, z in enumerate(raw)]
    effects, extras = decompose(complete, comfort)
    eq(comfort, standalone)
    ref = second_vectors(decoded, standalone)
    for key, values, unit, _ in effects:
        a, b = ref[key]
        assert unit == b and (a is None) == (values is None)
        if a is not None:
            eq(values, a)
    tests, per, answer = decision(effects, extras)
    table(root / "tests.csv", tests)
    table(root / "contrasts.csv", per)
    table(
        root / "paired_comfort.csv",
        [
            dict(
                founder=i,
                **dict(zip("matched bytes_v3 bytes_off cost_v3 cost_off bytes_pre prunes".split(), row)),
            )
            for i, row in enumerate(comfort)
        ],
    )
    save(root / "verdict.json", answer)
    packet(root / "founders.npz", **{name: arr for name, arr in zip(PANELS, complete)})
    return answer

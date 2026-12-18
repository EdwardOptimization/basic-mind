"""Recompute the published 48E and 49P decisions from episode ledgers.

Offline. Requires Python 3.10+ and NumPy. Reads no experimental checkout,
creates no worlds, and does not import the runner or either scoring pipeline.
All thresholds and sidedness are fixed by the original experiment.
"""

import csv
from hashlib import sha256
import json
import lzma
from pathlib import Path
import runpy

import numpy as np

if not __debug__:
    raise RuntimeError("Run the verifier without Python optimization (-O).")

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "homogeneous_zygote_v5"
D = BASE / "phase48e_comprule"
COST = BASE / "phase49p_capcost"
UNITS = ["F_cap", "F_payback_energy", "F_payback_reversal"]
CRIT = {
    6: 2.680213470,
    8: 2.780714668,
    9: 2.821115106,
    10: 2.856905220,
    23: 3.129312921,
}


HAND = "c2621212be87877060eb235e5c71b2530fe26e7b9d3b2982dea24ce7d585cb4d"
MODELS = "CompRef ReplayMem LastOnly SingleItemOnly CopyDir NoMem Lin1CellRef".split()
AUTO = "Auto-Shared"
IND = "Auto-Indep"
WT = "HandLocalOp"
NEG = (0, 1, 2, 4, 8, 16)
ALL = (15, 16, 18, 20, 24, 32)
COMP = [(4, 2), (16, 8), (36, 24)]
SCALE = [(2, 4, 1), (8, 16, 4), (24, 16, 4), (24, 36, 16)]


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(x):
    return sha256(x).hexdigest()


def load(path):
    return json.loads(path.read_text())


def equal(x, y):
    if not np.array_equal(x, y):
        raise AssertionError(
            (
                np.shape(x),
                np.shape(y),
                np.asarray(x).ravel()[:6],
                np.asarray(y).ravel()[:6],
            )
        )


def close(x, y, limit=1.0e-8):
    diff = float(np.max(abs(np.asarray(x) - np.asarray(y))))
    assert diff <= limit, (diff, np.shape(x), np.shape(y))
    return diff


def job_id(j):
    num, ref, p, N, k, m, clone = j
    if ref < 7:
        assert p == -1 and N == k == 1 and num == ref * 3 + [2, 8, 24].index(m)
        return MODELS[ref], 0
    if p == 0:
        return WT, 0
    return [AUTO, IND, "RandInit"][(p - 1) // 6], int((p - 1) % 6)


def mask_pass(b):
    return (b[..., 1] > 0) & (b[..., 3] >= 16) & (b[..., 5] == 0)


def metric(d, b, n):
    """Reconstruct all 45 scores from a physical episode's own ledger."""
    good = mask_pass(b)
    alive = b[..., 1] > 0
    positive = b[..., 7] > 0
    wrong = b[..., 7] < 0
    neg = [(100 * (good & (b[..., 12] <= k))) for k in NEG]
    tot = [(100 * (good & (b[..., 9] >= 15) & (b[..., 9] <= k))) for k in ALL]
    assert not np.any((neg[0] > 0) & ~positive)
    d = np.broadcast_to(d[:, None, :], b.shape)
    return np.stack(
        [
            neg[0],
            100 * positive,
            100 * good,
            100 * alive,
            100 * (wrong | positive),
            100 * wrong,
            100 * (wrong & good),
            np.mean(neg[:5], axis=0),
            b[..., 12],
            b[..., 11],
            b[..., 11] + b[..., 12],
            b[..., 13],
            b[..., 14],
            good * b[..., 9],
            good * b[..., 8],
            b[..., 3],
            b[..., 4],
            b[..., 5],
            d[..., 15],
            d[..., 16],
            d[..., 0] * 0 + 0.5 * (n - 1),
            d[..., 17],
            d[..., 19],
            d[..., 18],
            d[..., 1],
            b[..., 2],
            b[..., 17],
            b[..., 19],
            b[..., 18],
            b[..., 1],
            b[..., 20],
            d[..., 16] + b[..., 11] + b[..., 12],
            d[..., 15] + b[..., 11] + b[..., 12],
            *neg,
            *tot,
        ],
        axis=-1,
    )


def split(job, book, branches, equal_label):
    """Compose views from unique tested directions. The pair is one question."""
    W = len(book)
    n = job[3]
    m = job[5]
    q = 1 if m == 2 else 4
    if job[-1]:
        return {("Limited", "Sh"): metric(book[:, 0], branches, n).mean(1)}
    out = {}
    for h, kind in enumerate(["Limited", "NoDemo"]):
        pair = branches[:, 1 + h * 2 * q : 1 + (h + 1) * 2 * q]
        fact = metric(book[:, h], pair[:, ::2], n)
        cf = metric(book[:, h], pair[:, 1::2], n)
        assert (fact[..., 0] + cf[..., 0] <= 100).all()
        out[kind, "Sh"] = fact.mean(1)
        out[kind, "In_RB"] = 0.5 * (fact + cf).mean(1)
        out[kind, "In_draw"] = np.where(equal_label[..., None], fact, cf).mean(1)
    for j, (kind, env) in enumerate(
        [("Mismatch", "Sh"), ("Full_Sh", "Sh"), ("Full_In", "In_draw")]
    ):
        out[kind, env] = metric(
            book[:, 2 + j], branches[:, 1 + (4 + j) * q : 1 + (5 + j) * q], n
        ).mean(1)
    for env in ["Sh", "In_draw"]:
        out["Seen", env] = metric(book[:, 0], branches[:, :1], n).reshape(W, -1)
    return out


def audit_intervals(stage, result):
    forecasts = {}

    def y(name, n, m, kind="Limited", env="Sh", j=0, clone=0):
        return result[name, n, m, clone, kind, env][..., j]

    def d(name, n, m, env="Sh"):
        return y(name, n, m, "Limited", env) - y(name, n, m, "NoDemo", env)

    def put(unit, name, sample, m, threshold, anti=False):
        forecasts[unit, name] = sample, m, threshold, anti

    def both(code, n, m, unit, a, b):
        delta = d(code, n, m)
        put(
            unit,
            a,
            delta,
            10 if unit in ("L1_Ref", "F_hand") else 9,
            30 if code != AUTO else 10,
        )
        put(
            unit,
            b,
            delta - d(code, n, m, "In_RB"),
            10 if code != AUTO else 9,
            30 if code != AUTO else 10,
        )

    for m in (2, 8, 24):
        both("CompRef", 1, m, "L1_Ref", f"CompRef.demo.M{m}", f"CompRef.DiD.M{m}")
        for kind, env in [("Full_Sh", "Sh"), ("Full_In", "In_draw"), ("Seen", "Sh")]:
            assert y("ReplayMem", 1, m, kind, env).mean() >= 85
        assert y("CompRef", 1, m, "Mismatch").mean() <= 10
        assert (
            y("CompRef", 1, m, "Mismatch", j=37).mean() >= 90
            and y("CompRef", 1, m, "Mismatch", j=3).mean() >= 95
        )
    for ref in MODELS[1:5]:
        put("L1_Ref", ref + ".demo.M24", d(ref, 1, 24), 10, 10, True)
    both(WT, 36, 24, "F_hand", "demo.M24.N36", "DiD.M24.N36")
    for kind, env in [("Mismatch", "Sh"), ("Limited", "In_draw")]:
        assert (
            y(WT, 36, 24, kind, env, 37).mean() >= 90
            and y(WT, 36, 24, kind, env, 3).mean() >= 95
        )
    assert y(WT, 36, 24, j=1).mean() >= 90
    assert (y(WT, 36, 24) - y(WT, 36, 24, clone=1)).mean() >= 30
    for (m, n, r), thresh in zip(SCALE, (20, 20, 15, 10)):
        put("F_hand", f"scale.M{m}.N{n}-{r}", y(WT, n, m) - y(WT, r, m), 10, thresh)
        put("F_hand", f"net.M{m}.N{n}-{r}", d(WT, n, m) - d(WT, r, m), 10, thresh - 5)
        if stage == "dev":
            unit = f"F_auto_scale:M{m}:N{n}-{r}"
            put(unit, "scale", y(AUTO, n, m) - y(AUTO, r, m), 8, 5)
            put(unit, "scale_net", d(AUTO, n, m) - d(AUTO, r, m), 8, 5)
    if stage == "dev":
        for n, m in COMP:
            unit = f"F_auto_comp:N{n}:M{m}"
            both(AUTO, n, m, unit, "demo", "DiD")
            put(unit, "train", d(AUTO, n, m) - d(IND, n, m), 9, 10)
    intervals = rows(D / stage / "intervals.csv")
    assert len(intervals) == len(forecasts) == (37 if stage == "dev" else 20)
    joint = {}
    failure = []
    err = 0.0
    for row in intervals:
        unit, metric = row["unit"], row["component"]
        raw, m, cut, anti = forecasts.pop((unit, metric))
        u = raw.mean(axis=0)
        assert (
            u.shape == (128,)
            and m == int(row["m"])
            and float(row["threshold_pp"]) == cut
        )
        se = u.std(ddof=1) / np.sqrt(128.0)
        mid = u.mean()
        lo, hi = mid - CRIT[m] * se, mid + CRIT[m] * se
        err = max(
            err,
            close(
                [mid, se, lo, hi],
                [float(row[k]) for k in ("mean_pp", "se_world", "lower", "upper")],
                1e-10,
            ),
        )
        test = (mid <= 0 if se == 0 else hi <= cut) if anti else (se > 0 and lo >= cut)
        assert test == (row["component_result"] == "pass")
        if not test:
            failure.append((unit, metric, hi))
        if unit.startswith("F_auto"):
            assert hi < cut and row["component_result"] == "excluded" and se > 0
            sign = raw.mean(1) > 0
            assert sum(sign) == int(row["positive_clusters"])
            joint[unit] = joint.get(unit, True) & sign
    assert not forecasts
    units = rows(D / stage / "units.csv")
    for g in units:
        if g["unit"] in joint:
            assert int(g["n_simultaneous_positive_clusters"]) == sum(joint[g["unit"]])
            assert g["joint_gate"] == "joint_requirement_excluded"
    if stage == "dev":
        assert len(failure) == 17
        assert (units[0]["joint_gate"], units[1]["joint_gate"]) == ("pass", "pass")
    else:
        assert len(failure) == 1 and failure[0][:2] == (
            "L1_Ref",
            "SingleItemOnly.demo.M24",
        )
        assert (units[0]["joint_gate"], units[1]["joint_gate"]) == (
            "not_passed",
            "descriptive_only",
        )
    print(stage, "intervals, max difference", len(intervals), err)


def meanpairs(values):
    return values.reshape(128, 2, *values.shape[1:]).mean(1)


def interval(x, m):
    assert x.shape[0] == 128
    se = x.std(0, ddof=1) / np.sqrt(128)
    mu = x.mean(0)
    return np.array([mu, se, mu - CRIT[m] * se, mu + CRIT[m] * se])


def onset(x):
    # One past the last nonpositive level. 24 is right censored.
    return 1 + np.where(x <= 0, np.arange(1, 24), 0).max(-1)


def gates(path, a, b):
    expected = {}
    hand = "HandLocalOp"

    def val(code, m, n=1, kind="Limited", env="Sh", metric=0):
        return a[code, m, n, kind, env][:, metric]

    def demo(code, m, n=1, env="Sh"):
        return val(code, m, n, "Limited", env) - val(code, m, n, "NoDemo", env)

    def check(key, effect, threshold, upper=False):
        assert key not in expected
        expected[key] = (effect, threshold, upper)

    for m in (2, 8, 24):
        effect = demo("CompRef", m)
        check(f"CompRef.demo.M{m}", effect, 30)
        check(f"CompRef.DiD.M{m}", effect - demo("CompRef", m, 1, "In_RB"), 30)
        for kind, env in [("Full_Sh", "Sh"), ("Full_In", "In_draw"), ("Seen", "Sh")]:
            assert val("ReplayMem", m, 1, kind, env).mean() >= 85
        assert val("CompRef", m, 1, "Mismatch").mean() <= 10
        assert val("CompRef", m, 1, "Mismatch", metric=37).mean() >= 90
        assert val("CompRef", m, 1, "Mismatch", metric=3).mean() >= 95
    for model in ["ReplayMem", "LastOnly", "SingleItemOnly", "CopyDir"]:
        check(model + ".demo.M24", demo(model, 24), 10, True)
    check("demo.M24.N36", demo(hand, 24, 36), 30)
    check("DiD.M24.N36", demo(hand, 24, 36) - demo(hand, 24, 36, "In_RB"), 30)
    for (m, hi, lo), thr in zip(SCALE, [20, 20, 15, 10]):
        key = f"M{m}.N{hi}-{lo}"
        check("scale." + key, val(hand, m, hi) - val(hand, m, lo), thr)
        check("net." + key, demo(hand, m, hi) - demo(hand, m, lo), thr - 5)
        assert (val(hand, m, hi) - val("Clone", m, hi)).mean() >= (
            30 if hi == 36 else 15
        )
    for kind, env in [("Mismatch", "Sh"), ("Limited", "In_draw")]:
        assert val(hand, 24, 36, kind, env, 37).mean() >= 90
        assert val(hand, 24, 36, kind, env, 3).mean() >= 95
    assert val(hand, 24, 36, metric=1).mean() >= 90
    e = meanpairs(b[8]["energy"] - b[4]["energy"])
    indep = meanpairs(b[9]["energy"] - b[5]["energy"])
    check("E23.Sh.36-16", e[:, -1], 200)
    check("E23.DiD.Sh-In_draw", (e - indep)[:, -1], 250)
    check(
        "E23.Sh.36-clone36", meanpairs((b[8]["energy"] - b[12]["energy"])[:, -1]), 1000
    )
    check("E1.Sh.36-16", e[:, 0], 0, True)
    if path.name == "dev":
        check("F_neg23.Sh.16-36", meanpairs((b[4]["F_neg"] - b[8]["F_neg"])[:, -1]), 8)
        check(
            "S_all_first23.Sh.16-36",
            meanpairs((b[4]["S_all_first"] - b[8]["S_all_first"])[:, -1]),
            8,
        )
    delta = 0
    for r in rows(path / "intervals.csv"):
        x, target, upper = expected.pop(r["component"])
        m = 6 if r["family"] == "F_payback" else 10
        assert (
            int(r["m"]) == m and int(r["df"]) == 127 and int(r["threshold"]) == target
        )
        v = interval(x, m)
        delta = max(
            delta,
            close(v, [float(r[k]) for k in ["mean", "se_world", "lower", "upper"]]),
        )
        passed = (v[3] <= target) if upper else (v[1] > 0 and v[2] >= target)
        assert passed == (r["component_result"] == "pass")
        if not passed:
            assert v[2] < target < v[3] and path.name == "dev"
    assert not expected and all(
        r["pass"] == "1" for r in rows(path / "point_gates.csv")
    )
    assert [r["unit"] for r in rows(path / "units.csv") if r["pass"] == "1"] == [
        "L1_Ref",
        *UNITS,
    ]
    mu, se, lower, upper = interval(e, 23)
    table = rows(path / "recovery.csv")
    close(
        np.array(
            [
                [float(r[k]) for k in ["delta_E", "SE_world", "lower", "upper"]]
                for r in table
            ]
        ),
        np.array([mu, se, lower, upper]).T,
    )
    actual = onset(e)
    equal(actual, [int(r["U_star"]) for r in rows(path / "recovery_worlds.csv")])
    print(
        "Break even mean, simultaneous bound, per-world quartiles & latest",
        onset(mu),
        onset(lower),
        np.percentile(actual, [25, 50, 75, 100]),
    )
    print(
        "Independent-label 36 minus 16 E23",
        round(indep[:, -1].mean(), 6),
        "maximum preregistered interval discrepancy",
        delta,
    )


def programs():
    path = ROOT / "homogeneous_zygote_v5" / D.name
    data = (D / "programs.bin").read_bytes()
    hand = (COST / "HandLocalOp.bin").read_bytes()
    assert len(data) == 19 * 5571 and digest(hand) == HAND
    assert runpy.run_path(str(path / "hand.py"))["generate_hand_localop_int8"]() == hand
    assert data[:5571] == hand
    for arm, name in enumerate([AUTO, IND]):
        for c in range(6):
            sub = D / "train" / name / str(c)
            for file, offset in [("init", 13), ("final", 1 + arm * 6)]:
                k = (offset + c) * 5571
                assert data[k : k + 5571] == (sub / (file + ".bin")).read_bytes()
            log = rows(sub / "train_log.csv")
            assert len(log) == 250
            assert log[-1]["bytes_after_sha256"] == digest(
                (sub / "final.bin").read_bytes()
            )
    for d, mode, units in [(D, "anchor_only", ["F_hand"]), (COST, "selected", UNITS)]:
        lock = load(d / "RECHECK_LOCK.public.json")
        assert lock["mode"] == mode and lock["locked_units"] == units
        assert (path / "cell.hpp").read_bytes() == (
            path.parent / COST.name / "cell.hpp"
        ).read_bytes()
    ref = (path / "reference.hpp").read_bytes()
    assert ref == (path.parent / COST.name / "reference.hpp").read_bytes()
    large = ref.replace(b"memory[96]", b"memory[1200]").replace(
        b"count<96", b"count<1200"
    )
    assert large == (path.parent / COST.name / "reference_long.hpp").read_bytes()
    print("Frozen program bytes, regeneration, reference capacity and locked sets OK")


def slices(path):
    """One xz stream in grid order. Check original per-slice hashes before decoding."""
    grid = np.loadtxt(path / "grid.txt", dtype=int, ndmin=2)
    meta = rows(path / "ledgers.csv")
    assert len(grid) == len(meta)
    with lzma.open(path / "ledgers.xz") as f:
        for job, record in zip(grid, meta):
            assert job[0] == int(record["slice"])
            raw = f.read(int(record["bytes"]))
            assert digest(raw) == record["sha256"]
            b = np.frombuffer(raw, "<f8").reshape(-1, 25)
            assert np.isfinite(b).all()
            assert (b[:, 1] > 0).all()
            # Check the actual paid rate, not just the residual saved by the runner.
            close(b[:, 17], b[:, 2] * 0.20)
            close(b[:, 18], b[:, 2] * (0.002 * job[3]))
            close(b[:, 1] - b[:, 0], 6 * b[:, 3] - 7 * b[:, 4] - b[:, 17:20].sum(1))
            equal(b[:, 3:5], b[:, 11:13] + b[:, 13:15])
            equal(b[:, 16], b[:, 3] + b[:, 4])
            yield job, b
        assert not f.read(1)


def snapshots(path, paired):
    count = 256 if paired else 128
    folder = path / "A" if paired else path
    assignment = rows(path / "assignment.csv")
    masks = {}
    for m in (2, 8, 24):
        qs = 1 if m == 2 else 4
        matches = np.full((count, qs), -1)
        for r in assignment:
            if int(r["M"]) != m or int(r["seen"]):
                continue
            w = int(r["world"])
            idx = 2 * w + (int(r["r"]) < 0) if paired else w
            j = int(r["query"]) - 1
            assert matches[idx, j] == -1
            matches[idx, j] = int(r["match_in"])
            assert matches[idx, j] == (r["food_side_Sh"] == r["food_side_In"])
        assert (matches >= 0).all()
        masks[m] = matches.astype(bool)
    scores = {}
    trials = {}
    demos = tests = ticks = 0
    for job, x in slices(folder):
        i, ref, p, n, active, m, clone = job
        code, c = job_id(job)
        q = masks[m].shape[1]
        h, b = (1, q) if clone else (5, 1 + 7 * q)
        z = x.reshape(count, h + b, 25)
        d, y = z[:, :h], z[:, h:]
        close(d[..., 0], 1000 - 0.5 * (n - 1))
        assert (d[..., 2] == 36 * m + 12).all() and (y[..., 2] == 48).all()
        demos += count * h
        tests += count * b
        ticks += int(x[:, 2].sum())
        outcomes = split(job, d, y, masks[m])
        for (kind, env), v in outcomes.items():
            if paired:
                key = ("Clone" if clone else code, m, n, kind, env)
                assert key not in scores
                scores[key] = meanpairs(v)
            else:
                group = scores.setdefault((code, n, m, clone, kind, env), [])
                assert len(group) == c
                group.append(v)
        if paired and code == WT and not clone:
            trials[m, n] = metric(d[:, 0], y[:, 1 : 1 + 2 * q : 2], n)
    if paired:
        assert (demos, tests, ticks) == (43264, 189184, 27368448)
        coverage(path, trials)
    else:
        assert (demos, tests, ticks) == (
            (162944, 712832, 103060992)
            if path.name == "dev"
            else (18432, 81408, 11999232)
        )
        scores = {k: np.stack(v) for k, v in scores.items()}
    print(
        path.parent.name,
        path.name,
        "snapshot demonstrations, tests, ticks",
        demos,
        tests,
        ticks,
    )
    return scores


def coverage(path, trials):
    """Join the archived storage indicators to the physical question scores."""
    with np.load(path / "hand_states.npz", allow_pickle=False) as states:
        actual = {
            (m, n): storage(states, m, n, states[f"a_query_{m}"]) for m, n in trials
        }
    by_key = {}
    with lzma.open(path / "coverage_queries.csv.xz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            m, n, w, s, q = [int(r[k]) for k in ["M", "N", "w", "r", "q"]]
            v = trials[m, n][2 * w + (s < 0), q - 1]
            a, t = actual[m, n]
            ix = 2 * w + (s < 0)
            for item, status in [("anchor", a[ix]), ("target", t[ix, q - 1])]:
                expected = int(r["rank_" + item]) <= n
                assert (
                    int(r[item + "_planned"])
                    == int(r[item + "_observed"])
                    == expected
                    == status
                )
            assert v[0] == float(r["P0"]) and v[1] == float(r["FirstChoice_pre"])
            by_key[m, n, w, s, q] = (
                bool(int(r["anchor_observed"]) * int(r["target_observed"])),
                v[0],
            )
    assert len(by_key) == 256 * 9 * 4
    parts = {}
    for r in rows(path / "coverage_pairs.csv"):
        m, hi, lo, w, s, q = [int(r[k]) for k in ["M", "N_hi", "N_lo", "w", "r", "q"]]
        covered, x = by_key[m, hi, w, s, q]
        was, y = by_key[m, lo, w, s, q]
        assert not was or covered
        group = (
            "Both_Covered" if was else "Newly_Covered" if covered else "Neither_Covered"
        )
        assert group == r["planned_intersection"] == r["state_intersection"]
        assert x == float(r["hi_P0"]) and y == float(r["lo_P0"])
        if covered == was:
            assert x == y
        parts.setdefault((m, hi, lo, group), []).append(x - y)
    for r in rows(path / "intersections.csv"):
        key = (*(int(r[k]) for k in ["M", "N_hi", "N_lo"]), r["intersection"])
        values = parts.get(key, [])
        assert len(values) == int(r["count"])
        if values:
            close(np.mean(values), float(r["diff_P0"]))
    if path.name == "fresh":
        gained = parts[24, 36, 16, "Newly_Covered"]
        assert len(gained) == 454 and sum(gained) == 24500
        print(
            "M=24, 16 to 36 cells: 245 additional P0 successes, all on 454 newly covered queries"
        )


def continuous(path):
    folder = path / "B"
    levels = {}
    observed = {}
    cols = [
        "S_all_first",
        "S_neg_first",
        "F_all",
        "F_neg",
        "T_all",
        "T_neg",
        "D_chem_plus_F_all",
        "D_chem_plus_T_all",
        "D_chem_plus_S_all_first",
        "D_contact_plus_F_all",
        "D_contact_plus_T_all",
    ]
    with lzma.open(folder / "delivery.xz") as f:
        for job, x in slices(folder):
            i, ref, p, n, active, m, clone, cond, h = job
            book = x.reshape(256, 47, 25)
            if i in (4, 8, 11):
                observed[i] = book
            d, z, dark = book[:, 0], book[:, 1::2], book[:, 2::2]
            equal(book[:, 1:, 0], book[:, :-1, 1])
            close(d[:, 0], 1000 - 0.5 * (n - 1))
            assert (
                (d[:, 2] == 876).all()
                and (z[:, :, 2] == 48).all()
                and (dark[:, :, 2] == 2).all()
            )
            assert mask_pass(z).all() and np.all(dark[:, :, 1] > 0)
            sent = np.frombuffer(f.read(256 * 23 * 50), "i1").reshape(256, 23, 50)
            assert np.isin(sent, (-7, 0, 6)).all() and not sent[:, :, [0, 48, 49]].any()
            neg = sent < 0
            hits = sent != 0
            prefix = np.arange(50) <= z[..., 8, None]
            first = (prefix & hits).sum(-1)
            first_neg = (prefix & neg).sum(-1)
            equal(first, z[..., 9])
            equal(first_neg, z[..., 10])
            equal(first - first_neg, np.full_like(first, 15))
            equal(neg.sum(-1), z[..., 12])
            equal(hits.sum(-1), z[..., 11] + z[..., 12])
            S = first.cumsum(1)
            Sn = first_neg.cumsum(1)
            F = hits.sum(-1).cumsum(1)
            Fn = neg.sum(-1).cumsum(1)
            T = F - hits.sum(-1) + first
            Tn = Fn - neg.sum(-1) + first_neg
            dc = d[:, 16, None]
            contacts = d[:, 15, None]
            out = dict(
                zip(
                    cols,
                    [
                        S,
                        Sn,
                        F,
                        Fn,
                        T,
                        Tn,
                        dc + F,
                        dc + T,
                        dc + S,
                        contacts + F,
                        contacts + T,
                    ],
                )
            )
            out["energy"] = dark[:, :, 1]
            levels[i] = out
        assert not f.read(1)
    assert len(levels) == (28 if path.name == "dev" else 7)
    budgets = rows(path / "budgets.csv")
    assert len(budgets) == len(levels) * 23 * len(cols)
    for r in budgets:
        x = levels[int(r["slice"])][r["metric"]][:, int(r["U"]) - 1]
        assert int(r["needed"]) == 205 and int(r["reliable"]) == 256
        assert np.sort(x)[204] == int(r["budget80"])
    print(
        path.name,
        "continuous histories and 80% budget checks",
        256 * len(levels),
        len(budgets),
    )
    bridge(path, observed)
    return levels


def distances(a, b):
    """Either sign of each spectrum denotes the same item."""
    return np.minimum(np.abs(a - b).sum(-1), np.abs(a + b).sum(-1))


def storage(states, m, n, query):
    # Exactly one axis occurs twice. Infer its identity from spectra alone.
    sig = states[f"demo_{m}"]
    matches = distances(sig[:, :, None], sig[:, None]) < 0.45
    repeated = np.tril(matches, -1).any(-1)
    assert (repeated.sum(1) == 1).all()
    distinct = np.nonzero(~repeated)[1].reshape(256, m)[:, :n]
    rows_id = np.arange(256)[:, None]
    stored = sig[rows_id, distinct]
    anchor = (matches.sum(-1)[rows_id, distinct] == 2).any(-1)
    actual = states[f"a_state_{m}_{n}"]
    assert (distances(stored, actual[:, :m, :4]) < 0.45).all()
    assert (actual[:, :m, 5] == 1).all() and (actual[:, m:, 5] == 0).all()
    found = distances(query[:, :, None], actual[:, None, :m, :4]) < 0.45
    assert found.sum(-1).max() == 1
    return anchor, found.any(-1)


def bridge(path, observed):
    """Post hoc state and energy breakdown. No role in the original five decisions."""
    with np.load(path / "hand_states.npz", allow_pickle=False) as states:
        q = states["b_query"]
        anchor, stored = storage(states, 24, 16, q)
        x16, x36, xwrong = (states[f"b_state_{i}"] for i in (4, 8, 11))
        equal(x16[:, 0], states["a_state_24_16"])
        equal(x36[:, 0], states["a_state_24_36"])
    flips = np.tile([1, -1], 128)
    available = np.column_stack([anchor, anchor[:, None] | (stored.cumsum(1) > 0)])
    ready = stored & available[:, :-1]
    assert (ready.sum(1) == 15).all()
    close(x16[..., 8], available[..., None] * flips[:, None, None])
    close(x36[..., 8], flips[:, None, None])
    close(xwrong[..., 8], -flips[:, None, None])
    choices = np.asarray(
        [int(r["right_Sh"]) for r in rows(path / "sequence.csv")]
    ).reshape(256, 23)
    low, high, wrong = (observed[i] for i in (4, 8, 11))
    lo = low[:, 1::2]
    hi = high[:, 1::2]
    equal(lo[..., 7], np.where(ready, 1, choices))
    assert (hi[..., 7] == 1).all() and (wrong[:, 1::2, 7] == -1).all()
    occ = x36[..., 5]
    assert (occ[:, 0].sum(-1) == 24).all() and (np.diff(occ, axis=1) >= 0).all()
    w, t, slot = np.where(np.diff(occ, axis=1) == 1)
    original = x36[w, 0, :24, :4]
    first_item = None
    for signal in [x36[w, t + 1, slot, :4], q[w, t]]:
        which = distances(original, signal[:, None, :]) < 0.45
        assert (which.sum(-1) == 1).all()
        if first_item is not None:
            equal(which, first_item)
        first_item = which
    # Include the two paid dark ticks after each of the 23 questions.
    diff = high[:, :, 20] - low[:, :, 20]
    net = diff[:, 1::2] + diff[:, 2::2]
    common = (net * ready).sum(1).mean()
    other = (net * ~ready).sum(1).mean()
    total = (high[:, -1, 1] - low[:, -1, 1]).mean()
    start = (high[:, 0, 1] - low[:, 0, 1]).mean()
    close(total, common + other + start)
    print(
        "Post hoc 36 minus 16: shared 15, other 8, upfront, net",
        np.round([common, other, start, total], 3),
    )
    if path.name == "fresh":
        assert (len(w), len(set(w))) == (582, 254)
        close([common, other, start, total], [-358.74, 623.63, -45.04, 219.85], 0.005)


def main():
    programs()
    for stage in ["dev", "fresh"]:
        audit_intervals(stage, snapshots(D / stage, False))
        path = COST / stage
        gates(path, snapshots(path, True), continuous(path))
    print("PASS: 48E reference failure retained. 49P confirmed 3 of 5, two unresolved.")


if __name__ == "__main__":
    main()

"""Audit completed tapes without executing any new trial or loading a simulator world."""

import ast
import csv
import hashlib
from collections import Counter
from itertools import product

import numpy as np
import pytest
from scipy.stats import binomtest, rankdata
import torch

from native_embodied_brain_v4.phase7d4.checkpoint import safe
from native_embodied_brain_v4.phase7d4.genome import DEFAULT
from ..panel import AB, ARMS, FROZEN, PRIMARY, R, MODEL, START, HERE, LAYERS, verify
from ..evidence import check_shard, chosen, read, receipts, raw_digest, check_force
from ..inference import FAMILY, sign_null, holm, outcome
from ..evaluation import Run
from ..analysis import collect, score_rows
from ..risk import rank


def table(name):
    with (R / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def proto():
    return verify()


@pytest.fixture(scope="module")
def records():
    return collect()


def test_lock_and_exact_immutable_network(proto):
    assert not (MODEL.stat().st_mode & 0o222)
    assert read(START)["frozen"] == hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    assert (
        proto["checkpoint"]
        == "432e375db6ab3ffbd9d7a723df13ed2eecf98f8dd7759ce97a3961313dfc0431"
    )
    blob = safe(MODEL)
    s = Run(blob)
    assert s.check == proto["tensors"] and proto["gene"] == blob["gene"].tolist()
    assert np.array_equal(s.ag["0"].core.genome.numpy(), DEFAULT)
    for k, v in s.ag["3"].core.state_dict().items():
        assert torch.equal(v, blob["full"]["core"][k])
        assert torch.equal(v, s.ag["0"].core.state_dict()[k]) == (k != "genome")
    assert set(s.ag) == {"0", "3"} and set(s.ab) == set(AB)


def test_no_learning_or_oracle_access():
    for name in ("evaluation.py", "panel.py", "runner.py"):
        tree = ast.parse((HERE / name).read_text())
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not attrs & {
            "backward",
            "Optimizer",
            "train",
            "manual_seed",
            "save",
            "qpos",
            "xpos",
            "xmat",
            "_worlds",
            "Renderer",
            "socket_offset",
            "latch_mode",
            "resample_heldout",
        }
    tree = ast.parse((HERE / "evaluation.py").read_text())
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "rehearse_closed_loop"
    ]
    assert len(calls) == 1 and ast.unparse(calls[0].args[3]) == "None"
    assert [ast.unparse(x) for x in calls[0].args[:2]] == ["x", "u"]


def test_stratified_native_world_indices_and_reorder(proto):
    targets = proto["panel"]["targets"]
    assert Counter(t["layer"] for t in targets.values()) == {k: 24 for k in LAYERS}
    assert {t["seed"] for t in targets.values()} == set(range(18100, 18124))
    assert set(
        v for k, v in proto["panel"]["jobs"].items() if k.startswith("AB")
    ) == set(range(18200, 18210))
    for layer in LAYERS:
        indexes = Counter(t["i"] for t in targets.values() if t["layer"] == layer)
        assert (
            sorted(indexes.values())
            == {"P": [24], "S": [12, 12], "Q": [6] * 4}[layer[0]]
        )
    for t in targets.values():
        s, i = t["seed"], t["i"]
        assert [t[k] for k in ("first", "planner", "second")] == [
            s * 1000 + i * 31 + j for j in range(1, 4)
        ]
        assert t["layout"] == s * 10000 + i * 97 + 55


def test_derangement_and_reciprocal_prior(proto):
    targets = proto["panel"]["targets"]
    assert {t["donor"] for t in targets.values()} == set(targets)
    for k, t in targets.items():
        b = targets[t["donor"]]
        assert b["donor"] == k and t["donor"] != k and t["layer"][1] == b["layer"][1]
        if t["i"] >= 4:
            assert b["i"] >= 4 and abs(b["i"] - t["i"]) == 2
            assert abs(b["seed"] - t["seed"]) == 4 and (t["seed"] - b["seed"]) % 4 == 0
        else:
            assert t["seed"] == b["seed"] and {b["i"] // 2, t["i"] // 2} == {0, 1}
    rows = table("reciprocal_prior")
    assert len(rows) == 288 and all(x["prior_reproduced"] == "1" for x in rows)


def test_crossover_shares_histories_but_charges_recipient(records):
    rows, ab = records
    assert len(ab) == 120 and len(rows) == 144 and len(PRIMARY) == 8
    for k, t in rows.items():
        for a, (plan, prior, g) in ARMS.items():
            u = t["arms"][a]
            assert u["awake"] == g
            assert u["donor"] == (t["donor"] if plan.startswith("X") else k)
            x = t["first" + plan[-2]]
            y = u["episode"]
            fail = x["damaged"] or x["collateral_fragile_broken"]
            assert u["joint"] == int(not fail and y["success"])
            assert u["any_broken"] == int(
                fail or y["damaged"] or y["collateral_fragile_broken"]
            )
            assert u["solved"] - u["joint"] == u["lost"]
        assert t["arms"]["03"]["theta"] == t["arms"]["03E0"]["theta"]
        assert t["arms"]["0P3"]["theta"] == t["arms"]["0P0"]["theta"]


def test_non_reversible_scoring_including_collateral():
    def trial(s, d, c):
        return dict(success=s, damaged=d, collateral_fragile_broken=c)

    for a, b, c, d, e in product((0, 1), repeat=5):
        w = outcome(trial(False, a, b), trial(c, d, e))
        assert w["joint"] == int(c and not (a or b or d or e))
        assert w["any_broken"] == int(a or b or d or e)


def test_all_real_summaries_match_score_sheets(records):
    c, _ = records
    long, counts = score_rows(c)
    assert len(long) == 1728 and len(counts) == 84
    by_key = {(t["target"], t["arm"]) for t in long}
    assert len(by_key) == 1728
    assert counts == [
        {k: int(v) if k not in ("arm", "layer") else v for k, v in row.items()}
        for row in table("scorecard")
    ]
    for row in counts:
        assert row["joint"] + row["lost"] == row["solved"]
        assert (
            row["any_broken"]
            == row["first_broken"] + row["broken"] - row["both_broken"]
        )


def test_paired_exact_family_independent_reconstruction(records):
    c, _ = records
    pairs = read(R / "paired_tests.json")
    assert len(pairs) == 28
    for name, a, b, metric in FAMILY:
        deltas = [w["arms"][a][metric] - w["arms"][b][metric] for w in c.values()]
        win = deltas.count(1)
        n = win + deltas.count(-1)
        r = next(row for row in pairs if row["id"] == name and row["block"] == "world")
        assert (win, n) == (r["win"], r["win"] + r["loss"])
        assert r["p_one"] == pytest.approx(
            binomtest(win, n, 0.5, alternative="greater").pvalue, abs=1e-24, rel=1e-10
        )
        assert r["p_two"] == pytest.approx(
            binomtest(win, n, 0.5).pvalue, abs=1e-24, rel=1e-10
        )
    for label in ("world", "layer", "seed", "component"):
        sub = [row for row in pairs if row["block"] == label]
        assert len(sub) == 7
        for tail in ("one", "two"):
            by_p = sorted(sub, key=lambda row: row["p_" + tail])
            old = 0
            for i, row in enumerate(by_p):
                old = max(old, min(1.0, row["p_" + tail] * (7 - i)))
                assert row["holm_" + tail] == old
    assert holm([0.009, 0.045, 0.02]) == pytest.approx([0.027, 0.045, 0.04])


def test_sign_randomization_exact_small_null():
    for x in ((0, 0, 0), (1, 2, -1, -1, 0, 3), (1, -1), (-1, -1, -1), (12, -3, 0, 1)):
        vals = [sum(np.multiply(x, s)) for s in product((-1, 1), repeat=len(x))]
        assert sign_null(x) == (
            np.mean(np.array(vals) >= sum(x)),
            np.mean(np.abs(vals) >= abs(sum(x))),
        )
    for t in read(R / "paired_tests.json"):
        if t["block"] == "component":
            vals = np.array(list(product((-1, 1), repeat=12))) @ t["block_sums"]
            assert t["p_one"] == np.mean(vals >= t["diff"])


def test_factorial_and_mediation_are_algebraic(records):
    c, _ = records
    for row in table("factorial"):
        if row["layer"] != "ALL":
            continue
        y = row["metric"]
        a, b, d, e = (
            sum(w["arms"][arm][y] for w in c.values())
            for arm in ("00", "03", "30", "33")
        )
        fx = {
            "interaction": e - d - b + a,
            "acquisition": 0.5 * (d - a + e - b),
            "utilization": 0.5 * (b - a + e - d),
        }
        assert float(row["worlds"]) == fx[row["term"]]
    for row in table("mismatch"):
        assert int(row["total_difference"]) == int(row["prior_difference"]) + int(
            row["search_gain_match"]
        ) - int(row["search_gain_permuted"])


def test_measurement_auc_and_absent_classes():
    observations = table("risk_worlds")
    assert len(observations) == 1728
    for row in table("risk_auc"):
        if row["layer"] not in LAYERS:
            continue
        sub = [
            r
            for r in observations
            if r["layer"] == row["layer"] and r["arm"] == row["arm"]
        ]
        pos = np.array([int(z["over"]) for z in sub], bool)
        assert len(pos) == 24
        for signal in ("kin", "upper", "skin", "seen"):
            ranks = rankdata([float(z[signal]) for z in sub])
            n = sum(pos)
            u = sum(ranks[pos]) - n * (n + 1) / 2
            if 0 < n < 24:
                assert float(row[signal + "_auc"]) == u / (n * (24 - n))
            else:
                assert row[signal + "_auc"] == ""
    assert rank([{"over": 1, "s": 2}, {"over": 0, "s": 2}], "s")["auc"] == 0.5


def test_integrity_fails_on_one_coefficient_or_force(records):
    t = read(R / "primary/C00/metrics.json")
    p = next(iter(t["decisions"].values()))["03"]["result"]
    chosen(p)
    p["best_params"][0] += 1e-9
    with pytest.raises(AssertionError):
        chosen(p)
    row = t["episodes"][0]
    with np.load(R / "primary/C00/tape.npz", allow_pickle=False) as f:
        x, u, v = f["obs"][0], f["act"][0], f["force"][0]
    assert t["hashes"]["real"][0] == raw_digest(row, x, u)
    x[0, 0] = np.nextafter(x[0, 0], np.float32(10))
    assert t["hashes"]["real"][0] != raw_digest(row, x, u)
    check_force(row, v)
    v[0, 0, 0] = row["peak_robot_force"] + 1.0
    with pytest.raises(AssertionError):
        check_force(row, v)


def test_three_processes_and_independent_shards(proto):
    runs = receipts(proto)
    assert len(runs) == 3
    for job in ("C00", "C02", "C71", "AB18200", "AB18209"):
        check_shard(job, proto)
    content = read(R / "replay_audit.json")
    assert content["runs"] == runs and content["per_run"]["real_episodes"] == 2496
    assert content["per_run"]["physics_substeps"] == 898560
    assert content["per_run"]["shadow_substeps"] == 1088640
    assert content["per_run"]["searches"] == 864
    assert not any(content[k] for k in content if k.endswith("_mismatches"))

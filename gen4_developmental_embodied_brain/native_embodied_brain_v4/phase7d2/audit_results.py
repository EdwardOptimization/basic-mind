"""Independent metering, byte comparison, paired statistics and public receipt checks."""

from __future__ import annotations
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path

import torch
from .collect import ARMS, FULL, VLA, FLAT, UNC, RESULTS, sha
from .checkpoint import DAY, MODEL, TRUNK, safe, validate
from .evaluation import ORDER, PRIOR, OPEN
from .run_phase7d2_benchmark import OUT, REPLAY

BASE = RESULTS.parent / "phase7c_bis"
OLD = "NativeBrain_V4_7C_Bis_Full"
D1 = "NativeBrain_V4_7D1_Full"
D1_RESULTS = RESULTS.parent / "phase7d" / "v4_7d1_benchmark_results.json"
PANELS = (
    "suite_a_intent_pick",
    "suite_b_hidden_latch_drawer",
    "suite_c_pessimistic_dream",
)


def read(path):
    return json.loads(Path(path).read_text())


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def verify_counts(z):
    assert z["seeds"] == list(range(8100, 8105)) and z["threads"] == 16
    assert set(z["overall_scoreboard"]) == set(ORDER)
    for name in ORDER:
        a, b, c = (z[p][name]["records"] for p in PANELS)
        assert [len(a), len(b), len(c)] == [30, 30, 40]
        for recs, count in ((a, 6), (b, 6), (c, 8)):
            assert Counter(t["seed"] for t in recs) == {s: count for s in z["seeds"]}
            assert len({(t["seed"], t["world"]) for t in recs}) == len(recs)
        assert all(r["latch_unlocked"] and r["stage1_cleared"] for r in b if r["success"])
        assert all(
            not r["success"] or not (r["damaged"] or r["collateral_fragile_broken"]) for r in a + b
        )
        assert all(r["persistence_trials"] == 3 * int(r["att2_success"]) for r in c)
        assert all(r["drain_verified_zero"] for r in c if name != VLA)
        row = z["overall_scoreboard"][name]
        for k, k2, total in [
            ("success", "att2_success", "total_successes"),
            ("damaged", "att2_damaged", "total_damaged"),
            (
                "collateral_fragile_broken",
                "att2_collat",
                "total_collateral_fragile_broken",
            ),
        ]:
            assert row[total] == sum(r[k] for r in a + b) + sum(r[k2] for r in c)
        assert row["total_trials"] == 100
    assert z["raw_transcripts"][DAY[0]] == z["raw_transcripts"][DAY[1]]
    d1 = z["day1_single_factor_same_recipient_audit"]
    for name, label in zip(
        DAY,
        (
            "ungrown",
            "conserved_zero_residual",
            "bridge_only_unconstrained",
            "full_unconstrained",
        ),
        strict=True,
    ):
        records = d1[name[5:] + "_records"]
        assert len(records) == 30 and d1[label + "_infant"]["successes"] == sum(
            r["success"] for r in records
        )
        assert len(z["raw_transcripts"][name]["real"]) == 30
        assert d1["growth_metadata"][label]["infant_params_bit_exact"]
    assert d1["growth_metadata"]["conserved_zero_residual"]["max_action_shock_du"] <= 1e-6
    for panel in ("suite_a", "suite_b"):
        for kind in ("freeze_vision", "freeze_proprio_tact"):
            assert len(z["raw_transcripts"][panel + "_" + kind]["real"]) == 30
    for key in PANELS[:2]:
        assert z[key][PRIOR] == z[key][OPEN] == z[key][FULL]
    for name in ORDER:
        entries = z[PANELS[2]][name]["records"]
        assert len(z["raw_transcripts"][name + "/c"]["real"]) == 80 + sum(
            r["persistence_trials"] for r in entries
        )
        assert len(z["raw_transcripts"][name + "/c"]["shadow"]) == sum(
            r["n_shadow_evals"] for r in entries
        )
        assert len(z["planning_telemetry"][name]) == (0 if name == VLA else 40)
    # Verify the Attempt-1 trajectories of all three sleep interventions, not just their labels.
    first = {}
    for name in (PRIOR, OPEN, FULL):
        hashes = z["raw_transcripts"][name + "/c"]["real"]
        start = 0
        first[name] = []
        for rec in z[PANELS[2]][name]["records"]:
            first[name].append(hashes[start])
            start += 2 + rec["persistence_trials"]
        assert start == len(hashes)
    assert first[PRIOR] == first[OPEN] == first[FULL]
    led = z["global_sim_ledger"]
    assert led["policy_exposure_by_arm"] == {name: 3384 for name in ARMS}
    assert led["arm_train_episodes"] == {FULL: 2024, FLAT: 2024, UNC: 2024, VLA: 3384}
    assert led["blind_vision_pretrain_episodes"] == 160 and led["suite_c_wm_pretrain_episodes"] == 1360
    assert led["shadow_max_external_contact_force_N"] == led["uncounted_probe_episodes"] == 0
    extra = z["mechanism_controls"]
    assert extra["ledger"]["real_eval_episodes"] == 440
    assert extra["bit_identical"] == {"infant_on_a": 30, "adult_infant": 30}
    assert sum(len(t["real"]) for t in extra["raw_transcripts"].values()) == 440
    for pre, post in ((DAY[0], "adult_infant"), (FULL + "/a", "infant_on_a")):
        assert z["raw_transcripts"][pre]["real"] == extra["raw_transcripts"][post]["real"]
    for k, val in extra["results"].items():
        assert (
            len(extra["raw_transcripts"][k]["real"]) == len(val["records"]) == (40 if "_c_" in k else 30)
        )
        assert val["successes"] == sum(r["success"] for r in val["records"])
        assert val["damaged"] == sum(r["damaged"] for r in val["records"])
    # The same candidate table applies before identity of any winner is known.
    for name in (FULL, OPEN, FLAT, UNC):
        for i, r in enumerate(z["planning_telemetry"][name]):
            assert len(r["shortlist"]) == r["n_shadow_evals"] == 7
            assert r["shadow_max_force_N"] == 0 and r["simulated_candidates"] == 640
            shortlist = r["shortlist"]
            assert r["prior_params"] == shortlist[0]["parameters"]
            assert r["prior_j"] == shortlist[0]["objective"]
            if name == FULL:
                assert r["prior_params"] == z["planning_telemetry"][PRIOR][i]["best_params"]
            for row in shortlist:
                dyn = row["dynamics"]
                assert len(dyn) == 25
                assert abs(row["objective"] - (dyn[0] - 0.55 * row["shadow"])) < 1e-9
                assert abs(dyn[0] - (dyn[1] - 0.85 * dyn[2] - 2.7 * dyn[3] - 0.31 * dyn[4])) < 3e-5
            pick = max(range(7), key=lambda j: shortlist[j]["objective"])
            if shortlist[pick]["objective"] <= r["prior_j"] + r["decision_margin"]:
                pick = 0
            assert r["best_params"] == shortlist[pick]["parameters"]
            assert r["selected_j"] == shortlist[pick]["objective"]
    for panel in (z, extra):
        for key, values in panel["raw_transcripts"].items():
            assert len(values["real"]) == len(panel["telemetry"][key])
            for group in values.values():
                assert all(len(h) == 64 and len(bytes.fromhex(h)) == 32 for h in group)
    shadow = sum(len(v["shadow"]) for v in z["raw_transcripts"].values())
    primary = sum(len(v["real"]) for v in z["raw_transcripts"].values())
    assert primary == 960 + sum(z[PANELS[2]][arm]["persistence_trials"] for arm in ORDER)
    assert shadow == 1120 == led["empty_hand_shadow_episodes"]
    assert primary == z["primary_eval_ledger"]["real_eval_episodes"]
    assert led["real_eval_episodes"] == primary + 440
    assert led["real_eval_steps"] == 120 * (primary + 440)
    assert led["empty_hand_shadow_steps"] == 60 * shadow
    assert led["total_real_object_episodes"] == 10976 + primary + 440
    return dict(primary=primary, extra=440, shadow=shadow, matched_attempt1=40)


def compare_replay(main_path=OUT, replay_path=REPLAY):
    run, replay = read(main_path), read(replay_path)
    counts = verify_counts(run)
    assert verify_counts(replay) == counts
    assert run["mode"] == "train_and_eval" and replay["mode"] == "replay_from_checkpoint"
    assert run["physical_this_run"] == run["global_sim_ledger"]
    actual = replay["physical_this_run"]
    assert not actual["arm_train_episodes"]
    assert actual["real_eval_episodes"] == counts["primary"] + counts["extra"]
    assert actual["real_eval_steps"] == 120 * actual["real_eval_episodes"]
    assert actual["empty_hand_shadow_episodes"] == counts["shadow"]
    assert actual["shadow_max_external_contact_force_N"] == actual["uncounted_probe_episodes"] == 0
    assert actual["suite_c_wm_pretrain_episodes"] == actual["blind_vision_pretrain_episodes"] == 0
    assert actual["total_all_sim_episodes"] == counts["primary"] + counts["extra"] + counts["shadow"]
    assert set(run) == set(replay)
    skip = {"mode", "elapsed_sec", "latency_ms", "physical_this_run"}
    mismatches = sorted(k for k in run.keys() - skip if canonical(run[k]) != canonical(replay[k]))
    assert not mismatches, mismatches
    for z in (run, replay):
        assert z["latency_ms"]["full_brain_1thread"]["p95_ms"] < 1.5
    return dict(
        **counts,
        threads=run["threads"],
        differences=0,
        identical_fields=sorted(set(run) - skip),
        separately_measured=sorted(skip),
        digests_compared=counts["primary"] + counts["extra"] + counts["shadow"],
        model_sha256=run["checkpoint_sha256"],
    )


def paired_records(x, y, key="success", key_other=None):
    key_other = key_other or key
    assert [(r["seed"], r["world"]) for r in x] == [(r["seed"], r["world"]) for r in y]
    return [(r["seed"], int(r[key]) - int(s[key_other])) for r, s in zip(x, y, strict=True)]


def paired_stats(deltas):
    pos = sum(d > 0 for s, d in deltas)
    neg = sum(d < 0 for s, d in deltas)
    n = pos + neg
    p = sum(math.comb(n, k) for k in range(pos, n + 1)) / 2**n
    total = pos - neg
    by_seed = [sum(v for t, v in deltas if s == t) for s in range(8100, 8105)]
    cluster = [
        sum(v * a for v, a in zip(by_seed, sign, strict=True)) for sign in product([-1, 1], repeat=5)
    ]
    return dict(
        n=len(deltas),
        wins=pos,
        losses=neg,
        ties=len(deltas) - n,
        delta=total,
        by_seed=by_seed,
        exact_p_greater=p,
        seed_signflip_p=sum(v >= total for v in cluster) / 32,
    )


def paired(z, lhs, rhs, panels=PANELS, baseline=None):
    target = baseline or z
    differences = []
    for k in panels:
        key = "att2_success" if k == PANELS[2] else "success"
        differences += paired_records(z[k][lhs]["records"], target[k][rhs]["records"], key)
    return paired_stats(differences)


def holm(family):
    for raw, adj in (("exact_p_greater", "holm_p"), ("seed_signflip_p", "seed_holm_p")):
        running = 0.0
        for i, row in enumerate(sorted(family.values(), key=lambda t: t[raw])):
            running = max(running, min(1.0, (len(family) - i) * row[raw]))
            row[adj] = running
    return family


def contrast(z, upstream):
    a, b, c = PANELS
    old = read(D1_RESULTS)
    tests = holm(
        {
            "all_vs_7d1": paired(z, FULL, D1, baseline=old),
            "all_vs_static": paired(z, FULL, VLA),
            "drawer_vs_flat": paired(z, FULL, FLAT, (b,)),
            "rehearsal_vs_prior": paired(z, FULL, PRIOR, (c,)),
        }
    )
    aux = z["mechanism_controls"]["results"]
    x = z[b][FULL]["records"]
    y = z[c][FULL]["records"]
    damage = holm(
        {
            "b_vs_no_local": paired_stats(paired_records(aux["no_local_b"]["records"], x, "damaged")),
            "b_vs_raw": paired_stats(paired_records(aux["raw_cmd_local_b"]["records"], x, "damaged")),
            "c2_vs_prior": paired_stats(paired_records(z[c][PRIOR]["records"], y, "att2_damaged")),
            "c2_vs_7d1": paired_stats(paired_records(old[c][D1]["records"], y, "att2_damaged")),
        }
    )
    cuts = {}
    for key, group in aux.items():
        if key in ("adult_infant", "infant_on_a"):
            continue
        panel = c if "_c_" in key else (b if key.endswith("_b") else a)
        prefix = ("att1_" if key.endswith("attempt1") else "att2_") if panel == c else ""
        ref, cut = z[panel][FULL]["records"], group["records"]
        metrics = ["success", "damaged"]
        if panel == b:
            metrics += ["latch_unlocked", "stage1_cleared"]
        cuts[key] = {k: paired_stats(paired_records(ref, cut, prefix + k, k)) for k in metrics}
    reference = {}
    for tag, target, arm in (
        ("7cbis", upstream, OLD),
        ("7d1", old, D1),
        *((nm, z, nm) for nm in ORDER if nm != FULL),
    ):
        diff = []
        comparisons = {}
        for key, label, prefix in (
            (a, "a", ""),
            (b, "b", ""),
            (c, "first", "att1_"),
            (c, "second", "att2_"),
        ):
            xs = z[key][FULL]["records"]
            ys = target[key][arm]["records"]
            comparisons[label] = {
                k: paired_stats(paired_records(xs, ys, prefix + k)) for k in ("success", "damaged")
            }
            if label != "first":
                diff += paired_records(xs, ys, prefix + "damaged")
        comparisons["total"] = paired(z, FULL, arm, baseline=target)
        comparisons["total_damaged"] = paired_stats(diff)
        reference[tag] = comparisons
    return dict(tests=tests, damage_reductions=damage, auxiliary=cuts, matched_comparisons=reference)


def timing_report():
    """Post-run alignment. Match the passive witness of every contact peak to the reference."""
    run = read(OUT)
    witness = read(RESULTS / "witness_contacts.json")
    streams = witness["streams"]
    assert witness["comparison"] == compare_replay(OUT, RESULTS / "witness_replay.json")
    taps = {**run["telemetry"], **run["mechanism_controls"]["telemetry"]}
    assert set(taps) == set(streams)
    for name, items in streams.items():
        for obs, sample in zip(items, taps[name], strict=True):
            for criterion, key, limit in (
                ("glass", "peak_fragile_N", 18.5),
                ("robot18", "peak_robot_N", 18.5),
                ("robot45", "peak_robot_N", 45.0),
                ("robot85", "peak_robot_N", 85.0),
            ):
                assert (criterion in obs) == (sample[key] > limit)
                if criterion in obs:
                    assert obs[criterion]["peak_N"] == sample[key]
    assert sum(map(len, streams.values())) == witness["real"]
    assert witness["contact_samples"] == witness["real"] * 120 * 3
    impacted = []
    for name in (FULL, FLAT, UNC):
        for r, trial in zip(run[PANELS[1]][name]["records"], streams[name + "/b"], strict=True):
            assert (trial["first_clear"] >= 0) == r["stage1_cleared"]
            assert ("glass" in trial) == r["collateral_fragile_broken"]
            if r["success"]:
                assert trial["first_physical_goal"] + 1 == r["steps_to_success"]
            if name == FULL and r["damaged"]:
                impacted.append(
                    dict(
                        world=r["world"],
                        cleared=trial["first_clear"],
                        glass=trial.get("glass"),
                    )
                )
    c_trace = {}
    for name in ORDER:
        tape = streams[name + "/c"]
        start = 0
        events = []
        for r in run[PANELS[2]][name]["records"]:
            for j in (1, 2):
                sample = tape[start + j - 1]
                key = "robot45" if r["body_mode"] == "peg_c" else "robot85"
                assert (key in sample or "glass" in sample) == r[f"att{j}_damaged"]
                if r[f"att{j}_damaged"]:
                    events.append(
                        dict(
                            attempt=j,
                            world=r["world"],
                            fixture=r["body_mode"],
                            overload=sample.get(key),
                            glass=sample.get("glass"),
                        )
                    )
            start += 2 + r["persistence_trials"]
        assert start == len(tape)
        c_trace[name] = events
    return dict(
        samples=witness["contact_samples"],
        matched_streams=witness["real"],
        first_goal_frames=Counter(a["first_physical_goal"] for a in streams[FULL + "/b"]),
        b_breaks=impacted,
        c_breaks=c_trace,
    )


def audit():
    report = compare_replay()
    primary, old = read(OUT), read(BASE / "v4_7cbis_benchmark_results.json")
    new_weights, old_weights = safe(MODEL), safe(BASE / "v4_7cbis_models.pt")
    validate(new_weights)
    pins = read(RESULTS / "FROZEN.json")
    assert pins["sha256"] == report["model_sha256"] == sha(MODEL)
    for name, val in pins["code"].items():
        assert sha(Path(__file__).resolve().parents[1] / name) == val, name
    assert len(pins["code"]) >= 1
    assert pins["seeds"] == primary["seeds"]
    assert primary["train_stats"] == new_weights["train_stats"]
    for section in ("vision_base", "vla"):
        assert set(new_weights[section]) == set(old_weights[section])
        assert all(torch.equal(old_weights[section][k], t) for k, t in new_weights[section].items())
    assert all(canonical(primary[k][VLA]) == canonical(old[k][VLA]) for k in PANELS)
    assert all(canonical(primary[k][VLA]) == canonical(read(D1_RESULTS)[k][VLA]) for k in PANELS)
    assert sha(RESULTS / "EVAL_PLAN.md") == pins["plan"]
    assert report == compare_replay(OUT, RESULTS / "witness_replay.json")
    report.update(contrast(primary, old))
    report.update(
        vision_trunk=len(TRUNK),
        old_vla_equal=len(old_weights["vla"]),
        primary_sha256=sha(OUT),
        replay_sha256=sha(REPLAY),
    )
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))

"""Read-only content checks on full trajectories, recipient resets, pairing, search and replays."""

from collections import Counter
from datetime import datetime
from dataclasses import fields
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import (
    MultiObjRolloutOutcome,
)
from .panel import R, ARMS, SEARCH, MODES, AB, verify, START, FROZEN, digest


def read(path):
    return json.loads(path.read_bytes())


def binary(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def all_leaves(x):
    if isinstance(x, dict):
        return sum(map(all_leaves, x.values()))
    if isinstance(x, list):
        return sum(map(all_leaves, x))
    if isinstance(x, float):
        assert math.isfinite(x)
        return 1
    return 0


def raw_digest(row, x, u):
    h = hashlib.sha256()
    streams = dict(obs_seq=x, act_seq=u)
    for field in fields(MultiObjRolloutOutcome):
        k = field.name
        a = np.ascontiguousarray(streams[k] if k in streams else row[k])
        assert not a.dtype.hasobject
        h.update(f"{k}/{a.dtype.str}/{a.shape}\n".encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def limit(row):
    world = row["world"]
    if world.startswith("SuiteA"):
        return 18.5 if world.endswith("_frag") else 65.0
    return 45.0 if "_peg_q" in world else 85.0


def check_force(row, f):
    assert f.shape == (120, 3, 4) and np.isfinite(f).all()
    assert (
        f[:, :, 0].max() == row["peak_robot_force"]
        and f[:, :, 1].max() == row["peak_fragile_force"]
    )
    assert set(np.unique(f[:, :, 2:])) <= {0.0, 1.0}
    assert row["damaged"] == bool(f[:, :, 2].any() or f[:, :, 0].max() > limit(row))
    assert row["collateral_fragile_broken"] == bool(f[:, :, 3].any())
    assert not (row["success"] and (row["damaged"] or row["collateral_fragile_broken"]))


def chosen(r):
    items = r["shortlist"]
    assert r["prior_params"] == items[0]["parameters"]
    assert r["prior_j"] == items[0]["objective"]
    assert len(items) == 7 and all(len(i["dynamics"]) == 49 for i in items)
    top = max(range(len(items)), key=lambda i: items[i]["objective"])
    j = (
        top
        if items[top]["objective"] - items[0]["objective"] > r["decision_margin"]
        else 0
    )
    assert (
        items[j]["parameters"] == r["best_params"]
        and items[j]["objective"] == r["selected_j"]
    )
    assert (
        r["n_shadow_evals"] == 7
        and r["shadow_max_force_N"] == 0.0
        and r["simulated_candidates"] == 640
    )
    return j


def check_dreams(data, targets, keys, idx):
    for k in keys:
        t = targets[k]
        searches = data["decisions"][k]
        assert set(searches) == set(SEARCH)
        rng = np.random.default_rng(t["planner"])
        for _ in range(5):
            rng.normal(size=(128, 12))
        for tag, p in searches.items():
            src = t["donor"] if tag.startswith("X") else k
            assert (p["source"], p["acquisition"], p["planner"]) == (
                src,
                tag[-2],
                tag[-1],
            )
            origin = idx[src, "att1_" + tag[-2]]
            supplied = data["readouts"][origin]
            assert (
                p["obs"] == supplied["observations"] and p["act"] == supplied["actions"]
            )
            assert p["rng_end"] == rng.bit_generator.state
            chosen(p["result"])
        for a, b in [("00", "03"), ("30", "33")]:
            assert (
                searches[a]["result"]["prior_params"]
                == searches[b]["result"]["prior_params"]
            )
        for arm, (ref, prior, who) in ARMS.items():
            plan = searches[ref]
            e = data["episodes"][idx[k, arm]]
            assert e["world"] == t["name"] + "_att2" and e["source"] == plan["source"]
            assert (
                e["theta"] == plan["result"]["prior_params" if prior else "best_params"]
            )
        for arm in ("att1_0", "att1_3"):
            e = data["episodes"][idx[k, arm]]
            assert (
                e["world"] == t["name"] and e["theta"] is None and e["source"] is None
            )
        # Identical theta and same awake intervention imply identical complete real streams.
        by_theta = {}
        for arm, (_, _, who) in ARMS.items():
            i = idx[k, arm]
            key = (who, tuple(data["episodes"][i]["theta"]))
            h = data["hashes"]["real"][i]
            assert by_theta.setdefault(key, h) == h


def check_shard(job, proto, replays=True):
    target = proto["panel"]["targets"]
    ids = proto["panel"]["jobs"][job]
    is_c = job.startswith("C")
    n, m = (28, 84) if is_c else (48, 0)
    base = R / "primary" / job
    data = read(base / "metrics.json")
    assert data["job"] == job and data["parameters"] == proto["tensors"]
    led = data["ledger"]
    assert (
        led["real_eval_episodes"],
        led["real_eval_steps"],
        led["empty_hand_shadow_episodes"],
        led["empty_hand_shadow_steps"],
    ) == (n, n * 120, m, m * 60)
    assert (
        led["total_all_sim_episodes"] == n + m
        and led["shadow_max_external_contact_force_N"] == 0
    )
    assert not led["uncounted_probe_episodes"] and not led["policy_exposure_by_arm"]
    witness = data["witness"]
    assert (witness["episodes"], witness["real_steps"], witness["shadow_steps"]) == (
        n,
        n * 360,
        m * 180,
    )
    assert (
        len(data["episodes"])
        == len(data["readouts"])
        == len(data["hashes"]["real"])
        == n
    )
    assert len(data["hashes"]["shadow"]) == m
    idx = {(r["key"], r["arm"]): i for i, r in enumerate(data["episodes"])}
    if is_c:
        assert set(idx) == {(k, a) for k in ids for a in ("att1_0", "att1_3", *ARMS)}
        check_dreams(data, target, ids, idx)
    else:
        assert set(idx) == {
            (f"{s}{ids}-{i}", a) for s in "AB" for i in range(6) for a in AB
        }
        assert not data["decisions"]
    initial = {}
    with np.load(base / "tape.npz", allow_pickle=False) as tape:
        obs, act, force = (tape[key] for key in ("obs", "act", "force"))
        assert (
            obs.shape == (n, 120, 2330)
            and act.shape == (n, 120, 4)
            and force.shape == (n, 120, 3, 4)
        )
        assert obs.dtype == act.dtype == np.float32 and force.dtype == np.float64
        assert (
            np.isfinite(obs).all()
            and np.isfinite(act).all()
            and np.abs(act).max() <= 1.0
        )
        for i, r in enumerate(data["episodes"]):
            h = r["first_row"]
            identity = (r["key"], r["arm"].startswith("att1"))
            assert initial.setdefault(identity, h) == h == binary(obs[i, 0])
            assert raw_digest(r, obs[i], act[i]) == data["hashes"]["real"][i]
            assert data["readouts"][i]["observations"] == binary(obs[i])
            assert data["readouts"][i]["actions"] == binary(act[i])
            assert binary(force[i]) == witness["forces"][i]
            check_force(r, force[i])
            if is_c:
                cue = (
                    [0.0, 0.7, 0.0, 0.7]
                    if target[r["key"]]["i"] >= 4
                    else [0.0, 0.0, 0.7, 0.7]
                )
                assert (obs[i, :, 22:26] == np.array(cue, np.float32)).all()
            else:
                sk = r["key"][0]
                j = int(r["key"][-1])
                name = f"Suite{sk}_eval_s{ids}_{j}"
                if sk == "A":
                    name += "_frag" if j % 2 == 0 else "_heavy"
                assert r["world"] == name
        if is_c:
            assert all(initial[k, False] != initial[k, True] for k in ids)
    if replays:
        canonical = (base / "metrics.json").read_bytes()
        ref = digest(base / "tape.npz")
        for run in MODES[1:]:
            p = R / run / job
            assert (p / "metrics.json").read_bytes() == canonical, (
                job,
                run,
                "numeric JSON",
            )
            assert digest(p / "tape.npz") == ref, (job, run, "public streams or forces")
    return Counter(
        real_episodes=n,
        shadow_episodes=m,
        physics_substeps=n * 360,
        shadow_substeps=m * 180,
        float_leaves=all_leaves(data),
        searches=12 * is_c,
        paired_initial_states=len(initial),
        public_float32=n * 120 * 2334,
        witness_float64=n * 360 * 4,
        obs_action_scalar_digests=n,
        shadow_digests=m,
    )


def receipts(proto):
    intervals = []
    jobs = proto["panel"]["jobs"]
    for mode in MODES:
        folder = R / mode
        info = read(folder / "START.json")
        assert info["mode"] == mode and info["frozen"] == digest(FROZEN)
        assert info["workers"] == 16 and info["threads_per_worker"] == 1
        if mode == "primary":
            assert info == read(START)
            assert datetime.fromisoformat(info["time"]) > datetime.fromisoformat(
                proto["time"]
            )
        done = read(folder / "DONE.json")
        assert info.items() <= done.items()
        assert set(done["entries"]) == set(jobs)
        assert set(p.name for p in folder.iterdir()) == set(jobs) | {
            "START.json",
            "DONE.json",
        }
        pids = {e["worker"] for e in done["entries"].values()}
        assert len(pids) == 16
        for j, e in done["entries"].items():
            d = folder / j
            assert e["digest"] == digest(d / "metrics.json") and e["tape"] == digest(
                d / "tape.npz"
            )
        intervals.append(dict(**info, finish=done["finish"], pids=sorted(pids)))
    assert len({r["parent"] for r in intervals}) == 3
    assert len({p for t in intervals for p in t["pids"]}) == 48
    assert all(t["finish"] < u["time"] for t, u in zip(intervals, intervals[1:]))
    return intervals


def audit():
    proto = verify()
    runs = receipts(proto)
    jobs = proto["panel"]["jobs"]
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = ex.map(lambda k: check_shard(k, proto), sorted(jobs))
        counts = sum(results, Counter())
    assert (counts["real_episodes"], counts["shadow_episodes"], counts["searches"]) == (
        2496,
        6048,
        864,
    )
    return dict(
        runs=runs,
        per_run=dict(counts),
        unmetered=0,
        shadow_external_force_N=0.0,
        weight_fingerprint=proto["tensors"],
        model=proto["checkpoint"],
        checks=len(jobs),
        independent_replays=2,
        science_json_byte_mismatches=0,
        trace_mismatches=0,
        scientific_float_mismatches=0,
        substep_mismatches=0,
        parameter_drift=0,
        definition="Metrics JSON bytes and complete float32 observations/actions + float64 per-substep tapes. Wall time/PIDs only in receipts.",
    )

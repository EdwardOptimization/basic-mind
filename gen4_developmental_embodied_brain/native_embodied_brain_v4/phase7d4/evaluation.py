"""Read-only transcript tap around the original 7C-bis harness. Evaluation only."""

from __future__ import annotations

import copy
from dataclasses import fields
import hashlib

import numpy as np

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import (
    CountedMultiObjArenaEnv7CBis,
    OpaqueWorldHandle,
    build_infant_single_handles,
    build_suite_a_handles,
    build_suite_b_handles,
    build_suite_c_handles,
)
from native_embodied_brain_v4.phase7c_bis.run_phase7cbis_benchmark import (
    _eval_suite_ab_or_infant,
    _eval_suite_c_arm,
    EVAL_SEEDS as SEEDS,
)
from .planner import DreamPlanner
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import GlobalSimLedger
from .collect import VLA, FULL, UNC, FLAT
from .checkpoint import DAY

PRIOR = "V4_PriorOnly_NoDream_Abl"
OPEN = "V4_OpenLoop_ChunkDream_Abl"
ORDER = (VLA, FLAT, PRIOR, OPEN, UNC, FULL)


def digest(value):
    """Hash all raw bytes before the upstream script rounds telemetry."""
    hasher = hashlib.sha256()
    for item in fields(value):
        v = getattr(value, item.name)
        array = np.ascontiguousarray(v)
        if array.dtype.hasobject:
            raise TypeError(item.name)
        hasher.update(f"{item.name}/{array.dtype.str}/{array.shape}\n".encode())
        hasher.update(memoryview(array).cast("B"))
    return hasher.hexdigest()


class Transcript:
    """Delegates every call with its original handles, policy, PRNG and keyword arguments."""

    def __init__(self):
        self.ledger = GlobalSimLedger()
        self.arena = CountedMultiObjArenaEnv7CBis(ledger=self.ledger, horizon=120)
        self.horizon = self.arena.horizon
        self.traces = {}
        self.sensory = {}
        self.label = ""

    def group(self, key):
        self.label = key
        self.traces[key] = {"real": [], "shadow": []}
        self.sensory[key] = []
        return self

    def rollout_opaque(self, *args, **kwargs):
        out = self.arena.rollout_opaque(*args, **kwargs)
        self.traces[self.label]["real"].append(digest(out))
        # A read-only post hoc evaluator. No training code receives this telemetry.
        tr = out.obs_seq[:, :22]
        self.sensory[self.label].append(
            dict(
                wrist_max=float(tr[:, 21].max()),
                touch_max=float(tr[:, 10:12].max()),
                xyz_final=tr[-1, :3].tolist(),
                peak_fragile_N=float(out.peak_fragile_force),
                peak_robot_N=float(out.peak_robot_force),
                first_reached=int(out.steps_to_success),
                motion_work=float(np.abs(np.diff(tr[:, :3], axis=0) * out.act_seq[:-1, :3]).sum()),
                actions=hashlib.sha256(out.act_seq.tobytes()).hexdigest(),
                observations=hashlib.sha256(out.obs_seq.tobytes()).hexdigest(),
            )
        )
        return out

    def shadow_rollout_empty_hand_policy(self, *args, **kwargs):
        out = self.arena.shadow_rollout_empty_hand_policy(*args, **kwargs)
        self.traces[self.label]["shadow"].append(digest(out))
        return out

    def shadow_rollout_empty_hand(self, *args, **kwargs):
        out = self.arena.shadow_rollout_empty_hand(*args, **kwargs)
        self.traces[self.label]["shadow"].append(digest(out))
        return out

    def verify(self):
        assert self.ledger.real_eval_episodes == sum(len(x["real"]) for x in self.traces.values())
        assert self.ledger.empty_hand_shadow_episodes == sum(
            len(x["shadow"]) for x in self.traces.values()
        )
        assert self.ledger.uncounted_probe_episodes == 0
        assert self.ledger.shadow_max_external_contact_force_N == 0.0


class PlannerReadout:
    """Record public outputs of the planner after it returns."""

    def __init__(self, planner):
        self.planner = planner
        self.records = []

    def log(self, out):
        self.records.append(
            {
                item.name: (
                    getattr(out, item.name).tolist()
                    if isinstance(getattr(out, item.name), np.ndarray)
                    else getattr(out, item.name)
                )
                for item in fields(out)
            }
        )
        if len(self.records) % 8 == 0:
            print("Planning", out.mode, len(self.records), "of 40", flush=True)
        return out

    def rehearse_prior_only(self, *args, **kwargs):
        return self.log(self.planner.rehearse_prior_only(*args, **kwargs))

    def rehearse_closed_loop(self, *args, **kwargs):
        return self.log(self.planner.rehearse_closed_loop(*args, **kwargs))

    def rehearse_open_loop_chunk(self, *args, **kwargs):
        return self.log(self.planner.rehearse_open_loop_chunk(*args, **kwargs))


def layouts(env: CountedMultiObjArenaEnv7CBis):
    assert tuple(SEEDS) == tuple(range(8100, 8105))
    infant = {s: build_infant_single_handles(env, seed=s, n_worlds=6) for s in SEEDS}
    a = {s: build_suite_a_handles(env, seed=s, n_worlds=6, tag="eval") for s in SEEDS}
    b = {s: build_suite_b_handles(env, seed=s, n_worlds=6, tag="eval") for s in SEEDS}
    c = {s: build_suite_c_handles(env, seed=s, tag="eval") for s in SEEDS}
    second: dict[tuple[int, int], OpaqueWorldHandle] = {}
    persistence: dict[tuple[int, int, int], OpaqueWorldHandle] = {}
    for s, hh in c.items():
        for i, h in enumerate(hh):
            rng = np.random.default_rng(int(s) * 10000 + i * 97 + 55)
            second[s, i] = env.resample_layout_handle(h, rng, layout_tag="att2")
            for rep in range(3):
                persistence[s, i, rep] = env.resample_layout_handle(h, rng, layout_tag=f"pers{rep}")
    return infant, a, b, c, second, persistence


def summary(d):
    return {k: v for k, v in d.items() if k != "records"}


def score(a, b, c):
    n = a["n_trials"] + b["n_trials"] + c["n_trials"]
    assert (a["n_trials"], b["n_trials"], c["n_trials"]) == (30, 30, 40)
    s = a["successes"] + b["successes"] + c["att2_successes"]
    d = a["damaged"] + b["damaged"] + c["att2_damaged"]
    collat = (
        a["collateral_fragile_broken"] + b["collateral_fragile_broken"] + c["att2_collateral_broken"]
    )
    return dict(
        total_successes=s,
        total_trials=n,
        overall_success_rate=round(s / n, 4),
        total_damaged=d,
        overall_damage_rate=round(d / n, 4),
        total_collateral_fragile_broken=collat,
        suite_a_succ=f"{a['successes']}/30",
        suite_b_succ=f"{b['successes']}/30",
        suite_c_att2_succ=f"{c['att2_successes']}/40",
        suite_c_persistence=c["persistence_formatted"],
    )


def primary(suite):
    tap = Transcript()
    infant, a, b, c, att2, persist = layouts(tap.arena)
    day1 = dict(growth_metadata=suite.day1_growth_audit)
    sample = None
    for key, name, field in zip(
        DAY,
        ("ungrown", "conserved", "bridge_only", "full_unconstrained"),
        ("ungrown", "conserved_zero_residual", "bridge_only_unconstrained", "full_unconstrained"),
        strict=True,
    ):
        s, first = _eval_suite_ab_or_infant(tap.group(key), getattr(suite, key + "_agent"), infant)
        if sample is None:
            sample = first
        day1[field + "_infant"] = summary(s)
        day1[name + "_records"] = s["records"]
        print(key, summary(s), flush=True)
    assert tap.traces[DAY[0]] == tap.traces[DAY[1]]
    ab = {
        VLA: suite.vla_agent,
        FLAT: suite.flat_agent,
        UNC: suite.unconstrained_agent,
        FULL: suite.full_agent,
    }
    ra, rb, rc = {}, {}, {}
    for name, ag in ab.items():
        ra[name], _ = _eval_suite_ab_or_infant(tap.group(name + "/a"), ag, a)
        rb[name], _ = _eval_suite_ab_or_infant(tap.group(name + "/b"), ag, b)
        print(name, summary(ra[name]), summary(rb[name]), flush=True)
    for name in (PRIOR, OPEN):  # The original design shares awake A/B and changes only C rehearsal.
        ra[name], rb[name] = copy.deepcopy(ra[FULL]), copy.deepcopy(rb[FULL])
    planner = DreamPlanner(
        suite.full_agent.vision_encoder,
        suite.ctx_encoder,
        suite.world_model,
        suite.prior_closed,
        suite.prior_open,
        genes=suite.full_agent.core.g,
    )
    planner = PlannerReadout(planner)
    diagnostics = {}
    for name in ORDER:
        planner.records = []
        rc[name] = _eval_suite_c_arm(tap.group(name + "/c"), name, suite, planner, c, att2, persist)
        diagnostics[name] = planner.records
        print(name, "C", summary(rc[name]), flush=True)
    common = [
        (left, right)
        for left, right in zip(rc[FULL]["records"], rc[PRIOR]["records"], strict=True)
        if left["att2_success"] and right["att2_success"]
    ]
    matched = {"n_common_success_worlds": len(common)}
    for i, method in enumerate(["full", "prior"]):
        for k in ("persistence_successes", "persistence_trials"):
            matched[f"{method}_common_{k}"] = sum(pair[i][k] for pair in common)
    p4b = {}
    for panel, hh, normal in [("suite_a", a, ra[FULL]), ("suite_b", b, rb[FULL])]:
        p4b[panel + "_normal"] = summary(normal)
        for label, fv, fp in (("freeze_vision", True, False), ("freeze_proprio_tact", False, True)):
            nm = panel + "_" + label
            result, _ = _eval_suite_ab_or_infant(tap.group(nm), suite.full_agent, hh, fv, fp)
            p4b[nm] = summary(result)
    tap.verify()
    assert tap.ledger.empty_hand_shadow_episodes == 1120
    assert tap.ledger.real_eval_episodes == 960 + sum(t["persistence_trials"] for t in rc.values())
    return (
        dict(
            overall_scoreboard={n: score(ra[n], rb[n], rc[n]) for n in ORDER},
            day1_single_factor_same_recipient_audit=day1,
            suite_a_intent_pick=ra,
            suite_b_hidden_latch_drawer=rb,
            suite_c_pessimistic_dream=rc,
            suite_c_matched_common_persistence=matched,
            p4b_dual_sensory_freeze=p4b,
            planning_telemetry=diagnostics,
            raw_transcripts=tap.traces,
            telemetry=tap.sensory,
        ),
        tap.ledger,
        sample,
    )


def extra_controls(suite, reference):
    """Additional *evaluation only* interventions on the very same layouts. Separate ledger."""
    tap = Transcript()
    infant, a, b, c, att2, persist = layouts(tap.arena)
    agent = suite.full_agent
    plain = copy.deepcopy(agent)
    plain.enable_fast_weights = False
    plain.fast_lr = 0.0
    raw = copy.deepcopy(agent)
    raw.reference = 0.0
    from .genome import install, ZERO
    passive = copy.deepcopy(agent)
    passive.core.prebrake = 0.
    skin = copy.deepcopy(agent)
    skin.core.impulse = 0.
    original = copy.deepcopy(agent)
    install(original.core, ZERO)
    nocortex = copy.deepcopy(agent)
    nocortex.core.state_path.zero_()
    no_history_touch = copy.deepcopy(agent)
    no_history_touch.core.tactile_path.zero_()
    cases = [
        ("adult_infant", agent, infant),
        ("infant_on_a", suite.day1_ungrown_agent, a),
        ("no_local_a", plain, a),
        ("no_local_b", plain, b),
        ("raw_cmd_local_a", raw, a),
        ("raw_cmd_local_b", raw, b),
        ("no_prebrake_a", passive, a),
        ("no_impulse_a", skin, a),
        ("no_prebrake_b", passive, b),
        ("no_impulse_b", skin, b),
        ("untrained_meta_init_a", original, a),
        ("untrained_meta_init_b", original, b),
        ("slow_readout_off_b", nocortex, b),
        ("slow_tactile_input_off_b", no_history_touch, b),
    ]
    result = {}
    for name, ag, handles in cases:
        rows, _ = _eval_suite_ab_or_infant(tap.group(name), ag, handles)
        result[name] = rows
        print("diagnostic", name, summary(rows), flush=True)
    # Reuse the exact layout and reset perturbation. For second attempts, keep the
    # actual Full parameter vector fixed, changing only the tested awake mechanism.
    chosen = reference["planning_telemetry"][FULL]
    assert len(chosen) == 40
    for name, ag, retry in (
        ("no_local_c_attempt1", plain, False),
        ("raw_cmd_local_c_attempt1", raw, False),
        ("no_local_c_attempt2", plain, True),
        ("raw_cmd_local_c_attempt2", raw, True),
        ("no_prebrake_c_attempt1", passive, False),
        ("no_impulse_c_attempt1", skin, False),
        ("no_prebrake_c_attempt2", passive, True),
        ("no_impulse_c_attempt2", skin, True),
        ("zero_theta_c_attempt2", agent, True),
    ):
        tap.group(name)
        rows = []
        for sd, handles in c.items():
            for i, h in enumerate(handles):
                ag.clear_consolidated_theta()
                if retry and ag is not agent:
                    ag.sleep_consolidate(chosen[len(rows)]["best_params"])
                ag.reset_episode()
                rng = np.random.default_rng(int(sd) * 1000 + i * 31 + (3 if retry else 1))
                out = tap.rollout_opaque(
                    att2[sd, i] if retry else h,
                    ag.act,
                    rng,
                    category="real_eval",
                    on_step_feedback=ag.on_step_feedback,
                )
                rows.append(
                    dict(
                        seed=int(sd),
                        world=h.name,
                        success=bool(out.success),
                        damaged=bool(out.damaged),
                        collateral_fragile_broken=bool(out.collateral_fragile_broken),
                    )
                )
        result[name] = dict(
            records=rows,
            n_trials=len(rows),
            successes=sum(r["success"] for r in rows),
            damaged=sum(r["damaged"] for r in rows),
        )
        print("diagnostic", name, summary(result[name]), flush=True)
    baseline = copy.copy(suite)
    baseline.full_agent = original
    g0 = PlannerReadout(DreamPlanner(original.vision_encoder, suite.ctx_encoder, suite.world_model,
                                     suite.prior_closed, suite.prior_open, genes=original.core.g))
    rows = _eval_suite_c_arm(tap.group("untrained_meta_init_c"), FULL, baseline, g0, c, att2, persist)
    print("diagnostic G0", summary(rows), flush=True)
    tap.verify()
    assert tap.ledger.real_eval_episodes == 860 + rows["persistence_trials"]
    assert tap.ledger.empty_hand_shadow_episodes == 280
    paired = {}
    for before, after in [(DAY[0], "adult_infant"), (FULL + "/a", "infant_on_a")]:
        paired[after] = sum(
            x == y
            for x, y in zip(
                reference["raw_transcripts"][before]["real"], tap.traces[after]["real"], strict=True
            )
        )
    return dict(
        results=result,
        untrained_meta_init_c=rows,
        untrained_planning=g0.records,
        bit_identical=paired,
        raw_transcripts=tap.traces,
        telemetry=tap.sensory,
        ledger=tap.ledger.to_dict(),
    ), tap.ledger


class SubstepAudit:
    """Passive aggregate across all 3 executions. No contact samples reach the policy.

    Observe the existing return value, never call any extra MuJoCo function. The empty
    apparatus has no scene object sensor. Count its integrator calls separately.
    """
    def __init__(self):
        import mujoco
        import sys
        self.m = sys.monitoring
        self.cls = CountedMultiObjArenaEnv7CBis
        self.return_code = self.cls._contact_forces_all_scene_3d.__code__
        self.real = self.cls.rollout_opaque.__code__
        self.callers = (self.real, self.cls.shadow_rollout_empty_hand.__code__,
                        self.cls.shadow_rollout_empty_hand_policy.__code__)
        self.integrate = mujoco.mj_step
        self.count = [0, 0]
        self.current = []
        self.chunks = []

    def on_return(self, code, offset, value):
        self.current.append(value)
        if len(self.current) == 360:
            block = np.asarray(self.current, dtype="<f8")
            assert block.shape == (360, 4)
            self.chunks.append(hashlib.sha256(block.tobytes()).hexdigest())
            self.current.clear()

    def on_call(self, code, offset, fn, arg0):
        if fn is self.integrate:
            self.count[int(code is not self.real)] += 1

    def __enter__(self):
        m = self.m
        self.id = next(i for i in (1, 0, 2, 5) if m.get_tool(i) is None)
        m.use_tool_id(self.id, "7d4-substeps")
        m.register_callback(self.id, m.events.PY_RETURN, self.on_return)
        m.register_callback(self.id, m.events.CALL, self.on_call)
        m.set_local_events(self.id, self.return_code, m.events.PY_RETURN)
        for code in self.callers:
            m.set_local_events(self.id, code, m.events.CALL)
        return self

    def __exit__(self, typ, exc, tb):
        m = self.m
        for code in (*self.callers, self.return_code):
            m.set_local_events(self.id, code, 0)
        for event in (m.events.PY_RETURN, m.events.CALL):
            m.register_callback(self.id, event, None)
        m.free_tool_id(self.id)

    def receipt(self, real, shadow):
        assert not self.current and len(self.chunks) == real
        assert self.count == [360 * real, 180 * shadow], self.count
        return dict(episodes=len(self.chunks), real_steps=self.count[0], shadow_steps=self.count[1],
                    format="SHA256 float64-LE [120,3,4] per physical episode in call order",
                    forces=self.chunks)

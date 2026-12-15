"""Post-run diagnostics. No simulator calls, optimizer steps, evaluation feedback or checkpoint updates.

The first panel replays *training* records. It estimates instantaneous actuator force at
a fixed input state, never the counterfactual contact reaction or task outcome. All
geometric constants here describe the public observation and action conventions of the
fixed apparatus. They are intentionally kept out of the policy and training process.
"""

from __future__ import annotations

import copy
import json
from collections import Counter

import numpy as np
import torch

from .audit_results import PANELS, OUT, read
from .checkpoint import safe, MODEL, materialize
from .collect import CACHE, FULL, FLAT, read_experience, sha
from .evaluation import PRIOR
from .v4_7d4_brain_agent import local_response
from .v4_7d4_trainer import CORE_SEED, unpack_brain, traces


def servo_force(kind, x, command):
    """First-substep static force for the three translational position servos.

    Source: original arena lines 238-240, 312-314, 674-675, 872-881. Same
    instantaneous observed state in both calculations; 3-D contact is not simulated.
    """
    origin, scale, stiffness, damping, limits = {
        "a": (
            [0.0, 0.0, 0.018],
            [0.18, 0.18, 0.102],
            [150.0, 150.0, 380.0],
            [22.0, 22.0, 38.0],
            [28.0, 28.0, 52.0],
        ),
        "b": (
            [-0.04, 0.0, 0.028],
            [0.14, 0.18, 0.052],
            [320.0, 260.0, 260.0],
            [24.0, 20.0, 20.0],
            [38.0, 28.0, 26.0],
        ),
    }[kind]
    target = np.asarray(origin) + np.asarray(scale) * command[..., :3]
    position = x[..., :3] * np.array([0.2, 0.2, 0.16])
    velocity = x[..., 5:8] * 0.5
    raw = (target - position) * stiffness - velocity * damping
    return np.clip(raw, -np.asarray(limits), limits)


@torch.no_grad()
def one_step(reference=1.0, genes=None):
    root = CACHE / FULL
    pins = read(root / "refine.json")
    assert sha(root / "first_sleep.pt") == pins["initial"] and sha(root / "refine.npz") == pins["tape"]
    ag = unpack_brain(safe(root / "first_sleep.pt")["agent"])
    # Always reproduce the factual policy. Simulate the alternative learner on
    # those same outgoing efference copies and observed states, without closing the loop.
    branch = copy.deepcopy(ag)
    branch.reference = reference
    if genes is not None:
        from .genome import install
        install(branch.core, genes)
    ctrl = copy.deepcopy(branch)
    records = read_experience(root / "refine.npz")
    assert len(records) == 48
    rng = np.random.default_rng(CORE_SEED)
    groups = {"a": [], "b": []}
    for i, r in enumerate(records):
        # Same collection order as refine.py, the policy itself receives no such metadata.
        name = "b" if 24 <= i < 40 else "a"
        ag.reset_episode()
        ctrl.reset_episode()
        branch.reset_episode()
        sigma = float(rng.uniform(0.02, 0.07))
        rng.random(4)  # advance past four reset draws, without reconstructing their values
        history, other = [], []
        for t, (x, u) in enumerate(zip(r.obs_seq, r.act_seq, strict=True)):
            jitter = rng.normal(0.0, sigma, 4).astype(np.float32)
            real = np.clip(ag.act(x) + jitter, -1.0, 1.0)
            assert np.array_equal(real, u), (i, t, real, u)
            alt = np.clip(ctrl.act(x) + jitter, -1.0, 1.0)
            assert torch.equal(ctrl.h_fast, ag.h_fast)
            intervention = np.clip(branch.act(x) + jitter, -1.0, 1.0)
            if reference == 1.0 and genes is None:
                assert np.array_equal(intervention, real)
            assert torch.equal(ctrl.h_slow, branch.h_slow)
            history.append(intervention)
            other.append(alt)
            if t + 1 < len(r.obs_seq):
                nxt = r.obs_seq[t + 1]
                # Start each new intervention at the factual pre-update state. Keep
                # relaxation, remove just the latest pressure x mismatch innovation.
                ctrl.set_state(
                    local_response(
                        x,
                        u,
                        nxt,
                        branch._last_h_fast_np,
                        branch.local_state(),
                        branch.core.response.numpy(),
                        0.0,
                        branch.fast_decay,
                        reference, branch.core.g,
                    )
                )
                branch.on_step_feedback(x, u, nxt)
                ag.on_step_feedback(x, u, nxt)
        on = np.array(history)[1:]
        off = np.array(other)[1:]
        sense = r.obs_seq[1:, :22]
        groups[name].append((i, sense, on, off))
    return {name: summarize_force(name, frames) for name, frames in groups.items()}


def summarize_force(name, frames):
    ids, x, on, off = zip(*frames, strict=True)
    x, on, off = map(np.stack, (x, on, off))
    fon, foff = servo_force(name, x, on), servo_force(name, x, off)
    delta = abs(fon) - abs(foff)
    smaller = abs(on[:, :, :3]) < abs(off[:, :, :3])
    vel = x[..., 5:8].astype(float) * 0.5
    power_change = (fon - foff) * vel
    # Negative change along a moving axis can be useful braking. Conditioning
    # separately on near rest avoids conflating this with sustained pressure.
    loaded = x[..., [10, 11, 21]].max(-1, keepdims=True) > 0.53
    slow_load = (abs(vel) < 0.01) & loaded
    # Test the position term alone as well, without the instantaneous damping term.
    stationary = x.copy()
    stationary[..., 5:8] = 0
    spring_delta = abs(servo_force(name, stationary, on)) - abs(servo_force(name, stationary, off))
    pick = slow_load & (spring_delta > 0) & smaller

    n, t, k = np.unravel_index(np.where(pick, delta, -np.inf).argmax(), delta.shape)

    def row(v):
        return [float(h) for h in v[n, t, :3]]

    return dict(
        episodes=len(ids),
        verified_noisy_commands=len(ids) * 120,
        evaluations=delta.size,
        signed_mean_delta_abs_force_N=float(delta.mean()),
        quasi_static=dict(
            n=int(slow_load.sum()),
            speed_below_m_s=0.01,
            load_above=0.53,
            force_raised_over_point1=int((slow_load & (delta > 0.1)).sum()),
            force_lowered_over_point1=int((slow_load & (delta < -0.1)).sum()),
            smaller_command_higher_force_and_position_term=int((pick & (delta > 0.1)).sum()),
        ),
        power_at_fixed_velocity=dict(
            average_change_W=float(power_change.mean()),
            increased_above_1mW=int((power_change > 0.001).sum()),
            decreased_above_1mW=int((power_change < -0.001).sum()),
            increased_with_larger_force=int(((delta > 0.1) & (power_change > 0.001)).sum()),
        ),
        thresholds={
            str(limit): dict(
                raised=int((delta > limit).sum()),
                lowered=int((delta < -limit).sum()),
                reduced_command_raised_force=int(((delta > limit) & smaller).sum()),
                episodes_any_rise=int(np.any(delta > limit, axis=(1, 2)).sum()),
            )
            for limit in (0.01, 0.1, 0.25, 0.5)
        },
        example=dict(
            index=ids[n],
            frame0=int(t + 1),
            axis="xyz"[k],
            previous=frames[n][1][t - 1, :3].tolist() if t else None,
            observed=x[n, t, :22].tolist(),
            command_on=row(on),
            command_off=row(off),
            estimated_force_on_N=row(fon),
            estimated_force_off_N=row(foff),
            abs_effort_delta_N=float(delta[n, t, k]),
            position_term_delta_N=float(spring_delta[n, t, k]),
            power_delta_W=float(power_change[n, t, k]),
        )
        if pick.any()
        else None,
    )


def change(reference, candidate):
    err = (candidate - reference).abs()
    return dict(
        mean=float(err.mean()),
        max=float(err.max()),
        p95=float(torch.quantile(err.flatten(), 0.95)),
        xyz_mean=float(err[..., :3].mean()),
    )


@torch.no_grad()
def past_inputs(ag, records):
    """Readout sensitivity on recorded input sequences. No closed-loop claim."""
    batch = traces(ag, records, "cpu")
    x, hf, base, h = batch.x, batch.fast, batch.base, batch.slow
    no_touch = x.clone()
    no_touch[:, :, 10:22] = 0
    state = torch.zeros_like(h[:, 0])
    off = []
    core = ag.core
    for obs in no_touch.unbind(1):
        state = core.slow_state(obs, state)
        off.append(state)
    off = torch.stack(off, 1)
    start = 80
    gate = core.motor_guard(x[:, start:, 10:22], torch.zeros_like(x[:, start:, :1]))
    rho = core.affinity(x[:, start:])

    def out(hs):
        feat = core.motor_features(x[:, start:], hf[:, start:], hs)
        logits = core.read_motor(feat, hs, rho, base[:, start:])
        cmd = torch.tanh(logits) * gate + batch.correction[:, start:]
        cmd[..., :3] -= (rho @ core.admittance) * x[:, start:, 5:8]
        return cmd.clip(-1.0, 1.0)

    past = h[:, start:]
    original = out(past)
    result = dict(
        records=len(records),
        read_frames=[80, 119],
        all_slow_zero=change(original, out(past * 0.0)),
        same_time_other_trajectory=change(original, out(past.roll(len(past) // 2, 0))),
        all_slow_touch_zero=change(original, out(core.event_readout(off[:, start:], core.genome))),
        same_episode_minus40=change(original, out(h[:, start-40:80])),
        event_only_swap=change(original, out(torch.cat((past[..., :32], past[..., 32:].roll(len(past)//2, 0)), -1))),
        event_only_minus40=change(original, out(torch.cat((past[..., :32], h[:, start-40:80, 32:]), -1))),
        event_zero=change(original, out(torch.cat((past[..., :32], past[..., 32:] * 0.), -1))),
        event_between_spread=past[..., 32:].std(0).mean(0).tolist(),
    )
    for lag in (1, 12, 24, 48, 72):
        # At time t, let the slow pathway miss tactile history through t-lag.
        # All other states, fast-side force feedback, and the last lag inputs are factual.
        state = off[:, start - lag : 120 - lag]
        for k in range(lag - 1, -1, -1):
            state = core.slow_state(x[:, start - k : 120 - k], state)
        result[f"intact_suffix_{lag}"] = change(original, out(core.event_readout(state, core.genome)))
    return result


def planner_panel(z):
    """Matched world audit of the locked planner. Never call the environment here."""
    rows = z[PANELS[2]][FULL]["records"]
    others = z[PANELS[2]][PRIOR]["records"]
    plans = z["planning_telemetry"]
    aggregate = {}
    changed = []
    for j, (entry, ref) in enumerate(zip(plans[FULL], plans[PRIOR], strict=True)):
        assert entry["prior_params"] == ref["best_params"] and entry["ctx_norm"] == ref["ctx_norm"]
        assert rows[j]["world"] == others[j]["world"]
        changed.append(entry["best_params"] != entry["prior_params"])
    for mode in ("drawer_c", "peg_c"):
        world = [j for j, r in enumerate(rows) if r["body_mode"] == mode]
        edits = [j for j in world if changed[j]]

        def metric(j):
            e = plans[FULL][j]
            return e["dream_score_best"] - e["dream_score_prior"]

        def summary(ids):
            scores = [metric(j) for j in ids]
            return dict(
                count=len(ids),
                prior_only_pass=sum(others[j]["att2_success"] for j in ids),
                predicted_improvement=sum(s > 0 for s in scores),
                pass_with_planner=sum(rows[j]["att2_success"] for j in ids),
                gain=sum(rows[j]["att2_success"] and not others[j]["att2_success"] for j in ids),
                loss=sum(others[j]["att2_success"] and not rows[j]["att2_success"] for j in ids),
                new_damage=sum(not others[j]["att2_damaged"] and rows[j]["att2_damaged"] for j in ids),
                mean_change_pre_shadow=float(np.mean(scores)) if scores else None,
            )

        risks = {}
        for label in (False, True):
            group = [
                plans[FULL][j]["force_risk_best"] for j in world if rows[j]["att2_damaged"] == label
            ]
            risks[str(label)] = {
                "n": len(group),
                "mean": float(np.mean(group)) if group else None,
            }
        theta = torch.tensor([plans[FULL][j]["best_params"] for j in world])
        assert all(
            plans[FULL][j]["selected_j"] - plans[FULL][j]["prior_j"] > plans[FULL][j]["decision_margin"]
            for j in edits
        )
        assert all(
            plans[FULL][j]["prior_params"] == plans[FULL][j]["shortlist"][0]["parameters"] for j in world
        )
        aggregate[mode] = dict(
            changed=summary(edits),
            kept=summary([j for j in world if not changed[j]]),
            by_damage_risk=risks,
            mean_modulation_norm=float(theta.norm(dim=-1).mean()),
            mean_selected_gain_post_shadow=float(
                np.mean([plans[FULL][j]["selected_j"] - plans[FULL][j]["prior_j"] for j in world])
            ),
            estimated_prior_risk=float(np.mean([plans[FULL][j]["prior_risk"] for j in world])),
            estimated_selected_risk=float(np.mean([plans[FULL][j]["force_risk_best"] for j in world])),
            att1_pass=sum(rows[j]["att1_success"] for j in world),
            att1_broken=sum(rows[j]["att1_damaged"] for j in world),
        )
    return aggregate


def drawer_panel(z):
    report = {}
    for label in (
        FULL,
        FLAT,
        "no_prebrake_b",
        "no_impulse_b",
        "untrained_meta_init_b",
        "no_local_b",
        "raw_cmd_local_b",
        "slow_readout_off_b",
        "slow_tactile_input_off_b",
    ):
        block = z[PANELS[1]].get(label) or z["mechanism_controls"]["results"][label]
        groups = Counter()
        for r in block["records"]:
            bits = [r[k] for k in ("stage1_cleared", "latch_unlocked", "success", "damaged")]
            groups["".join(str(int(bit)) for bit in bits)] += 1
        report[label] = dict(sorted(groups.items()))
    return dict(bit_order=["ever_clear", "unlocked", "end_pass", "broken"], groups=report)


def main():
    torch.set_num_threads(1)
    z = read(OUT)
    suite = materialize(safe(MODEL))
    elite = [s for s in read_experience(CACHE / FULL / "relay.npz") if s.ep_reward >= 8]
    assert len(elite) == z["train_stats"]["full"]["high_rew_B"]
    compare = read(OUT.parent/"damage_readout.json")
    former = read(OUT.parents[1]/"phase7d3"/"damage_readout.json")
    diagnostics = dict(
        held_B_events=compare["slow_assay"],
        previous_7d3_B=former["slow_assay"],
        kinematic_effects=compare["streams"],
        checkpoint=sha(MODEL),
        main_sha=sha(OUT),
        simulation_calls=0,
        context="Post hoc. Force proxies use the input state only. Readout changes use recorded training inputs.",
        initial_refine_force=one_step(),
        final_rule_initial_refine=one_step(genes=safe(MODEL)["gene"].numpy()),
        final_rule_raw=one_step(0., genes=safe(MODEL)["gene"].numpy()),
        raw_cmd_same_history=one_step(reference=0.0),
        previous_7d1=read(OUT.parents[1] / "phase7d" / "transfer_diagnostics.json")[
            "initial_refine_force"
        ],
        slow_channel=past_inputs(suite.full_agent, elite),
        drawer_worlds=drawer_panel(z),
        plan_changes=planner_panel(z),
    )
    print(json.dumps(diagnostics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

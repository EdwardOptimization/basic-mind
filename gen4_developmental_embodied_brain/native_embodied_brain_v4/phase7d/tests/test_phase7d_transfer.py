"""Independent checks of 7D-1 operator transfer, separate from the nine inherited gates."""

from __future__ import annotations

import numpy as np
import torch
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import OBS_DIM
from native_embodied_brain_v4.phase7d.checkpoint import MODEL, materialize, safe
from native_embodied_brain_v4.phase7d.v4_7d1_brain_agent import local_response
from native_embodied_brain_v4.phase7d.v4_7d1_trainer import live_offsets


def apply(x, u, y, pre, state=None, lr=1.0):
    w, b = state or (np.zeros((4, 48), np.float32), np.zeros(4, np.float32))
    return local_response(x, u, y, pre, w, b, lr, 0.88)


def vectors():
    x = np.zeros(OBS_DIM, np.float32)
    y = x.copy()
    y[[10, 11, 21]] = (0.82, 0.77, 0.93)
    return (
        x,
        np.float32([0.75, -0.56, 0.21, -0.83]),
        y,
        np.linspace(-1.0, 1.0, 48, dtype=np.float32),
    )


def test_local_update_obstruction_strain_and_odd_reflection():
    x, u, y, h = vectors()
    w, b = apply(x, u, y, h)
    assert np.all(u * b < 0.0) and np.all((w @ h) * u < 0.0)
    reverse = apply(x, -u, y, h)
    assert np.array_equal(reverse[0], -w) and np.array_equal(reverse[1], -b)
    smaller = apply(x, u, y * 0.3, h)
    assert np.all(abs(smaller[1]) < abs(b))
    # Free motion, correct motion under load, no efference, or an ablated rule.
    traveling = y.copy()
    traveling[:5] = u[[0, 1, 2, 3, 3]] / 16.0
    for act, after, rate in (
        (u, x, 1.0),
        (u, traveling, 1.0),
        (u * 0, y, 1.0),
        (u, y, 0.0),
    ):
        assert all(not np.any(t) for t in apply(x, act, after, h, lr=rate))


def test_sustained_load_balance_bound_and_relaxation():
    x, u, y, h = vectors()
    u = np.sign(u)
    w, b = apply(x, u, y, h)
    for _ in range(600):
        w, b = apply(y, u, y, h, (w, b))
        assert abs(w.sum(-1)).max() < 5.0e-8
        # |pre| <= 2, |repel| <= 1 for clipped commands and unit learning rate.
        assert abs(w).max() < 0.0042 and abs(b).max() <= 0.10
    assert abs(w).max() > 0.0001
    for _ in range(160):
        w, b = apply(x, u, x, h, (w, b))
    assert abs(b).max() < 1.0e-30 and abs(w).max() < 1.0e-10


def test_total_efference_is_used_even_with_zero_residual():
    agent = materialize(safe(MODEL)).day1_conserved_agent
    x, u, y, h = vectors()
    x[22] = 1.0
    expected = agent.act(x)
    actual = -u
    assert np.max(abs(expected - actual)) > 0.2
    intended = apply(x, actual, y, agent._last_h_fast_np)
    agent.on_step_feedback(x, actual, y)
    assert np.array_equal(agent.W_fast, intended[0]) and np.array_equal(
        agent.brake, intended[1]
    )
    assert np.any(agent.W_fast)
    assert set(agent.sleep_consolidate(np.ones(12, np.float32)).values()) == {0}
    assert not np.any(agent.W_fast) and not np.any(agent.brake)
    assert torch.equal(agent.theta_reflex, torch.ones(12))


def test_replayed_feedback_is_causal_and_matches_single_steps():
    agent = materialize(safe(MODEL)).full_agent
    rng = np.random.default_rng(806)
    controls = rng.uniform(-1, 1, (2, 36, 4)).astype(np.float32)
    history = rng.uniform(-0.6, 1, (2, 36, 26)).astype(np.float32)
    h = rng.uniform(-1, 1, (2, 36, 48)).astype(np.float32)
    calc = live_offsets(agent, *map(torch.from_numpy, (history, controls, h))).numpy()
    for i in range(len(controls)):
        agent.reset_episode()
        for t in range(35):
            ref = agent.brake + agent.W_fast @ h[i, t]
            np.testing.assert_allclose(ref, calc[i, t], atol=2e-8, rtol=1e-6)
            agent._last_h_fast_np = h[i, t].copy()
            agent.on_step_feedback(history[i, t], controls[i, t], history[i, t + 1])
    history[:, 20:] = -history[:, 20:]
    moved = live_offsets(agent, *map(torch.from_numpy, (history, controls, h))).numpy()
    assert np.array_equal(calc[:, :20], moved[:, :20])
    assert not np.array_equal(calc[:, 20:], moved[:, 20:])


def test_imprinting_preserves_fast_path_and_recruits_only_public_inputs():
    suite = materialize(safe(MODEL))
    for agent in (suite.full_agent, suite.flat_agent, suite.unconstrained_agent):
        core = agent.core
        assert all(not p.requires_grad for p in core.aim.parameters())
        assert all(not p.requires_grad for p in core.hand.parameters())
        assert all(p.requires_grad for p in core.spinal_guard.parameters())
        frames = torch.linspace(-2, 2, 7 * 26).reshape(7, 26)
        frames[:4, 22:] = core.anchors
        frames[4:, 22:] = core.centres
        aff = core.affinity(frames)
        assert torch.count_nonzero(aff[:4]) == 0
        assert torch.equal(aff[4:].argmax(-1), torch.arange(3))
        assert aff[4:].amin(-1).min() >= 0 and aff[4:].amax(-1).min() > 0.99
        assert (
            torch.count_nonzero(core.slow_state(frames, torch.zeros(7, 48))).item() > 0
            or agent is suite.flat_agent
        )
    flat = suite.flat_agent.core
    assert not torch.count_nonzero(flat.slow_state(frames, torch.ones(7, 48)))


def test_true_guard_bypass_on_trained_unconstrained_agent():
    agent = materialize(safe(MODEL)).unconstrained_agent
    x, _, y, _ = vectors()
    x[22:26] = agent.core.centres[0].numpy()
    y[22:26] = x[22:26]

    def run():
        all_u = []
        for theta in (np.zeros(12, np.float32), np.ones(12, np.float32) * 0.65):
            agent.sleep_consolidate(theta)
            for before, after in [(x, y), (y, y), (y, x)] * 8:
                action = agent.act(before)
                all_u.append(action)
                agent.on_step_feedback(before, action, after)
        return np.array(all_u)

    original = run()
    with torch.no_grad():
        agent.core.spinal_guard.k_wrist_raw.fill_(-20.0)
        agent.core.spinal_guard.k_tip_raw.fill_(20.0)
    assert np.array_equal(run(), original)


def test_position_target_can_reverse_the_sign_of_the_local_effort_change():
    """Mere rescaling toward the command origin need not unload a position servo.

    Single independent actuator, no upstream layout, rollout, train or eval calls.
    """
    import mujoco
    from native_embodied_brain_v4.phase7d.transfer_diagnostics import servo_force

    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
    <worldbody>
        <body><joint name="y" type="slide" axis="0 1 0" range="-.18 .18"/>
        <geom type="sphere" size=".02" mass=".4"/></body>
    </worldbody>
    <actuator>
        <position joint="y" kp="260" kv="20" forcerange="-28 28"
            ctrllimited="true" ctrlrange="-.18 .18"/>
    </actuator>
    </mujoco>
    """)
    data = mujoco.MjData(model)

    def measure(coord, cmd):
        data.qpos[0] = float(coord) * 0.20
        data.qvel[0] = 0.0
        data.ctrl[0] = float(cmd) * 0.18
        mujoco.mj_forward(model, data)
        return float(data.actuator_force[0])

    trials = []
    for position in (0.020, 0.081):
        x, u, y, h = vectors()
        x[1] = y[1] = position / 0.20
        u[:] = 0.0
        u[1] = 0.25
        # The previous force event is held equal. Only the absolute pose differs.
        _, brake = apply(x, u, y, h)
        v = u + brake
        assert 0.0 < v[1] < u[1]
        before = measure(y[1], u[1])
        after = measure(y[1], v[1])
        assert np.isclose(before, servo_force("b", y, u)[1], atol=1e-6)
        assert np.isclose(after, servo_force("b", y, v)[1], atol=1e-6)
        trials.append((brake[1], abs(after) - abs(before)))
    assert trials[0][0] == trials[1][0] and trials[0][1] < 0 < trials[1][1]

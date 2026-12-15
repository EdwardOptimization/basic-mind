"""Tests of transfer on synthetic counterexamples and training trajectories only."""

import numpy as np
import torch
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import OBS_DIM
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_dream_planner import make_open_loop_spline_policy
from native_embodied_brain_v4.phase7d4.checkpoint import MODEL, materialize, safe, assemble, CACHE
from native_embodied_brain_v4.phase7d4.genome import install, ZERO, safety_filter, DEFAULT
from native_embodied_brain_v4.phase7d4.planner import (
    DreamPlanner,
    FeedbackRollout,
    EmptyHandController,
    spline_tensor,
    simulated_forecast,
)
from native_embodied_brain_v4.phase7d4.sensory import D_H, M, D_IMPACT, D_SUMMARY, shock, pack_prediction, score_summary, hazard_parts
from native_embodied_brain_v4.phase7d4.v4_7d4_brain_agent import (
    equilibrium,
    fast_zero,
    local_offset,
    local_response,
    modulate,
)
from native_embodied_brain_v4.phase7d4.v4_7d4_trainer import live_offsets


def recipient():
    return materialize(safe(MODEL) if MODEL.is_file() else assemble())


def vectors():
    x = np.zeros(OBS_DIM, np.float32)
    y = x.copy()
    y[[10, 11, 21]] = (0.82, 0.77, 0.93)
    return x, np.float32([0.75, -0.56, 0.21, -0.83]), y, np.linspace(-1.0, 1.0, 48, dtype=np.float32)


def update(x, u, y, h, initial, ref=1.0, lr=1.0):
    bank = np.zeros((4, 3, 4), np.float32)
    bank[3].fill(1.)
    return local_response(x, u, y, h, initial, bank, lr, 0.88, ref)


def test_total_copy_eligibility_oddness_and_immediate_release():
    x, u, y, h = vectors()
    state = update(x, u, y, h, fast_zero())
    mirrored = update(x, -u, y, h, fast_zero())
    assert np.array_equal(state[0], -mirrored[0])
    assert np.array_equal(state[1], -mirrored[1])
    change = local_offset(u, y, h, state, 1.0)
    assert np.all(u * change < 0)
    assert not np.count_nonzero(local_offset(u, x, h, state, 1.0, prebrake=0.))
    assert not np.count_nonzero(update(y, u, x, h, state)[1])
    free = x.copy()
    free[5:8] = u[:3]
    for after, rate in ((free, 1.0), (y, 0.0)):
        assert not np.count_nonzero(
            local_offset(u, y, h, update(x, u, after, h, fast_zero(), lr=rate), 1.0)
        )
    ag = recipient().day1_conserved_agent
    install(ag.core, ZERO)
    x[22] = 1.0
    assert np.max(np.abs(ag.act(x) + u)) > 0.2
    hidden = ag._last_h_fast_np.copy()
    ag.on_step_feedback(x, -u, y)
    for j in (0, 1, 3):
        assert np.array_equal(ag.local_state()[j], update(x, -u, y, hidden, fast_zero())[j])
    ag.sleep_consolidate(np.ones(12, np.float32))
    assert all(not np.count_nonzero(a) for a in ag.local_state())
    assert torch.equal(ag.theta_reflex, torch.ones(12))


def test_moving_origin_counterexample_and_translation():
    x, u, y, h = vectors()
    cmd = np.full(4, 0.25, np.float32)
    for neutral in (0.0, 0.020 / 0.18, 0.081 / 0.18):
        s = fast_zero()
        s[2].fill(neutral)
        after = update(x, cmd, y, h, s)
        d = local_offset(cmd, y, h, after, 1.0)
        assert np.all(np.abs(cmd + d - neutral) < np.abs(cmd - neutral))
        # The same command in a translated coordinate frame produces the very same correction.
        shift = np.float32([0.15, -0.15, 0.1, -0.2])
        s[2][:] += shift
        other = update(x, cmd + shift, y, h, s)
        np.testing.assert_allclose(local_offset(cmd + shift, y, h, other, 1.0), d, atol=1e-6)
        if neutral > 0.25:
            raw = update(x, cmd, y, h, s, 0.0)
            z = local_offset(cmd, y, h, raw, 0.0)
            assert np.all(np.abs(cmd + z - neutral) > np.abs(cmd - neutral))


def test_estimation_from_anonymous_command_displacement_and_acceleration():
    core = recipient().full_agent.core
    bank = core.response.numpy()
    x = np.zeros(26, np.float32)
    for i in range(3):
        hold = np.zeros(4, np.float32)
        ev = np.zeros(2, np.float32)
        q = x.copy()
        q[:3] = [0.34, -0.04, 0.03]
        for j in range(50):
            nxt = q.copy()
            nxt[5:8] = np.float32([0.058, 0.017, -0.030]) * ((-1) ** j)
            step = nxt[5:8] * 0.031
            nxt[:3] += step
            truth = bank[0, i % 2, :3] * q[:3] + bank[1, i % 2, :3]
            vel = q[5:8]
            acc = nxt[5:8] - vel
            u = truth + bank[2, i % 2, :3] * vel + bank[3, i % 2, :3] * acc
            if i == 2:
                u = acc * 0.63
                truth = np.zeros_like(truth)
            hold, ev, _ = equilibrium(
                q,
                np.float32([*u, 0.0]),
                nxt,
                np.float32([*step, 0.0]),
                np.zeros(1, np.float32),
                hold,
                ev,
                bank,
            )
            q = nxt
        np.testing.assert_allclose(hold[:3], truth, atol=0.012)
        assert np.abs(hold[3]) < 1e-4
        fixed = equilibrium(q, np.full(4, 1.0), q, np.zeros(4), np.ones(1), hold, ev, bank)
        assert np.array_equal(fixed[0], hold) and np.array_equal(fixed[1], ev)


def test_self_prediction_bounded_zero_mean_and_relaxation():
    x, u, y, h = vectors()
    s = fast_zero()
    w, b, _, t, *_ = update(y, u, y, h, s)
    assert np.any(t)
    # At fixed h the learned response subtracts the delayed prediction; same trace,
    # zero previous weights leaves a larger update than continuing the current weights.
    prior = (w, b, s[2], t, s[4], s[5], *s[6:])
    empty = (w * 0, b, s[2], t, s[4], s[5], *s[6:])
    calibrated = update(y, u, y, h, prior)[0] - 0.88 * w
    raw = update(y, u, y, h, empty)[0]
    assert np.linalg.norm(calibrated) < np.linalg.norm(raw)
    for _ in range(300):
        s = update(y, u, y, h, s)
        assert np.abs(s[0].sum(-1)).max() < 1e-6
        assert np.abs(s[0]).max() <= 0.02001 and np.abs(s[1]).max() <= 0.125
    assert np.abs(s[0]).max() > 1e-4
    for _ in range(160):
        s = update(x, u, x, h, s)
    assert np.abs(s[0]).max() < 1e-9


def test_replayed_feedback_is_causal_and_matches_single_steps():
    agent = recipient().full_agent
    rng = np.random.default_rng(806)
    controls = rng.uniform(-1, 1, (2, 36, 4)).astype(np.float32)
    history = rng.uniform(-0.6, 1, (2, 36, 26)).astype(np.float32)
    h = rng.uniform(-1, 1, (2, 36, 48)).astype(np.float32)
    calc = live_offsets(agent, *map(torch.from_numpy, (history, controls, h))).numpy()
    for i in range(len(controls)):
        agent.reset_episode()
        for t in range(35):
            ref = local_offset(
                controls[i, t], history[i, t], h[i, t], agent.local_state(), agent.reference, agent.core.g
            )
            np.testing.assert_allclose(ref, calc[i, t], atol=2e-8, rtol=1e-6)
            agent._last_h_fast_np = h[i, t].copy()
            agent.on_step_feedback(history[i, t], controls[i, t], history[i, t + 1])
    history[:, 20:] = -history[:, 20:]
    moved = live_offsets(agent, *map(torch.from_numpy, (history, controls, h))).numpy()
    assert np.array_equal(calc[:, :20], moved[:, :20])
    assert not np.array_equal(calc[:, 20:], moved[:, 20:])


def test_imprinting_preserves_fast_path_and_recruits_only_public_inputs():
    suite = recipient()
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
    agent = recipient().unconstrained_agent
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


@torch.no_grad()
def test_conserved_cortical_command_and_spatial_retention_after_sleep():
    rng = np.random.default_rng(7789)
    p, t, h, theta, u, g = [
        torch.from_numpy(rng.uniform(-0.8, 0.8, (16, n)).astype(np.float32))
        for n in (10, 12, 1, 12, 4, 1)
    ]
    off, _ = modulate(p, t, h, torch.zeros_like(theta), u, g)
    assert torch.equal(u, off)
    on, _ = modulate(p, t, h, theta, u, g)
    assert torch.max(torch.abs(u - on)) < 0.60
    assert torch.equal(u[:, 3], on[:, 3])
    # The additive map has unit derivative with respect to the original cortex.
    changed, _ = modulate(p, t, h, theta, u + 0.125, g)
    torch.testing.assert_close(changed - on, torch.full_like(on, 0.125), atol=2e-7, rtol=0)
    agent = recipient().full_agent
    tape = np.load(CACHE / "shared" / "contact" / "04" / "sensory.npz", allow_pickle=False)
    obs = tape["obs"][0, 0].copy()
    agent.sleep_consolidate(theta[0].numpy())
    prev = agent.act(obs)
    agent.reset_episode()
    obs[26:] = 0.0
    other = agent.act(obs)
    assert np.max(np.abs(prev - other)) > 1e-7


@torch.no_grad()
def test_issued_commands_dream_and_shadow_equal_with_identical_inputs():
    # Exact at batch=1. A shadow never sees external loads or refreshed retinal frames.
    agent = recipient().full_agent
    winner = agent.core.genome.clone()
    for ix, calibrated in ((0,False),(4,False),(0,True),(4,True)):
        agent.core.genome.copy_(winner)
        agent.core.g = tuple(winner.numpy())
        if not calibrated:
            install(agent.core, ZERO)
        tape = np.load(CACHE / "shared" / "contact" / f"{ix:02d}" / "sensory.npz", allow_pickle=False)
        stream = tape["obs"][2]
        theta = tape["params"][2]
        par = torch.from_numpy(theta)

        def sensory(row):
            t = torch.from_numpy(row)
            return torch.cat((t[:26], agent.vision_encoder.encode_single(t[26:], t[22:26])))

        for empty in (False, True):
            history = stream.copy()
            if empty:
                history = history[:60]
                history[:, 10:22] = 0.0
                history[:, 26:] = history[:1, 26:]
            agent.sleep_consolidate(theta)
            shadow = EmptyHandController(agent, par, sensory(history[0]))
            dream = FeedbackRollout(agent, par)
            for j, row in enumerate(history):
                actual = agent.act(row)
                recomputed = dream.command(sensory(row))
                assert np.array_equal(actual, recomputed)
                assert all(
                    np.array_equal(x, y) for x, y in zip(agent.local_state(), dream.local, strict=True)
                )
                if empty:
                    assert np.array_equal(actual, shadow(row[:10]))
                elif not calibrated:
                    assert np.array_equal(actual, tape["actions"][2, j])
                if j + 1 < len(history):
                    agent.on_step_feedback(row, actual, history[j + 1])


@torch.no_grad()
def test_parallel_member_equations_match_five_native_recurrent_modules():
    suite = recipient()
    tape = safe(CACHE / "shared/contacts.pt")
    x, u = tape["x"][:3, 0], tape["u"][:3, 0]
    c = suite.ctx_encoder(x, u)
    model = suite.world_model
    recurrence = model.start(c, x[:, 0])
    h = torch.zeros((M, len(x), D_H))
    series = []
    for frame, cmd in zip(x[:, :-1].unbind(1), u[:, :-1].unbind(1), strict=True):
        z, p, w, h = recurrence.tick(frame.expand(M, -1, -1), cmd.expand(M, -1, -1), h)
        series.append(torch.cat([z, p, w], -1))
    fused = torch.stack(series, 2)
    for i, member in enumerate(model.heads):
        y = member(c, x, u) * member.sigma + member.mu
        ref = torch.cat(pack_prediction(y, x[:, 0:1]), -1)
        torch.testing.assert_close(fused[i], ref, rtol=3e-5, atol=2e-6)


@torch.no_grad()
def test_early_impulse_and_speed_loss_increase_uniform_overload_cost():
    x = torch.zeros((4, 42))
    cmd = torch.zeros((4, 4))
    x[:, 7] = -.45
    y = x.clone()
    y[0, 7] = .42
    y[0, 21] = .251
    y[1, 7] = .45
    cmd[2, 2] = -.3
    coeff = torch.tensor([1.,1.,1.,0.,0.,0.])
    response = shock(x, cmd, y, coeff)
    torch.testing.assert_close(response[:,2], torch.tensor([.87,.9,.3,0.]))
    assert response[1,11] == 0 and response[1,2] > .89
    assert response[2,8] > 0 and response[3,8] == 0
    law = recipient().prior_closed.risk_law
    assert torch.isfinite(law).all() and (law[-1] >= 0).all()
    # Fit intercept-free hazard on the two separate windows, test all slopes.
    values = torch.zeros(D_SUMMARY-2, D_SUMMARY)
    values[:, 2:] = 8 * torch.eye(D_SUMMARY-2)
    cue = torch.tensor([0., .7, 0., .7])
    small = score_summary(values*.08, cue, law)[1]
    total = score_summary(values, cue, law)[1]
    assert (total >= small).all() and (small >= 0).all()
    kinetics, compression = hazard_parts(values, law)
    assert (kinetics.sum(0) > 0).all() and compression.sum() > 0
    torch.testing.assert_close(total,(kinetics+compression).sum(-1))
    assert torch.equal(total,score_summary(values, cue*0, law)[1])


def test_c10_low_skin_stiff_stop_shield_and_unloaded_motion():
    from native_embodied_brain_v4.phase7d4.v4_7d4_brain_agent import efference
    pre, u, post, h = vectors()
    post.fill(0.)
    pre[21] = .235
    post[21] = .251
    pre[5], post[5] = -.45, .42
    bank = np.zeros((4,3,4),np.float32)
    bank[3] = 1.
    u.fill(0.)
    s = fast_zero()
    s[4][:] = [3., -4.]
    s[2][0] = .19
    u[0] = .19
    vhat, j = efference(pre,u,post,s[2],s[4],bank)
    np.testing.assert_allclose([vhat[0], j[0]], [-.45,.87],atol=1e-6)
    def respond(y, on):
        return local_response(pre,u,y,h,s,bank,1.,.88,1.,impulse_on=on)
    shielded, cut = respond(post,1.), respond(post,0.)
    assert np.array_equal(shielded[4],s[4]) and np.array_equal(shielded[2],s[2])
    assert not np.array_equal(cut[2],shielded[2]) and not np.array_equal(cut[4],shielded[4])
    assert shielded[7][0] > cut[7][0] and shielded[-1][0] < 0 and cut[-1][0] == 0
    drive = u.copy()
    drive[0] -= .025
    assert local_offset(drive,post,h,shielded,1.)[0] > 0.
    assert local_offset(drive,post,h,cut,1.)[0] == 0.
    free = respond(pre,1.)
    assert not np.count_nonzero(free[-1]) and not np.count_nonzero(local_offset(drive,pre,h,free,1.))


def test_directional_event_refractory_and_light_touch():
    from native_embodied_brain_v4.phase7d4.v4_7d4_brain_agent import event_latch
    g = torch.from_numpy(DEFAULT.copy())
    x, m = torch.zeros(22), torch.zeros(16)
    x[5], x[10] = .7, .12
    for _ in range(120):
        m = event_latch(x,m,g)
    assert not m.any()
    x[10] = .95
    strong = event_latch(x,m,g)
    assert .33 < strong[4] < .99 and not strong[5:8].any()
    y = x.clone()
    y[5], y[6], y[10], y[13] = .0,-.75,0.,.9
    other = event_latch(y,m,g)
    assert other[5] > .33 and other[4] == 0.
    h = strong
    for _ in range(120):
        h = event_latch(x,h,g)
    assert torch.equal(strong,h) and (h < .99).all()


@torch.no_grad()
def test_identical_objective_for_reordered_duplicate_candidates():
    s = recipient()
    a = s.full_agent
    p = DreamPlanner(a.vision_encoder, s.ctx_encoder, s.world_model, s.prior_closed, s.prior_open, genes=a.core.g)
    tape = safe(CACHE / "shared/contacts.pt")
    x, u = tape["x"][4, 0], tape["u"][4, 0]
    ctx = s.ctx_encoder(x, u)[None]
    brain = s.world_model.start(ctx, x[:1])
    prior = s.prior_closed(ctx)[0]
    params = torch.stack((prior, prior + 0.012, prior - 0.07, prior))
    values = p.candidate_scores(params, prior, brain, x[0], a, True)
    reverse = p.candidate_scores(params.flip(0), prior, brain, x[0], a, True).flip(0)
    assert torch.equal(values[0], values[-1]) and torch.equal(values, reverse)
    torch.testing.assert_close(
        values[:, -2],
        values[:, 1] - p.beta * values[:, 2] - p.risk_gain * values[:, 3] - p.trust * values[:, 4],
    )
    assert values[0, 4] == 0 and values[1, 4] > 0 and torch.min(values[:, 2]) > 0
    forecast = simulated_forecast(brain, x[0], params, a, steps=8)
    assert forecast.shape == (5, 4, 8, 42 + 2 * D_IMPACT + 4)
    assert torch.count_nonzero(forecast[:, 1, 0, -4:] - forecast[:, 0, 0, -4:]) > 0


def test_open_loop_shadow_is_first_half_of_true_spline():
    knots = torch.linspace(-0.99, 0.91, 48).view(-1, 12)
    via_model = spline_tensor(knots, 120).numpy()
    for j, t in enumerate(knots):
        policy = make_open_loop_spline_policy(t.numpy(), horizon=120)
        actual = np.stack([policy(None) for _ in range(120)])
        assert np.array_equal(via_model[j], actual)



def test_anticipation_reverses_momentum_with_shift_and_no_free_drag():
    # A fast approach below the tonic static threshold. It is the positive load
    # derivative that makes this an imminent contact. Neither an actuator ID nor
    # a future sample is present in the online call.
    for sign in (-1, 1):
        for neutral in (-.37, .13):
            x, _, y, features = vectors()
            y.fill(0.)
            x[5] = y[5] = sign * .98
            y[10] = .255
            state = fast_zero()
            state[2][0] = neutral
            cmd = np.array([neutral + .023 * sign, .0, .0, .0], np.float32)
            sensor = update(x, cmd, y, features, state)
            # Retain the same local estimate on the two counterfactual paths.
            cmd[0] = sensor[2][0] + .023 * sign
            active = local_offset(cmd, y, features, sensor, 1.)
            passive = local_offset(cmd, y, features, sensor, 1., prebrake=0.)
            assert (cmd[0]+active[0]-sensor[2][0])*sign < 0.
            assert (cmd[0]+passive[0]-sensor[2][0])*sign > 0.
            assert abs(active[0]) <= .023 + DEFAULT[12]
            assert not np.count_nonzero(active[1:])
            released = update(y, cmd, x, features, sensor)
            assert not np.count_nonzero(released[-1])
            assert not np.count_nonzero(local_offset(cmd, x, features, released, 1.))
            assert not np.count_nonzero(sensor[7])  # no loss of speed, no caution injection


def test_impact_teaching_keeps_three_taps_and_changes_no_cruise_weights():
    x, cmd, y, h = vectors()
    x[6] = .9
    cmd.fill(0.)
    initial = fast_zero()
    initial[6][:, 1] = [.8, .6, -.2]
    with_past = update(x, cmd, y, h, initial)
    alone = update(x, cmd, y, h, fast_zero())
    np.testing.assert_allclose(with_past[6][:, 1], [.9, .8, .6], atol=1e-7)
    assert with_past[7][1] > alone[7][1] > 0.
    # Same constitutive fast rule. Only local caution sees the pre-impact record.
    for i in range(6):
        assert np.array_equal(with_past[i], alone[i])
    before = y.copy()
    free = np.zeros_like(y)
    before[6] = free[6] = .47
    free[11] = .29
    learned = update(before, cmd, free, h, with_past)
    normal = update(before, cmd, free, h, fast_zero())
    assert learned[-1][1] > normal[-1][1]
    assert 0 < learned[7][1] < with_past[7][1]


@torch.inference_mode()
def test_release_latch_nonleaky_and_tactile_cut():
    from native_embodied_brain_v4.phase7d4.v4_7d4_brain_agent import event_latch
    g = torch.from_numpy(DEFAULT.copy())
    trial = torch.zeros(22)
    high = trial.clone()
    high[5] = .8
    high[10] = .95
    state = event_latch(high, torch.zeros(16), g)
    assert 0.5 < state[4] < .99 and state[8] == 0 and state[12] > .5
    released = event_latch(trial, state, g)
    assert .33 < released[8] < .99
    h = released
    for _ in range(120):
        h = event_latch(trial, h, g)
    assert torch.equal(h, released)
    suite = recipient()
    core = suite.full_agent.core
    x = torch.zeros(42)
    x[:22] = high
    intact = core.slow_state(x, torch.zeros(48))
    assert torch.count_nonzero(intact[32:]) and not torch.count_nonzero(
        suite.flat_agent.core.slow_state(x, torch.zeros(48)))
    core.tactile_path.zero_()
    assert not torch.count_nonzero(core.slow_state(x, torch.zeros(48))[32:])


def test_noncompensatory_risk_screen_in_both_windows():
    g = torch.from_numpy(DEFAULT.copy())
    rows = torch.zeros(5, 7)
    rows[:, 5:7] = .1
    rows[1:, 0] = 1e8
    rows[1, 5] = .135  # high relative early harm even below absolute threshold
    rows[2, 6] = .17   # high relative late harm
    rows[3, 5] = .75
    rows[4, 6] = .86
    score, admitted = safety_filter(rows, rows[0], g)
    assert admitted.tolist() == [True, False, False, False, False]
    assert torch.all(score[1:] < score[0])
    # Even if every action is excluded, compare risk alone (never progress).
    ranked, ok = safety_filter(rows[3:], rows[3], g)
    assert not ok.any() and ranked[0] > ranked[1]
    rows[3:, 0] = torch.tensor([-1e8, 1e12])
    assert torch.equal(ranked, safety_filter(rows[3:], rows[3], g)[0])


def test_braking_separate_from_static_unloading_and_hold():
    x, cmd, y, h = vectors()
    x[5] = .8
    y[5] = .61
    learned = update(x, cmd, y, h, fast_zero())
    w = local_offset(cmd, y, h, learned, 1., prebrake=0.)
    with_both = local_offset(cmd, y, h, learned, 1.)
    assert with_both[0] < w[0] < 0. and w[3] == with_both[3]
    assert not np.count_nonzero(local_offset(cmd, y, h, update(x, cmd, y, h, fast_zero(),lr=0.),1.))


@torch.no_grad()
def test_persistent_compression_and_withheld_contact_reconstruction():
    import json
    from native_embodied_brain_v4.phase7d4.interoception import rank_auc, public_returns
    from native_embodied_brain_v4.phase7d4.collect import RESULTS
    # Same low speed, same translation. Increasing stall effort increases
    # the paired compression coordinate even at fixed wrist evidence.
    obs = torch.zeros(3,42)
    obs[:,21] = .64
    motor = torch.zeros(3,4)
    motor[1:,0] = .8
    nxt = obs.clone()
    nxt[2,0] = .08
    coeff = torch.tensor([1.,1.,1.,0.,0.,0.])
    s = shock(obs,motor,nxt,coeff)
    assert s[1,13] > s[2,13] > s[0,13]
    grid = torch.linspace(0.,2.,32)[:,None]
    dose = torch.zeros(32,D_SUMMARY)
    dose[:,2+12:2+14] = grid
    dose[:,2+D_IMPACT+12:2+D_IMPACT+14] = grid
    law = recipient().prior_closed.risk_law
    fast, slow = hazard_parts(dose,law)
    assert (slow.diff(dim=0) >= 0).all() and slow[-1].sum() > slow[0].sum()
    assert (fast[0] == fast[-1]).all()
    report = json.loads((RESULTS/"dream_development.json").read_text())
    ys = public_returns(CACHE,range(34,40))
    assert len(ys)==198 and np.array_equal(ys,report["data"]["public"])
    for k in ("measured","closed_dream","given_actions"):
        value = rank_auc(ys < -1.,report["data"][k])
        assert value == report["conditional"]["all"][k]["severe_auc"] > .5


def test_signed_normal_impulse_never_activates_on_free_acceleration():
    from native_embodied_brain_v4.phase7d4.v4_7d4_brain_agent import efference
    from native_embodied_brain_v4.phase7d4.sensory import dynamic_coeff
    bank = recipient().full_agent.core.response
    for sign in (-1,1):
        for off in (0., .315):
            x,cmd,y,h = vectors()
            cmd[:] = 0.
            cmd[0] = off + .13*sign
            x[5] = .21*sign
            y.fill(0.)
            state = fast_zero()
            state[2][0] = off
            state[4][:] = [4.,-2.]
            coeff=dynamic_coeff(torch.from_numpy(state[4]),bank).numpy()
            y[5] = x[5] + (.13*sign - coeff[3]*x[5])/coeff[0]
            forecast,impulse=efference(x,cmd,y,state[2],state[4],bank.numpy())
            assert abs(forecast[0]-y[5]) < 1e-5 and impulse.max() < 1e-5
            live=local_response(x,cmd,y,h,state,bank.numpy(),1.,.88,1.)
            assert not np.count_nonzero(live[-1])

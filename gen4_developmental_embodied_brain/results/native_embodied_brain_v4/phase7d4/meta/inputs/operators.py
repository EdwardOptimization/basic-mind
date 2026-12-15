# Extracted by meta_export.public_code, with no simulator imports.
from __future__ import annotations
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from genome import DEFAULT
G = tuple(DEFAULT)
CELLS, ACT_DIM, FAST_CHAIN, SLOW_CHAIN = 3, 4, 36, 16
M, D_H, D_IMPACT, D_SUMMARY = 5, 96, 16, 34

def limbs(xs, op=np):
    return op.concatenate((xs[..., :3], 0.5 * (xs[..., 3:4] + xs[..., 4:5])), -1)

def fast_zero(batch=()):
    return tuple(np.zeros(batch + dims, np.float32) for dims in
                 ((4, 48), (4,), (4,), (48,), (2,), (4,), (3, 4), (4,), (4,), (4,)))

def incidence(vhat, measured, op=np):
    return op.clip(op.sign(vhat) * (vhat - measured), 0., 2.)

def efference(before, cmd, after, hold, evidence, bank, reference=1., op=np):
    """Prior responsibilities only. The observed deceleration cannot explain itself away."""
    prob = op.exp(evidence)
    r = (prob / (6. + prob.sum(-1)[..., None]))[..., None]
    null = 1. - r.sum(-2)
    drag = (r * bank[2, :2]).sum(-2) + null * bank[2, -1]
    mass = (r * bank[3, :2]).sum(-2) + null * bank[3, -1]
    v = limbs(before[..., 5:], op)
    vhat = v + (cmd - reference * (hold + drag * v)) / op.clip(mass, .1, 8.)
    return vhat, incidence(vhat, limbs(after[..., 5:], op), op)

def equilibrium(before, cmd, after, travel, gate, hold, evidence, bank, g=G, op=np, shield=0.):
    """Measured command response, two learned inverse maps and the force-drive null."""
    q = limbs(before, op)
    v = limbs(before[..., 5:], op)
    dv = limbs(after[..., 5:], op) - v
    slope, zero, drag, inertia = bank[:, :2]
    model = slope * q[..., None, :] + zero
    inferred = cmd[..., None, :] - drag * v[..., None, :] - inertia * dv[..., None, :]
    error = inferred - model
    free = (1.0 - gate) * (1.0 - shield)
    fit = (error[..., :3] ** 2).sum(-1)
    motion = op.clip(18.0 * op.abs(dv[..., :3]).sum(-1)[..., None], 0.01, 1.0)
    odds = 5.5 - op.clip(
        3300.0 * fit / (1.0 + 12.0 * (dv[..., :3] ** 2 + 0.5 * v[..., :3] ** 2).sum(-1)[..., None]), 0., 10.)
    evidence = op.clip(evidence + motion * free * odds / (1.0 + (evidence / 5.0) ** 6), -16.0, 16.0)
    prob = op.exp(evidence)
    responsibility = (prob / (6.0 + prob.sum(-1)[..., None]))[..., None]
    spring = (slope * responsibility).sum(-2)
    prediction = (responsibility * (model + 0.05 * op.clip(error, -0.045, 0.045))).sum(-2)
    innovation = prediction - hold
    shock = op.clip(g[3] * op.abs(innovation), 0., 12.) ** 4
    rate = (g[2] + shock) / (1.0 + shock)
    new_hold = hold + free * rate * innovation + spring * travel
    viscous = (responsibility * drag).sum(-2) * (v + dv)
    return op.clip(new_hold, -1.6, 1.6), evidence, viscous

def momentum_response(before, after, peak, rise, trail, caution, phase, vhat, impulse, g, op=np):
    """Physical and cutaneous credit paths. Persist *direction* briefly after a stop."""
    v = limbs(before[..., 5:], op)
    speed = limbs(after[..., 5:], op)
    recent = op.concatenate((v[..., None, :], trail[..., :2, :]), -2)
    credit = op.abs(3. * v + 2. * trail[..., 0, :] + trail[..., 1, :]) / 6.
    loss = op.clip(op.abs(v) - op.abs(speed), 0., 2.)
    skin = op.clip(peak + 1.5 * rise - g[6], 0., 1.) * loss
    kin = op.clip((impulse - g[15]) * 2.6, 0., 1.)
    shock = kin + (1. - kin) * skin
    learned = op.clip(g[14] * caution + g[13] * shock * (credit + .25 * impulse), 0., 1.)
    phase = kin * op.sign(vhat) + (1. - kin) * phase * .58
    # Wrist and pads measure signed reaction plus inertial load. The last axis
    # (finger synergy) retains the static release law for finely controlled grasps.
    normal = 0.5 * (after[..., 12:15] + after[..., 15:18])
    opposing = op.clip(normal * op.sign(speed[..., :3]) - .075, 0., 1.)
    vicinity = op.clip(2.3 * (peak - g[6]) + g[7] * op.clip(rise - .045, 0., 1.), 0., 1.)
    near = op.clip(vicinity + g[8] * opposing, 0., 1.)
    coupled = op.abs(speed[..., :3]) * (1. + g[10] * near)
    excess = op.clip(coupled - g[9] * (1. - .35 * learned[..., :3]), 0., 2.)
    pulse = near * op.clip(excess * (g[11] + learned[..., :3]), 0., 1.)
    swept = phase[..., :3]
    closing = op.clip(op.sign(swept) * vhat[..., :3] - .42 * g[9], 0., 2.)
    active = swept * op.clip((1.9 * closing + .45 * learned[..., :3]) * g[11], 0., 1.)
    both = active + (1. - op.abs(active)) * pulse * op.sign(speed[..., :3])
    return recent, learned, phase, op.concatenate((both, 0. * peak), -1)

def local_response(before, cmd, after, features, state, bank, rate, decay, reference, g=G, op=np, impulse_on=1.):
    weight, brake, hold, trace, evidence, _, trail, caution, phase, _ = state
    travel = limbs(after, op) - limbs(before, op)
    loads = op.concatenate((after[..., 10:12], after[..., 21:22]), -1)
    rise = op.clip(op.amax(loads - op.concatenate((before[..., 10:12], before[..., 21:22]), -1), -1)[..., None], 0., 2.)
    peak = op.amax(loads, -1)[..., None]
    gate = op.clip((peak - .30) * 3.1, 0., 1.)
    keep = op.clip((peak - .26) * 3.5, 0., 1.)
    pressure = op.tanh(3.1 * op.clip(peak - .47, 0., 2.) + 2.1 * rise) * keep
    vhat, impulse = efference(before, cmd, after, hold, evidence, bank, reference, op)
    impulse = impulse_on * impulse
    settled = op.clip(op.abs(evidence).sum(-1)[..., None] / 5., 0., 1.)
    rebound = op.clip(-10. * vhat * limbs(after[..., 5:], op), 0., 1.)
    mismatch = impulse[..., :3] * op.maximum(settled, rebound[..., :3])
    shield = op.clip((op.amax(mismatch, -1)[..., None] - g[15]) * 3.5, 0., 1.)
    est, scores, viscous = equilibrium(before, cmd, after, travel, gate, hold, evidence, bank, g, op, shield)
    effort = cmd - reference * hold
    miss = op.clip(effort * (effort - 14. * travel), 0., 1e6)
    repel = rate * g[0] * pressure * effort * (miss / (.038 + miss))
    brake = keep * op.clip(.33 * brake + g[5] * repel, -.125, .125)
    activation = op.tanh(features)
    pre = activation - activation.mean(-1)[..., None]
    trace = g[4] * trace + (1. - g[4]) * pre
    pred = (weight * trace[..., None, :]).sum(-1)
    gain = .11 / (2. + (trace**2).sum(-1)[..., None])
    step = (decay + g[1] - .88)[..., None] * weight + (gain * (repel - pred))[..., None] * trace[..., None, :]
    step = op.clip(step, -.010, .010)
    w = step - step.mean(-1)[..., None]
    memory, taught, phase, pulse = momentum_response(
        before, after, peak, rise, trail, caution, phase, vhat, impulse, g, op)
    return w, brake, est, trace, scores, viscous, memory, taught, phase, rate * pulse

def local_offset(u, pt, features, state, reference, g=G, prebrake=1., op=np):
    """Static unloading then active antagonism about the learned neutral point."""
    weight, brake, hold, _, _, viscous, _, _, _, pulse = state
    effort = u - reference * hold
    drive = effort - reference * viscous
    room = op.clip((op.sign(effort) * drive - .012) / (.025 + op.abs(effort)), 0., 1.)
    live = op.clip((op.amax(op.concatenate((pt[..., 10:12], pt[..., 21:22]), -1), -1)[..., None] - .26) * 3.5, 0., 1.)
    correction = brake + .17 * (weight * op.tanh(features)[..., None, :]).sum(-1)
    amount = op.minimum(op.clip(correction * op.sign(effort), 0., 1.), .40 * op.abs(effort))
    static = -live * room * amount * op.sign(effort)
    velocity = limbs(pt[..., 5:], op)
    toward = op.sign(pulse)
    against = op.clip(toward * (effort + static) + g[12] * op.clip(toward * velocity, 0., 1.), 0., 2.)
    return static - prebrake * pulse * against

def event_latch(pt, memory, g):
    """Directional compression, release and moving contact. Idle frames do not accumulate."""
    last, peak, release, strike = memory.chunk(4, -1)
    vx, vy, vz = pt[..., 5:8].split(1, -1)
    tip, pad = pt[..., 10:12].split(1, -1)
    sx, sy, sz = (pt[..., 12:15] - pt[..., 15:18]).abs().split(1, -1)
    load = (pt[..., 21:22] - g[..., 16:17]).relu()
    tangential = (vx.relu() + 2. * vy.relu()).clamp_max(1.) * (tip + pad + sy + .65 * sx + load)
    orthogonal = ((-vy).relu() + (-vz).relu()).clamp_max(1.) * (sy + sz + load)
    pull = (-vx).relu().clamp_max(1.) * (.5 * sx + pad + load)
    grasp = torch.minimum(tip, pad) + .18 * (sy + sz)
    salience = torch.cat((tangential, orthogonal, pull, grasp), -1)
    aff = 1. - torch.exp(-g[..., 17:18] * (salience - g[..., 21:22]).relu())
    drop = (g[..., 18:19] * (last - aff)).clamp(0., 1.)
    onset = torch.tanh(g[..., 19:20] * (aff - last).relu())
    speed = pt[..., 5:8].abs().amax(-1, keepdim=True).clamp_max(1.)
    # Compare with the previous maximum. Repeated identical stimulation adds no mass.
    release = release + (1. - release) * (1. - 3. * release).relu() * (drop * peak - release).relu()
    strike = strike + (1. - strike) * (1. - 3. * strike).relu() * (onset * speed - strike).relu()
    peak = peak + (1. - peak) * (1. - 3. * peak).relu() * (aff - peak).relu()
    return torch.cat((aff, peak, release, strike), -1)

def modulate(prop, tactile, latch, theta, cortical, guard):
    """12 learned contact coordinates. No theta-dependent replacement of the cortical action."""
    # Between approach and follow-through, the phase variable integrates sensed reaction.
    signal = tactile[..., 11:12] + 0.33 * tactile[..., :2].sum(-1, keepdim=True)
    activation = torch.sigmoid(12.0 * (signal - 0.41 + 0.2 * theta[..., 10:11]))
    uptake = (0.019 + 0.010 * theta[..., 9:10]) * (0.65 + activation)
    memory = torch.clamp(latch + uptake, 0.0, 1.0)
    mix = torch.sigmoid(24.0 * (memory - 0.55))
    lean = torch.lerp(theta[..., :3], theta[..., 3:6], mix)
    touch = tactile[..., 2:4] + tactile[..., 5:7]
    xy = 0.42 * lean[..., :2] - 0.18 * theta[..., 6:8] * touch
    drift = torch.cat((xy, 0.095 * lean[..., 2:3]), -1)
    delta = drift - 0.20 * theta[..., 8:9] * prop[..., 5:8]
    resistance = (0.55 + 0.45 * guard) * (1.0 - 0.24 * theta[..., 11:12] * signal)
    extra = torch.cat((0.48 * torch.tanh(delta / 0.48) * resistance, torch.zeros_like(signal)), -1)
    return cortical + extra, memory

def free_coeff(preload, table):
    # Continuous interpolation of measured no-load responsiveness. No intent input.
    distance = (preload - table[:, 0]).square()
    return (-distance * 32000.).softmax(-1) @ table[:, 1:]

def dynamic_coeff(belief, bank):
    prob = belief.exp()
    resp = (prob / (6. + prob.sum(-1, keepdim=True))).unsqueeze(-1)
    null = 1. - resp.sum(-2)
    mass = (resp * bank[3, :2, :3]).sum(-2) + null * bank[3,-1,:3]
    drag = (resp * bank[2, :2, :3]).sum(-2) + null * bank[2,-1,:3]
    return torch.cat((mass, drag), -1)

def simultaneous(values):
    # Top-two coincidence without sorting ties. No axis is privileged.
    a, b, c = values.unbind(-1)
    return torch.maximum(torch.maximum(a*b, b*c), c*a).clamp_min(0.).sqrt()

def dose_profile(window):
    # Non-overlapping windows. Static loading is time-integrated, not one extreme sample.
    return torch.cat((window[..., :-2].amax(-2), window[..., -2:].mean(-2)), -1)

def shock(previous, command, nxt, coefficients, neutral=0.):
    """One observation per control cycle. A second impulse channel covers compound impacts.

    No inner-step maxima are provided. All components are magnitudes. Crossing through
    zero adds to the residual even when the kinetic energies are equal. The final
    channels admit pressurization at vanishing velocity without a collision signature.
    """
    a, b = load_triplet(previous), load_triplet(nxt)
    peak = b.amax(-1)
    rise = (b - a).amax(-1).relu()
    m, drag = coefficients.chunk(2, -1)
    v, measured = previous[..., 5:8], nxt[..., 5:8]
    effort = command[..., :3] - neutral
    expected = v + (effort - drag * v) / m.clamp_min(.1)
    kin = incidence(expected, measured, torch)
    J = kin * m
    recoil = (-expected.sign() * measured).relu()
    approach = (v * expected.sign()).relu()
    closing = J * (.5 * approach + .5 * expected.abs())
    travel = (nxt[..., :3] - previous[..., :3]).abs()
    stall = effort.abs() / (1. + (180. * travel).square())
    work = stall.amax(-1)
    wrist = .5 * (a[..., 2] + b[..., 2])
    # Two persistent adjacent wrist samples. Stall lifts the pressure dose
    # continuously even in motion with sparse finger contact. Both derivatives
    # are nonnegative, and prolonged work cannot substitute for a contact.
    drive = stall.mean(-1)
    compression = wrist.square() + wrist * (1. - wrist) * (drive / (1. + drive))
    torsion = (nxt[..., 18:21] - previous[..., 18:21]).abs()
    torsion = (torsion.sum(-1) - torsion.amax(-1) - torsion.amin(-1)).relu()
    return torch.stack((peak, rise, kin.amax(-1), J.amax(-1), approach.amax(-1),
                        closing.amax(-1), simultaneous(J * recoil).sqrt(), simultaneous(J),
                        work, peak * work, simultaneous(stall),
                        (J * (v.abs() - measured.abs()).relu()).amax(-1),
                        wrist, compression, stall.mean(-1), 16. * torsion), -1)

def load_triplet(x):
    return torch.cat([x[..., 10:12], x[..., 21:22]], -1)

def motion_projection(states, cue):
    """Target-axis sustained travel from the public sensory goal, as in the original planner."""
    weights = (cue[..., [2, 1]] / 0.7).clamp(0, 1)
    xy = (-states[..., [0, 2]]).clamp(0, 1.2)
    return (xy * weights.unsqueeze(-2)).sum(-1)

def summary_features(states, impulse, cue):
    """Disjoint onset and post-onset maxima retain a rebound after an early grasp."""
    dist = motion_projection(states, cue)
    return torch.cat((dist[..., -6:].mean(-1, keepdim=True), dist.amax(-1, keepdim=True),
                      dose_profile(impulse[..., :8, :]), dose_profile(impulse[..., 8:, :])), -1)

def progress_score(y, cue):
    return (1. + .55 * (cue[..., 1] / .7).clamp(0., 1.)) * (3.5 * y[..., 0] + .8 * y[..., 1])

def hazard_parts(y, law):
    """Two additive nonnegative hazards. All slopes fitted from the public loss residual."""
    dose = y[..., 2:].unflatten(-1, (2, D_IMPACT)).clamp_min(0.)
    knots, scale, slope = law.unbind(0)
    parts = ((dose.unsqueeze(-1) - knots) * scale).clamp(0., 1.) * slope
    terms = parts.sum(-1)
    # Mechanical arrest and quasi-static loading can coexist, neither gates the other.
    # Fast transients include wrist torque rate. Tonic pressure has a
    # two-sample coincidence with stall work, not just a maximum of thrust.
    return (terms[..., :8].sum(-1) + terms[..., 11] + terms[..., 15],
            terms[..., 8:11].sum(-1) + terms[..., 12:15].sum(-1))

def score_summary(y, cue, law):
    impulse, pressure = hazard_parts(y, law)
    return progress_score(y, cue), (impulse + pressure).sum(-1)

def response_input(x, u):
    # Mix the two available units to condition a recurrent response rather than
    # provide any oracle actuator type. The closed loop supplies v on the next beat.
    return torch.cat((u[..., :3] + 0.30 * x[..., 5:8], u[..., 3:4]), -1) * 3.0

def pack_prediction(y, x0):
    pose = y[..., :10].clamp(-4, 4)
    pads = y[..., 10:12].clamp(0, 1)
    touch = y[..., 12:21].clamp(-1, 1)
    wrist = y[..., 21:22].clamp(0, 1)
    latent = (x0[..., 26:] + y[..., 22:38]).clamp(-1, 1)
    state = torch.cat((pose, pads, touch, wrist, x0[..., 22:26].expand_as(y[..., 22:26]), latent), -1)
    return state, *y[..., 38:].clamp_min(0).chunk(2, -1)

def drive_basis(ctx, start, actions, velocities, response):
    """Summarize the *executed* control history, including the first unfiltered impulse.

    Responses are estimated from the same demonstrations as the local impedance path.
    A force transient and a long-horizon forecast can thus use different time scales.
    """
    avg = start[..., 22:26] @ response
    force = actions[..., :3] + velocities * avg.unsqueeze(-2)
    pushes = torch.stack([a.mean(-2) for a in force.chunk(6, -2)], -2)
    onset = actions[..., 0, :3]
    mean = force.mean(-2)
    frame = torch.cat((onset, pushes[..., 0, :], pushes[..., 1, :], mean), -1)
    # Early, uncompensated position increments in the first trial carry contact
    # history that would be indistinguishable after saturating each frame.
    anchor = ctx[..., 11:14]
    phase = pushes[..., [0, 1, 2], :]
    events = (phase[..., None, :] * anchor[..., None, :, None]).flatten(-3)
    # Bilinear context interaction at the motor level. No offset or latch targets.
    memory = torch.cat((ctx[..., 5:8], ctx[..., 8:11], ctx[..., 14:16], ctx[..., 18:20]), -1)
    modulation = (
        (0.4 * frame[..., None, :3] + 0.6 * frame[..., None, 3:6]) * memory[..., :, None]
    ).flatten(-2)
    # Time-local variation lost by averaging the opposing parts of a
    # motor burst. Use the same six temporal blocks on every body.
    blur = torch.stack([a.std(-2, unbiased=False) for a in force.chunk(6, -2)], -2)
    change = (velocities[..., 1:, :] - velocities[..., :-1, :]).abs()
    arrest = torch.stack([a.amax(-2) for a in change.chunk(6, -2)], -2)
    # Mirror-invariant coincidence of past transverse displacement and actual drive.
    # Average over contacts so that neither a one-frame slip nor one pixel dominates.
    axes = torch.tanh(10 * pushes[..., 0, :2]) * ctx[..., 5:7]
    late = torch.tanh(10 * pushes[..., 1, :2]) * ctx[..., 8:10]
    coupling = torch.cat((axes, axes[..., :1] * axes[..., 1:], late, late[..., :1] * late[..., 1:]), -1)
    return torch.cat(
        (
            ctx,
            2 * coupling,
            2 * onset,
            3 * pushes.flatten(-2),
            3 * mean,
            4 * modulation,
            2 * events,
            blur.flatten(-2), arrest.flatten(-2),
            actions[..., :7, :3].mean(-2),
        ),
        -1,
    )

def profile(signals, cue):
    """Preserve single-beat risks even when different models put the spike a tick apart."""
    state = signals[..., :42]
    cost = signals[..., 42:42+D_IMPACT]
    running = signals[..., 42+D_IMPACT:42+2*D_IMPACT]
    y = summary_features(state, cost, cue)
    maxima = torch.stack((running[..., 7, :-2], running[..., -1, :-2]), -2)
    dose = y[..., 2:].unflatten(-1, (2, D_IMPACT))
    dose[..., :-2] = torch.maximum(dose[..., :-2], maxima)
    return y

class Guard:
    def forward(self, f_wrist_norm: torch.Tensor, f_tip_norm: torch.Tensor) -> torch.Tensor:
        kw = F.softplus(self.k_wrist_raw)
        kt = F.softplus(self.k_tip_raw)
        return torch.exp(-kw * F.relu(f_wrist_norm - 0.18) - kt * F.relu(f_tip_norm - 0.25))

class LearnedGate:
    def forward(self, tact: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc2(F.silu(self.fc1(tact)))).squeeze(-1)

class Core:
    def fast_state(self, x, h):
        # Integrate the first few retinal fixes before self-occlusion during finger closure.
        sight = self.aim(x[..., 22:])
        confidence = h[..., 2:3]
        uptake = 0.36 * (1.0 - confidence)
        aim = h[..., :2] + uptake * sight
        # A distributed delay line of fast leaky units driven by tonic input and pressure.
        muscle = torch.cat((x[..., 2:5], x[..., 7:12], x[..., 21:22]), -1)
        drive = x[..., 22:26].square().sum(-1, keepdim=True) + 0.06 * x[..., 10:12].sum(-1, keepdim=True)
        signal = torch.cat((drive, h[..., 3 : 2 + FAST_CHAIN], torch.tanh(muscle)), -1)
        updated = torch.lerp(h[..., 3:], signal, 0.47)
        return torch.cat((aim, confidence + uptake, updated), -1)
    def recur(self, x, h, g):
        # Separate delayed afference from the instant tactile inputs to the spinal pathway.
        pt = torch.cat([x[..., :10], self.tactile_path * x[..., 10:22]], -1)
        impulses = torch.tanh(nn.functional.linear(pt, self.slow_input))
        pressure = pt[..., 10:12].sum(-1, keepdim=True)
        drive = x[..., 22:26].square().sum(-1, keepdim=True) + 0.15 * pressure
        target = torch.cat((drive, h[..., : SLOW_CHAIN - 1], impulses), -1)
        short = torch.lerp(h[..., :32], target[..., :32], self.slow_rate[:32])
        event = event_latch(pt, h[..., 32:], g)
        return self.slow_gate * torch.cat((short, event), -1)
    def event_readout(self, hs, g):
        return torch.cat((hs[..., :32], hs[..., 32:] * g[..., 20:21]), -1)
    def affinity(self, x):
        # All prototypes come from public afference during sleep. A familiar infant stimulus
        # suppresses residuals by exact radial cancellation. No task or layout identifier.
        cue = x[..., None, 22:26]
        old = torch.exp(-12.0 * (cue - self.anchors).square().sum(-1)).amax(-1, keepdim=True)
        field = (torch.tanh(x[..., None, :22]) - self.contact_centre).square().mean(-1)
        new = -48.0 * (cue - self.centres).square().sum(-1) - field
        return (1.0 - self.imprinted * old) * torch.softmax(new, -1)
    def infant(self, x, hf):
        # A damped positional input. Both the response gain and lag are sensory system IDs.
        aim = hf[..., :2]
        servo = aim / self.plant[0] + (self.plant[1] / 22.0) * (aim - x[..., :2]) - 0.10 * x[..., 5:7]
        command = torch.atanh(servo.clamp(-0.97, 0.97))
        return torch.cat((command, self.hand(hf[..., 3:])), -1)
    def spinal(self, tact, shift):
        wrist = tact[..., 11] + shift.squeeze(-1)
        tips = 0.5 * (tact[..., 0] + tact[..., 1])
        innate = self.spinal_guard(wrist, tips)
        blackbox = self.mlp_gate(tact)
        return self.use_innate_flag * innate + self.use_mlp_flag * blackbox
    def motor_guard(self, tact, shift):
        g = self.spinal(tact, shift).unsqueeze(-1)
        return 1.0 - torch.sigmoid(self.guard_axis_logits) * (0.72 * (1.0 - g))
    def motor_features(self, x, hf, hs):
        return torch.cat((hf[..., 3:], self.state_path * hs, torch.tanh(x[..., :22]), hf[..., :2]), -1)
    def read_motor(self, features, hs, affinity, base):
        drive = torch.stack((self.cell[0](features), self.cell[1](features), self.cell[2](features)), -2)
        specialists = drive + self.bridge(self.state_path * hs).unflatten(-1, (CELLS, ACT_DIM))
        residuals = specialists - self.recruit[:, None] * base.unsqueeze(-2)
        return base + (affinity.unsqueeze(-1) * residuals).sum(-2)
    def decision(self, x_in, tact, h_fast, h_slow, guard_shift, g):
        hf = self.fast_state(x_in, h_fast)
        slow = self.recur(x_in, h_slow, g)
        hs = self.event_readout(slow, g)
        base = self.infant(x_in, hf)
        features = self.motor_features(x_in, hf, hs)
        affinity = self.affinity(x_in)
        u = self.read_motor(features, hs, affinity, base)
        impedance = (affinity @ self.admittance) * x_in[..., 5:8]
        effect = torch.cat((impedance, torch.zeros_like(impedance[..., :1])), -1)
        return u, hf, slow, self.motor_guard(tact, guard_shift), self.predict(hf), effect
    def control_genes(self, x, h_fast, h_slow, latch, theta, genes):
        touch = x[..., 10:22]
        raw, hf, hs, g, pred, damping = self.decision(x, touch, h_fast, h_slow, torch.zeros_like(latch), genes)
        cortical = torch.tanh(raw) * g - damping
        guard = self.spinal(touch, 0.20 * theta[..., 11:12]).unsqueeze(-1)
        u, memory = modulate(x[..., :10], touch, latch, theta, cortical, guard)
        return u, hf, hs, memory, pred

class Recurrent:
    def tick(self, x, u, h):
        xg = torch.baddbmm(self.offset, response_input(x, u), self.wu)
        yg = torch.baddbmm(self.bias_h, h, self.wh)
        r, z, n = xg.chunk(3, -1)
        r0, z0, n0 = yg.chunk(3, -1)
        f = torch.tanh(n + torch.sigmoid(r + r0) * n0)
        hn = torch.lerp(f, h, torch.sigmoid(z + z0))
        y = torch.baddbmm(self.bias, hn, self.read) * self.scale + self.mu
        sensed, impulse, mx = pack_prediction(y, self.initial)
        return sensed, impulse, mx, hn

class Summary:
    @staticmethod
    def forecast_stats(signals, dynamics, cue):
        tick = profile(signals, cue)
        long = dynamics.outcome(signals)
        # The horizon head is trained on physical summaries, independent of the
        # scalar law. Blend at the sensor level, including after the eighth tick.
        return torch.lerp(tick, long, .75)

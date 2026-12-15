"""Observable trajectory transforms shared between dynamics fitting and dream search."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from .v4_7d4_brain_agent import incidence

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import (
    call_preserving_global_rng,
    init_module_local,
)


D_STATE, D_MOVEMENT = 42, 22
D_CONTEXT = 32
D_IMPACT = 16
D_SUMMARY = 2 + 2 * D_IMPACT
D_RISK = 2 * D_IMPACT
# Early transient, later contact. One basis of nonnegative ramps per dose axis.
KNOTS = 6
SHOCK_NAMES = ("pad_wrist", "rise", "impulse", "momentum", "approach",
               "incident_work", "coupled_reversal", "coincidence",
               "compression", "pressure_work", "cross_pressure", "slide_loss",
               "wrist_pair", "tonic_compression",
               "sustained_pressure", "sustained_torque_rise")


@torch.no_grad()
def observed(encoder, observations, commands):
    # Every 15 ms sample, including 0, 1 and 2. No temporal downsampling.
    t = torch.from_numpy(observations)
    intent = t[..., 22:26]
    vision = encoder.encode_features(t[..., 26:], intent)
    x = torch.cat((t[..., :26], vision), -1)
    return x, torch.from_numpy(commands)


def load_triplet(x):
    return torch.cat([x[..., 10:12], x[..., 21:22]], -1)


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


def contact_history(x, u, table):
    coeff = free_coeff(x[..., :1, 21:22], table)
    return shock(x[..., :-1, :], u[..., :-1, :], x[..., 1:, :], coeff)


class SensoryContext(nn.Module):
    """Lossless timing for the transient model. Pool only the past trial for mechanism context.

    No image colour, layout key or simulator attributes enter the signature. The separate
    visual path carries the spatial encoder's output during every closed-loop action.
    """

    def forward(self, x, u):
        t = x[..., 10:12]
        v = x[..., 5:8]
        p = x[..., :3]
        a = x[..., 0, 22:26]
        # Normalize short excursions relative to the longer excursion scale on the same axis.
        strain = torch.tanh(24 * p)
        features = torch.cat(
            [
                a,
                x[..., 0, 21:22] * 2,
                strain.mean(-2),
                strain[..., -12:, :].mean(-2),
                (p[..., 8:24, :].mean(-2) * 16.).clamp(-2., 2.),
                t.amax(-2),
                t.mean(-2) * 3,
                (x[..., 18:21].mean(-2) * 60).tanh(),
                v.abs().amax(-2),
                u[..., :3].mean(-2),
                (u[..., :3] * v).mean(-2),
                x[..., 21:22].amax(-2),
                (x[..., 21:22].mean(-2)),
            ],
            -1,
        )
        return features


def motion_projection(states, cue):
    """Target-axis sustained travel from the public sensory goal, as in the original planner."""
    weights = (cue[..., [2, 1]] / 0.7).clamp(0, 1)
    xy = (-states[..., [0, 2]]).clamp(0, 1.2)
    return (xy * weights.unsqueeze(-2)).sum(-1)


def dose_profile(window):
    # Non-overlapping windows. Static loading is time-integrated, not one extreme sample.
    return torch.cat((window[..., :-2].amax(-2), window[..., -2:].mean(-2)), -1)


def summary_features(states, impulse, cue):
    """Disjoint onset and post-onset maxima retain a rebound after an early grasp."""
    dist = motion_projection(states, cue)
    return torch.cat((dist[..., -6:].mean(-1, keepdim=True), dist.amax(-1, keepdim=True),
                      dose_profile(impulse[..., :8, :]), dose_profile(impulse[..., 8:, :])), -1)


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


def progress_score(y, cue):
    return (1. + .55 * (cue[..., 1] / .7).clamp(0., 1.)) * (3.5 * y[..., 0] + .8 * y[..., 1])


def score_summary(y, cue, law):
    impulse, pressure = hazard_parts(y, law)
    return progress_score(y, cue), (impulse + pressure).sum(-1)


# The world model receives no candidate index or hidden mechanism codes. Hidden-state
# dynamics are forced by issued commands and the current sensed velocity. At test
# time the latter is the previous prediction for that member, never ground truth.
D_H = 96
M = 5
D_OUT = D_MOVEMENT + 16 + D_IMPACT * 2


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


def fit_targets(x, u, table):
    t = contact_history(x, u, table)
    # Supervise a second set of running maxima so that a one-beat peak does not
    # disappear when an uncertain model spreads contact time over adjacent samples.
    prefix = torch.cat((t[..., :8, :].cummax(-2).values, t[..., 8:, :].cummax(-2).values), -2)
    return torch.cat([x[..., 1:, :22], x[..., 1:, 26:] - x[..., :1, 26:], t, prefix], -1)


class BlindPrior(nn.Module):
    """Amortized proposal, trained on the sensory desirability of issued controls."""

    def __init__(self, seed=7300):
        super().__init__()
        self.net = call_preserving_global_rng(
            lambda: nn.Sequential(
                nn.Linear(D_CONTEXT, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, 12),
                nn.Tanh(),
            )
        )
        init_module_local(self, seed)
        self.register_buffer("bounds", torch.zeros(4, 36))
        self.register_buffer("risk_law", torch.zeros(3, 2, D_IMPACT, KNOTS))

    def support(self, ctx):
        # Soft neighborhood regression of the demonstrated actuator range on intent.
        low, high, dev = (ctx[..., :4] @ self.bounds).chunk(3, -1)
        # A finite default is needed for random, untrained recipients in isolation tests.
        floor = torch.exp(-1e4 * self.bounds.square().sum())
        return low - floor, high + floor, (dev + floor * 0.35).clamp_min(0.035)

    def forward(self, ctx):
        low, high, _ = self.support(ctx)
        return self.net(ctx).clamp(low, high)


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


class HorizonHead(nn.Module):
    """Parallel sensory summary targets; never trained on scalar returns or outcomes."""

    def __init__(self, seed):
        super().__init__()
        self.net = call_preserving_global_rng(
            lambda: nn.Sequential(
                nn.Linear(D_CONTEXT + 126, 128),
                nn.SiLU(),
                nn.Linear(128, 96),
                nn.SiLU(),
                nn.Linear(96, D_SUMMARY),
            )
        )
        init_module_local(self, seed + 17)
        self.register_buffer("mean", torch.zeros(D_SUMMARY))
        self.register_buffer("std", torch.ones(D_SUMMARY))

    def forward(self, signal):
        return (self.net(signal) * self.std + self.mean).clamp_min(0)


class SensoryMember(nn.Module):
    def __init__(self, seed):
        super().__init__()

        def layers():
            self.embed = nn.Sequential(
                nn.Linear(D_CONTEXT + 4, 64), nn.SiLU(), nn.Linear(64, 20), nn.Tanh()
            )
            self.recurrent = nn.GRU(24, D_H, batch_first=True)
            self.read = nn.Linear(D_H, D_OUT)

        call_preserving_global_rng(layers)
        init_module_local(self, seed)
        self.horizon = HorizonHead(seed)
        self.register_buffer("mu", torch.zeros(D_OUT))
        self.register_buffer("sigma", torch.ones(D_OUT))

    def forward(self, ctx, x, u):
        sensory0 = load_triplet(x[:, 0])
        cond = self.embed(torch.cat((ctx, sensory0, x[:, 0, 7:8]), -1))
        inp = torch.cat(
            (response_input(x[:, :-1], u[:, :-1]), cond[:, None].expand(-1, x.shape[1] - 1, -1)), -1
        )
        features, _ = self.recurrent(inp)
        return self.read(features)


class ContactEnsemble(nn.Module):
    """Five independent first-contact models, unrolled at the real 15 ms control rate."""

    def __init__(self, seed=17412):
        super().__init__()
        self.n_ensemble = M
        self.register_buffer("drive_response", torch.zeros(4, 3))
        self.register_buffer("inverse", torch.zeros(4, 7))
        self.heads = nn.ModuleList(SensoryMember(seed + 31 * i) for i in range(M))

    def start(self, ctx, x0):
        # Fuse all constant terms per planning call. No state crosses candidate batches.
        result = ParallelRecurrence(self.heads, ctx, x0)
        result.response = self.drive_response
        result.inverse = self.inverse
        return result


class ParallelRecurrence:
    """Batched GRU equations, tested against five native nn.GRU rollouts."""

    def __init__(self, members, ctx, x0):
        def stack(k):
            return torch.stack([m.state_dict()[k] for m in members])

        wx = stack("recurrent.weight_ih_l0").transpose(-1, -2).contiguous()
        self.bias_h = stack("recurrent.bias_hh_l0")[:, None]
        self.wh = stack("recurrent.weight_hh_l0").transpose(-1, -2).contiguous()
        self.wu = wx[:, :4]
        init = torch.cat([ctx, load_triplet(x0), x0[..., 7:8]], -1)
        encoded = torch.stack([m.embed(init) for m in members])
        self.offset = torch.bmm(encoded, wx[:, 4:]) + stack("recurrent.bias_ih_l0")[:, None]
        self.read = stack("read.weight").transpose(-1, -2).contiguous()
        self.bias = stack("read.bias")[:, None]
        self.mu = stack("mu")[:, None]
        self.scale = stack("sigma")[:, None]
        self.initial = x0
        self.ctx = ctx
        self.members = members

    def outcome(self, signals):
        p = signals.shape[1]
        base = self.initial.expand(M, p, -1)
        vel = torch.cat([base[:, :, None, 5:8], signals[:, :, :-1, 5:8]], 2)
        feature = drive_basis(self.ctx.expand(M, p, -1), base, signals[..., -4:], vel, self.response)
        return torch.stack([head.horizon(x) for head, x in zip(self.members, feature, strict=True)])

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

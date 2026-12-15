"""7D-2. Fast motor development, protected recipient, sensory recruitment and local braking."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import ACT_DIM, INTENT_DIM, TACT_DIM
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_brain_agent import (
    _BlackBoxMLPForceGate,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import (
    call_preserving_global_rng,
    init_module_local,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import (
    DREAM_PARAM_DIM,
    InnateSpinalForceGuard,
    SpatialVision24x24Encoder,
)

CELLS = 3
FAST_CHAIN = 36
SLOW_CHAIN = 16


def _mlp(n_input, hidden, n_output, seed):
    def create():
        layers = []
        prev = n_input
        for size in hidden:
            layers.extend([nn.Linear(prev, size), nn.SiLU()])
            prev = size
        return nn.Sequential(*layers, nn.Linear(prev, n_output))

    net = call_preserving_global_rng(create)
    init_module_local(net, seed)
    return net


def limbs(xs):
    """Public cartesian motion and bilateral finger synergy, with optional batch axes."""
    return np.concatenate((xs[..., :3], 0.5 * (xs[..., 3:4] + xs[..., 4:5])), axis=-1)


def fast_zero(batch=()):
    return (
        np.zeros(batch + (4, 48), np.float32),
        np.zeros(batch + (4,), np.float32),
        np.zeros(batch + (4,), np.float32),
        np.zeros(batch + (48,), np.float32),
        np.zeros(batch + (2,), np.float32),
        np.zeros(batch + (4,), np.float32),
    )


def equilibrium(before, cmd, after, travel, gate, hold, evidence, bank):
    """Inverse response regressed in free motion. Rest command and viscous term are distinct.

    Anonymous hypotheses compete on command prediction. A third, force-drive hypothesis
    at zero has unit likelihood. The running scores use neither intent nor geometry.
    """
    q = limbs(before)
    v = limbs(before[..., 5:])
    dv = limbs(after[..., 5:]) - v
    slope, zero, drag, inertia = bank
    model = slope * q[..., None, :] + zero
    inferred = cmd[..., None, :] - drag * v[..., None, :] - inertia * dv[..., None, :]
    error = inferred - model
    free = 1.0 - gate
    fit = (error[..., :3] ** 2).sum(-1)
    motion = np.clip(18.0 * np.abs(dv[..., :3]).sum(-1, keepdims=True), 0.01, 1.0)
    odds = 5.5 - np.minimum(
        10.0,
        3300.0 * fit / (1.0 + 12.0 * (dv[..., :3] ** 2 + 0.5 * v[..., :3] ** 2).sum(-1, keepdims=True)),
    )
    evidence = np.clip(evidence + motion * free * odds / (1.0 + (evidence / 5.0) ** 6), -16.0, 16.0)
    prob = np.exp(evidence)
    responsibility = (prob / (6.0 + prob.sum(-1, keepdims=True)))[..., None]
    spring = (slope * responsibility).sum(-2)
    # Transport through the observed displacement even when new identification is masked.
    prediction = (responsibility * (model + 0.05 * np.clip(error, -0.045, 0.045))).sum(-2)
    innovation = prediction - hold
    shock = np.minimum(12.0, 18.0 * np.abs(innovation)) ** 4
    rate = (0.080 + shock) / (1.0 + shock)
    new_hold = hold + free * rate * innovation + spring * travel
    viscous = (responsibility * drag).sum(-2) * (v + dv)
    return np.clip(new_hold, -1.6, 1.6), evidence, viscous


def local_response(before, cmd, after, features, state, bank, rate, decay, reference):
    """A delayed, centered, bounded prediction of repulsion, with a separate fast brake."""
    weight, brake, hold, trace, evidence, _ = state
    travel = limbs(after) - limbs(before)
    loads = after[..., [10, 11, 21]]
    rise = np.maximum(loads - before[..., [10, 11, 21]], 0.0).max(-1, keepdims=True)
    peak = loads.max(-1, keepdims=True)
    gate = np.clip((peak - 0.30) * 3.1, 0.0, 1.0)
    keep = np.clip((peak - 0.26) * 3.5, 0.0, 1.0)
    pressure = np.tanh(3.1 * np.maximum(peak - 0.47, 0.0) + 2.1 * rise) * keep
    est, scores, viscous = equilibrium(before, cmd, after, travel, gate, hold, evidence, bank)
    effort = cmd - reference * hold
    miss = np.maximum(effort * (effort - 14.0 * travel), 0.0)
    repel = rate * pressure * effort * (miss / (0.038 + miss))
    # Force release drops the entire brake immediately. Trace credit can outlive the load.
    brake = keep * np.clip(0.33 * brake + 0.19 * repel, -0.125, 0.125)
    activation = np.tanh(features)
    pre = activation - activation.mean(-1, keepdims=True)
    trace = 0.52 * trace + 0.48 * pre
    pred = (weight * trace[..., None, :]).sum(-1)
    gain = 0.11 / (2.0 + (trace**2).sum(-1, keepdims=True))
    step = decay * weight + (gain * (repel - pred))[..., None] * trace[..., None, :]
    step = np.clip(step, -0.010, 0.010)
    return step - step.mean(axis=-1, keepdims=True), brake, est, trace, scores, viscous


def local_offset(u, pt, features, state, reference):
    """Only unload the current effort; reject a correction that would accelerate the servo."""
    weight, brake, hold, _, _, viscous = state
    effort = u - reference * hold
    drive = effort - reference * viscous
    room = np.clip((np.sign(effort) * drive - 0.012) / (0.025 + np.abs(effort)), 0.0, 1.0)
    live = np.clip((pt[..., [10, 11, 21]].max(-1, keepdims=True) - 0.26) * 3.5, 0.0, 1.0)
    correction = brake + 0.17 * (weight * np.tanh(features)[..., None, :]).sum(-1)
    amount = np.clip(correction * np.sign(effort), 0.0, 0.40 * np.abs(effort))
    return -live * room * amount * np.sign(effort)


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


class DevelopmentalFastSlowCore(nn.Module):
    """All recurrent states start at zero. No phase, elapsed step, handle or simulator channel."""

    def __init__(self, h_fast=48, h_slow_max=48, use_innate_guard=True, seed=7600):
        super().__init__()
        assert h_fast == h_slow_max == 48
        self.h_fast = h_fast
        self.h_slow_max = h_slow_max
        self.h_slow_active = 0
        # Fast visual-motor drive, spinal synergy and proprioceptive prediction.
        self.aim = _mlp(20, (128, 96), 2, seed + 1)
        self.hand = _mlp(h_fast - 3, (80, 48), 2, seed + 2)
        self.predict = _mlp(h_fast, (), 22, seed + 3)
        self.register_buffer("plant", torch.ones(2))
        self.register_buffer("response", torch.zeros(4, 2, 4))
        self.spinal_guard = InnateSpinalForceGuard()
        self.mlp_gate = _BlackBoxMLPForceGate(TACT_DIM, seed=seed + 19)
        self.guard_axis_logits = nn.Parameter(torch.tensor([-7.0, -7.0, -6.0, 1.8]))
        self.register_buffer("use_innate_flag", torch.tensor(float(use_innate_guard)))
        self.register_buffer("use_mlp_flag", 1.0 - self.use_innate_flag)
        # Reserved storage is inactive at birth. The fast-only arm uses identical readout cells.
        self.register_buffer("slow_gate", torch.tensor(0.0))
        self.register_buffer(
            "slow_rate",
            torch.cat(
                [torch.full((SLOW_CHAIN,), 0.112), torch.linspace(0.008, 0.12, h_slow_max - SLOW_CHAIN)]
            ),
        )
        self.register_buffer("slow_input", torch.zeros(h_slow_max - SLOW_CHAIN, 22))
        self.register_buffer("recruit", torch.zeros(CELLS))
        self.register_buffer("admittance", torch.zeros(CELLS, 3))
        self.register_buffer("contact_centre", torch.zeros(CELLS, 22))
        self.register_buffer("centres", torch.zeros(CELLS, INTENT_DIM))
        self.register_buffer("anchors", torch.zeros(INTENT_DIM, INTENT_DIM))
        self.register_buffer("imprinted", torch.tensor(0.0))
        self.register_buffer("tactile_path", torch.tensor(1.0))
        self.register_buffer("state_path", torch.tensor(1.0))
        self.cell = nn.ModuleList(
            [_mlp(h_fast - 1 + h_slow_max + 22, (128, 96), ACT_DIM, seed + 4 + i) for i in range(CELLS)]
        )
        self.bridge = call_preserving_global_rng(
            lambda: nn.Linear(h_slow_max, CELLS * ACT_DIM, bias=False)
        )
        with torch.no_grad():
            self.bridge.weight.zero_()
            for expert in self.cell:
                expert[-1].weight.zero_()
                expert[-1].bias.zero_()

    def infant_parameter_snapshot(self):
        return {
            n: p.detach().cpu().clone()
            for n, p in self.named_parameters()
            if not n.startswith(("bridge.", "cell."))
        }

    def myelinate(self):
        # A learnable reflex must keep its gradient flag. Stage 2 optimizes only cell and bridge.
        for n, p in self.named_parameters():
            if not n.startswith(("cell.", "bridge.", "spinal_guard.")):
                p.requires_grad_(False)
                p.grad = None
        self.zero_grad(set_to_none=True)

    def grow_slow_planning_cortex(
        self, zero_residual_conserved=True, unconstrained_std=0.15, seed=7701, mode=None
    ):
        mode = mode or ("conserved_zero_residual" if zero_residual_conserved else "full_unconstrained")
        assert mode in ("conserved_zero_residual", "bridge_only_unconstrained", "full_unconstrained")
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            # Slow trace bank mixes distributed load, speed, slip and pressure histories.
            self.slow_input.normal_(0.0, 0.32, generator=gen)
            if mode != "full_unconstrained":
                self.slow_input[:22].copy_(torch.eye(22))
            else:
                self.slow_rate.uniform_(0.008, 0.12, generator=gen)
            self.bridge.weight.zero_()
            if mode != "conserved_zero_residual":
                self.bridge.weight.normal_(0.0, unconstrained_std, generator=gen)
            self.slow_gate.fill_(1.0)
            self.h_slow_active = self.h_slow_max
        return {
            "mode": mode,
            "h_slow_active": self.h_slow_active,
            "bridge_norm": float(self.bridge.weight.detach().norm()),
        }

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

    def slow_state(self, x, h):
        # Separate delayed afference from the instant tactile inputs to the spinal pathway.
        pt = torch.cat([x[..., :10], self.tactile_path * x[..., 10:22]], -1)
        impulses = torch.tanh(nn.functional.linear(pt, self.slow_input))
        pressure = pt[..., 10:12].sum(-1, keepdim=True)
        drive = x[..., 22:26].square().sum(-1, keepdim=True) + 0.15 * pressure
        target = torch.cat((drive, h[..., : SLOW_CHAIN - 1], impulses), -1)
        return self.slow_gate * torch.lerp(h, target, self.slow_rate)

    def affinity(self, x):
        # All prototypes come from public afference during sleep. A familiar infant stimulus
        # suppresses residuals by exact radial cancellation. No task or layout identifier.
        cue = x[..., None, 22:26]
        old = torch.exp(-12.0 * (cue - self.anchors).square().sum(-1)).amax(-1, keepdim=True)
        field = (torch.tanh(x[..., None, :22]) - self.contact_centre).square().mean(-1)
        new = -48.0 * (cue - self.centres).square().sum(-1) - field
        return (1.0 - self.imprinted * old) * torch.softmax(new, -1)

    def spinal(self, tact, shift):
        wrist = tact[..., 11] + shift.squeeze(-1)
        tips = 0.5 * (tact[..., 0] + tact[..., 1])
        innate = self.spinal_guard(wrist, tips)
        blackbox = self.mlp_gate(tact)
        return self.use_innate_flag * innate + self.use_mlp_flag * blackbox

    def motor_guard(self, tact, shift):
        g = self.spinal(tact, shift).unsqueeze(-1)
        return 1.0 - torch.sigmoid(self.guard_axis_logits) * (0.72 * (1.0 - g))

    def infant(self, x, hf):
        # A damped positional input. Both the response gain and lag are sensory system IDs.
        aim = hf[..., :2]
        servo = aim / self.plant[0] + (self.plant[1] / 22.0) * (aim - x[..., :2]) - 0.10 * x[..., 5:7]
        command = torch.atanh(servo.clamp(-0.97, 0.97))
        return torch.cat((command, self.hand(hf[..., 3:])), -1)

    def motor_features(self, x, hf, hs):
        return torch.cat((hf[..., 3:], self.state_path * hs, torch.tanh(x[..., :22]), hf[..., :2]), -1)

    def read_motor(self, features, hs, affinity, base):
        drive = torch.stack((self.cell[0](features), self.cell[1](features), self.cell[2](features)), -2)
        specialists = drive + self.bridge(self.state_path * hs).unflatten(-1, (CELLS, ACT_DIM))
        residuals = specialists - self.recruit[:, None] * base.unsqueeze(-2)
        return base + (affinity.unsqueeze(-1) * residuals).sum(-2)

    def step(self, x_in, tact, h_fast, h_slow, guard_shift):
        hf = self.fast_state(x_in, h_fast)
        hs = self.slow_state(x_in, h_slow)
        base = self.infant(x_in, hf)
        features = self.motor_features(x_in, hf, hs)
        affinity = self.affinity(x_in)
        u = self.read_motor(features, hs, affinity, base)
        impedance = (affinity @ self.admittance) * x_in[..., 5:8]
        effect = torch.cat((impedance, torch.zeros_like(impedance[..., :1])), -1)
        return u, hf, hs, self.motor_guard(tact, guard_shift), self.predict(hf), effect

    def control(self, x, h_fast, h_slow, latch, theta):
        touch = x[..., 10:22]
        raw, hf, hs, g, pred, damping = self.step(x, touch, h_fast, h_slow, torch.zeros_like(latch))
        cortical = torch.tanh(raw) * g - damping
        guard = self.spinal(touch, 0.20 * theta[..., 11:12]).unsqueeze(-1)
        u, memory = modulate(x[..., :10], touch, latch, theta, cortical, guard)
        return u, hf, hs, memory, pred


def move(core, x, hidden, theta, state, reference):
    """Single source for real motor execution, embodied shadow and imagined sensory feedback."""
    u, fast, slow, latch, pred = core.control(x, *hidden, theta)
    baseline = u.numpy()
    change = local_offset(baseline, x.numpy(), fast.numpy(), state, reference)
    return np.clip(baseline + change, -1.0, 1.0), (fast, slow, latch), pred


class NativeBrainV4_7D2Agent:
    """Three-argument feedback from the actual efference copy, after mixing and clipping."""

    def __init__(
        self,
        vision_encoder: SpatialVision24x24Encoder,
        h_fast=48,
        h_slow_max=48,
        use_innate_guard=True,
        enable_fast_weights=True,
        seed=7600,
    ):
        self.vision_encoder = vision_encoder
        self.core = DevelopmentalFastSlowCore(h_fast, h_slow_max, use_innate_guard, seed)
        self.enable_fast_weights = bool(enable_fast_weights)
        self.fast_lr = float(enable_fast_weights)
        self.fast_decay = 0.88
        self.theta_reflex = torch.zeros(DREAM_PARAM_DIM)
        self.h_fast = torch.zeros(h_fast)
        self.h_slow = torch.zeros(h_slow_max)
        self.s_latch = torch.zeros(1)
        self.reference = 1.0
        self.set_state(fast_zero())
        self._last_h_fast_np = np.zeros(h_fast, dtype=np.float32)
        self._ep_obs, self._ep_act, self._ep_pred = [], [], []
        self._ep_next_pt, self._ep_h_fast, self._ep_h_slow = [], [], []

    def local_state(self):
        return self.W_fast, self.brake, self.u_hold, self.eligibility, self.belief, self.viscous

    def set_state(self, state):
        self.W_fast, self.brake, self.u_hold, self.eligibility, self.belief, self.viscous = state

    def _clear_local(self):
        self.h_fast.zero_()
        self.h_slow.zero_()
        self.s_latch.zero_()
        for vector in self.local_state():
            vector.fill(0.0)
        self._last_h_fast_np.fill(0.0)

    def reset_episode(self):
        self._clear_local()
        self._drain()

    def clear_consolidated_theta(self):
        self.theta_reflex.zero_()

    def act(self, obs):
        with torch.no_grad():
            o = torch.from_numpy(np.asarray(obs, dtype=np.float32))
            vision = self.vision_encoder.encode_single(o[26:], o[22:26])
            x = torch.cat((o[:26], vision))
            command, states, pred = move(
                self.core,
                x,
                (self.h_fast, self.h_slow, self.s_latch),
                self.theta_reflex,
                self.local_state(),
                self.reference,
            )
            self.h_fast, self.h_slow, self.s_latch = states
            self._last_h_fast_np = self.h_fast.numpy().copy()
        self._ep_obs.append(o[:26].numpy().copy())
        self._ep_act.append(command.copy())
        self._ep_pred.append(pred.numpy().copy())
        self._ep_h_fast.append(self._last_h_fast_np.copy())
        self._ep_h_slow.append(self.h_slow.numpy().copy())
        return command

    def on_step_feedback(self, obs_t, u_cmd, obs_next):
        after = np.asarray(obs_next[:22], dtype=np.float32)
        state = local_response(
            np.asarray(obs_t[:22], dtype=np.float32),
            np.asarray(u_cmd, dtype=np.float32),
            after,
            self._last_h_fast_np,
            self.local_state(),
            self.core.response.numpy(),
            self.fast_lr,
            self.fast_decay,
            self.reference,
        )
        self.set_state(state)
        self._ep_next_pt.append(after.copy())

    def _drain(self):
        self._ep_obs.clear()
        self._ep_act.clear()
        self._ep_pred.clear()
        self._ep_next_pt.clear()
        self._ep_h_fast.clear()
        self._ep_h_slow.clear()

    def raw_memory_buffer_lengths(self):
        return dict(
            ep_obs=len(self._ep_obs),
            ep_act=len(self._ep_act),
            ep_pred=len(self._ep_pred),
            ep_next_pt=len(self._ep_next_pt),
            ep_h_fast=len(self._ep_h_fast),
            ep_h_slow=len(self._ep_h_slow),
        )

    def sleep_consolidate(self, dream_theta=None):
        if dream_theta is not None:
            th = np.clip(np.asarray(dream_theta, dtype=np.float32).reshape(DREAM_PARAM_DIM), -1.0, 1.0)
            self.theta_reflex.copy_(torch.from_numpy(th))
        self._drain()
        self._clear_local()
        return self.raw_memory_buffer_lengths()

"""Local developmental learning from public trajectories and scalar episode return."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_trainer import (
    _calibrate_postnatal_adapter as _calibrate_postnatal_adapter,
)

from .budget import backbone, examples, state_copy
from .collect import CACHE, SEED, FULL, FLAT, UNC, read_experience
from .grounding import fit_xy
from .v4_7d4_brain_agent import (
    CELLS,
    FAST_CHAIN,
    NativeBrainV4_7D4Agent,
    local_response,
    local_offset,
    fast_zero,
    limbs,
)

CORE_SEED = SEED + 1001
GROWTH = ("conserved_zero_residual", "bridge_only_unconstrained", "full_unconstrained")


def same_tensors(before, after):
    return before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)


def fingerprint(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        digest.update(f"{name} {t.dtype} {tuple(t.shape)}".encode())
        digest.update(t.numpy().tobytes())
    return digest.hexdigest()


def new_agent(arm, root=CACHE):
    data = torch.load(root / arm / "calibration.pt", weights_only=True, map_location="cpu")
    v = backbone(root)
    v.load_state_dict(data["model"])
    v.eval().requires_grad_(False)
    return NativeBrainV4_7D4Agent(v, seed=CORE_SEED, use_innate_guard=arm != UNC), data["stats"]


@dataclass
class Batch:
    x: torch.Tensor
    base: torch.Tensor
    fast: torch.Tensor
    slow: torch.Tensor
    control: torch.Tensor
    correction: torch.Tensor
    weights: torch.Tensor


def trajectory_weights(batch):
    """Equalize exact public sensory clusters; limit the effect of repeated CEM elites."""
    returns = np.array([o.ep_reward for o in batch])
    images = np.stack([o.obs_seq[0, 26:] for o in batch]).reshape(len(batch), 24, 24, 4)
    cue = np.stack([o.obs_seq[0, 22:26] for o in batch])
    # Stable chroma moments ignore robot occlusions as far as possible.
    rgb = images[..., :3]
    color = (np.ptp(rgb, axis=-1) > 0.25)[..., None] * rgb
    tag = np.c_[cue, color[:, ::3, ::3].reshape(len(batch), -1).round(1)]
    _, inv, counts = np.unique(tag, return_inverse=True, return_counts=True, axis=0)
    w = np.exp(np.clip(returns - np.median(returns), -2.0, 2.0)) / np.sqrt(counts[inv])
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def identify_response(core, records, probes):
    """Anonymous free-motion mixture fitted without labels (not even intent or rewards).

    Robust inverse fit u = a*q + b + d*v + m*dv. Cluster by initial response innovation.
    The gripper only has dynamic terms. The estimator can reject both affine hypotheses.
    """
    obs = np.stack([v.obs_seq[:, :22] for v in records]).astype(np.float64)
    u = np.stack([v.act_seq[:-1] for v in records]).astype(np.float64)
    q, v = limbs(obs), limbs(obs[..., 5:])
    dv = np.diff(v, axis=1)
    y = u[:, 0, :3] - 0.7 * dv[:, 0, :3]
    centre = np.quantile(y, [0.1, 0.9], axis=0)
    for _ in range(10):
        component = ((y[:, None] - centre) ** 2).sum(-1).argmin(-1)
        centre = np.stack([y[component == k].mean(0) for k in range(2)])
    # Exclude contact and hard joint limits. The latent response fit is frozen for all stages.
    free = obs[:, 1:, [10, 11, 21]].max(-1) < 0.410
    bank = np.zeros((4, 3, 4), dtype=np.float64)
    for k in range(2):
        for j in range(4):
            ok = free & (component[:, None] == k)
            pos, speed = q[:, :-1, j], v[:, :-1, j]
            rows = np.stack([pos, np.ones_like(pos), speed, dv[..., j]], -1)
            if j == 3:
                ok = ok & (abs(speed) > 0.08) & (abs(pos) < 0.21)
                rows[..., :2] = 0.0
            x, target = rows[ok], u[..., j][ok]
            w = np.ones_like(target)
            for _ in range(10):
                beta = np.linalg.lstsq(x * w[:, None], target * w, rcond=1e-6)[0]
                w = 1.0 / (0.004 + np.abs(x @ beta - target))
            bank[:, k, j] = beta
    # A null affine component. Use the first excited response per public axis,
    # without conditioning on intent, layout or any body tags.
    pv = limbs(np.stack([o.obs_seq[:, 5:10] for o in probes])).astype(np.float64)
    pu = np.stack([o.act_seq for o in probes]).astype(np.float64)
    for j in range(3):
        vel, inp = pv[:, :-1, j], pu[:, :-1, j]
        acc = np.diff(pv[..., j],axis=1)
        k = np.argmax(np.abs(inp) > .002, axis=-1)
        ix = np.arange(len(pu))
        mask = (np.abs(acc[ix,k]) > .002) & (np.abs(vel[ix,k]) < .002)
        m = np.median(inp[ix[mask],k[mask]] / acc[ix[mask],k[mask]])
        free = (np.abs(vel) > .065) & (np.abs(acc) < .075)
        ratio = (inp[free] - m * acc[free]) / vel[free]
        bank[2,2,j] = np.clip(np.median(ratio),.03,.55)
        bank[3,2,j] = np.clip(m,.25,2.5)
    bank[2:,2,-1] = bank[2:,:2,-1].mean(1)
    assert np.isfinite(bank).all()
    core.response.copy_(torch.from_numpy(bank))
    return dict(episodes=len(obs), components=np.bincount(component).tolist(), affine=bank.tolist())


def live_offsets(agent, observations, actions, fast):
    """Re-evaluate the exact causal pre-action state on the demonstrated command."""
    x, u, features = (t.detach().cpu().numpy() for t in (observations, actions, fast))
    state = fast_zero((len(x),))
    correction = np.zeros_like(u)
    bank = agent.core.response.detach().cpu().numpy()
    for t in range(x.shape[1] - 1):
        state = local_response(
            x[:, t],
            u[:, t],
            x[:, t + 1],
            features[:, t],
            state,
            bank,
            agent.fast_lr,
            agent.fast_decay,
            agent.reference, agent.core.g, impulse_on=agent.core.impulse,
        )
        correction[:, t + 1] = local_offset(
            u[:, t + 1], x[:, t + 1], features[:, t + 1], state, agent.reference, agent.core.g, agent.core.prebrake
        )
    return torch.as_tensor(correction, device=observations.device)


@torch.no_grad()
def traces(agent, batch, device, weighted=True):
    x0 = torch.tensor(np.stack([o.obs_seq[:, :26] for o in batch]), device=device)
    actions = torch.tensor(np.stack([o.act_seq for o in batch]), device=device)
    n, steps = actions.shape[:2]
    vis = agent.vision_encoder.to(device)
    zs = []
    for i in range(0, n, 16):
        frames = np.stack([o.obs_seq[:, 26:] for o in batch[i : i + 16]])
        rgbd = torch.tensor(frames, device=device).flatten(0, 1)
        z = vis.encode_features(rgbd, x0[i : i + 16, :, 22:26].flatten(0, 1))
        zs.append(z.view(-1, steps, z.shape[-1]))
    x = torch.cat([x0, torch.cat(zs)], dim=-1)
    vis.cpu()
    core = agent.core.to(device)
    hf = torch.zeros(n, core.h_fast, device=device)
    hs = torch.zeros(n, core.h_slow_max, device=device)
    fast, slow = [], []
    for frame in x.unbind(1):
        hf = core.fast_state(frame, hf)
        hs = core.slow_state(frame, hs)
        fast.append(hf)
        slow.append(core.event_readout(hs, core.genome))
    fast, slow = torch.stack(fast, 1), torch.stack(slow, 1)
    base = core.infant(x, fast)
    with_static = core.prebrake
    core.prebrake = 0.
    delta = live_offsets(agent, x0, actions, fast)
    core.prebrake = with_static
    return Batch(
        x0,
        base,
        fast,
        slow,
        actions,
        delta,
        trajectory_weights(batch).to(device) if weighted else torch.ones(n, device=device),
    )


def steps(b, device, seed, epochs, size):
    """All steps enter once per sampled sequence, without privileging the prefix."""
    gen = torch.Generator(device=device).manual_seed(seed)
    scale = torch.ones(26, device=device) * 0.006
    scale[:3] = 0.005  # sigma 1mm x/y, 0.8mm z
    scale[5:8] = 0.020  # sigma 0.01m/s
    scale[22:] = 0.0
    for k in range(epochs):
        perm = torch.randperm(len(b.x), generator=gen, device=device)
        for ids in perm.split(size):
            jitter = torch.randn(b.x[ids].shape, generator=gen, device=device) * scale
            yield k, ids, b.x[ids] + jitter


def fit_infant(agent, infant, multi, device, epochs=110):
    kept = [o for o in infant + multi if o.ep_reward >= 4.0]
    core = agent.core
    eye = fit_xy(
        core.aim, agent.vision_encoder, infant, multi, device, CORE_SEED + 12, epochs=110, repeats=24
    )
    core.plant.copy_(torch.tensor(eye["plant"]))
    b = traces(agent, kept, device)
    params = [
        p
        for name, p in core.named_parameters()
        if name.startswith(("hand.", "predict.", "spinal_guard.", "mlp_gate.", "guard_axis_logits"))
    ]
    opt = torch.optim.AdamW(params, lr=0.004, weight_decay=0.0002, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * ((len(b.x) + 47) // 48), eta_min=0.00015
    )
    for epoch, ids, x in steps(b, device, CORE_SEED + 13, epochs, 48):
        hf = b.fast[ids].clone()
        local = x[..., 2:5] - b.x[ids, :, 2:5]
        hf[..., -9:-6] += local
        g = core.motor_guard(x[..., 10:22], torch.zeros_like(x[..., :1]))
        zhand = torch.tanh(core.hand(hf[..., 3:]))
        estimate = zhand * g[..., 2:] + b.correction[ids, :, 2:]
        per = (estimate - b.control[ids, :, 2:]).square().mean((1, 2))
        # Self-supervision of the fast latent trajectory in proprioception/touch units.
        pred = core.predict(hf[:, :-1])
        err = (pred - b.x[ids, 1:, :22]).square().mean((1, 2))
        loss = (b.weights[ids] * (per + 0.02 * err)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        g = core.motor_guard(b.x[..., 10:22], torch.zeros_like(b.x[..., :1]))
        est = torch.tanh(core.hand(b.fast[..., 3:])) * g[..., 2:] + b.correction[..., 2:]
        fit = (est - b.control[..., 2:]).square().mean((0, 1)).sqrt().tolist()
        curve = est.mean(0)[::10].tolist()
    core.cpu().eval()
    core.myelinate()
    return dict(
        eye_hand=eye,
        lift_grip_rmse=fit,
        sampled_trace=curve,
        n=len(kept),
        steps_per_demo=120,
        xyz_noise_mm=[1.0, 1.0, 0.8],
        velocity_noise_m_s=0.010,
        prefix_weight=1.0,
    )


def responses(agent, frames):
    """One fixed public sensory sequence on all four simultaneous recipients."""
    agent.sleep_consolidate()
    agent.reset_episode()
    commands = np.stack([agent.act(obs) for obs in frames])
    agent.sleep_consolidate()
    return commands


def day_one(agent, frames):
    models = {"ungrown": copy.deepcopy(agent)}
    reference = responses(models["ungrown"], frames)
    old = models["ungrown"].core.infant_parameter_snapshot()
    audit = dict(ungrown=dict(grown=False, infant_params_bit_exact=True, max_action_shock_du=0.0))
    for mode in GROWTH:
        clone = copy.deepcopy(agent)
        clone.sleep_consolidate()
        meta = clone.core.grow_slow_planning_cortex(mode=mode, seed=CORE_SEED + 77)
        assert same_tensors(old, clone.core.infant_parameter_snapshot())
        du = float(abs(reference - responses(clone, frames)).max())
        if mode == GROWTH[0]:
            assert du <= 1e-6
        audit[mode] = dict(grown=True, infant_params_bit_exact=True, max_action_shock_du=du, **meta)
        models[mode] = clone
    return models, audit


@torch.no_grad()
def imprint(core, infant, later):
    """Sleep-time recruitment using only public afference. No tags enter the cortical path."""
    anchors = np.unique(np.stack([o.obs_seq[0, 22:26] for o in infant]), axis=0)
    cues = np.stack([o.obs_seq[0, 22:26] for o in later])
    novel, ids = np.unique(cues, axis=0, return_inverse=True)
    assert len(novel) == CELLS
    core.anchors.copy_(torch.tensor(anchors))
    core.centres.copy_(torch.tensor(novel))
    for index in range(CELLS):
        signals = np.stack([o.obs_seq[:, :22] for j, o in enumerate(later) if ids[j] == index])
        core.contact_centre[index].copy_(torch.from_numpy(np.tanh(signals).mean((0, 1))))
    core.imprinted.fill_(1.0)
    # A recruited cell's action is a residual against the protected recipient.
    core.recruit.fill_(1.0)
    return ids


def de_alias(x, g):
    # Corrupt only during sleep. One slow calibration drift plus independent jitter.
    offset = torch.randn((len(x), 1, 3), generator=g, device=x.device)
    noise = torch.randn(x[..., :3].shape, generator=g, device=x.device)
    j = x.clone()
    j[..., :3] += .012 * offset + .014 * noise
    return j


def fit_cell(agent, k, batch, device, epochs, seed, lr, probe=False):
    core = agent.core
    b = traces(agent, batch, device, weighted=not probe)
    target = b.control
    if probe:
        # Matched sensory trajectories separate velocity damping from excitation.
        # A skip path keeps the fitted response reliable off the training manifold.
        v = b.x[..., 5:8]
        fluc = v - v.mean(0)
        slope = -(fluc * (b.control[..., :3] - b.control[..., :3].mean(0))).sum((0, 1))
        slope = (slope / (fluc.square().sum((0, 1)) + 1e-5)).clamp(0, 1.6)
        core.admittance[k].copy_(slope)
        excitation = b.control.clone()
        excitation[..., :3] += slope * v
        # Smooth sharp demonstration reversals without averaging different events.
        a = torch.nn.functional.pad(excitation.transpose(1, 2), (2, 2), mode="replicate")
        excitation = 0.8 * excitation + 0.2 * torch.nn.functional.avg_pool1d(a, 5, 1).transpose(1, 2)
        target = excitation
        # Use unweighted actions for tactile probes. No return supervision.
        b.weights.fill_(1.0)
    params = list(core.cell[k].parameters())
    if core.h_slow_active:
        params += list(core.bridge.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * ((len(b.x) + 47) // 48), eta_min=lr * 0.025
    )
    generator = torch.Generator(device=device).manual_seed(seed + 315)
    for epoch, ids, x in steps(b, device, seed, epochs, 48):
        slow = b.slow[ids]
        x = x if probe else de_alias(x, generator)
        features = core.motor_features(x, b.fast[ids], slow)
        if probe:
            noise = torch.randn(features.shape, generator=generator, device=device)
            # Penalize dependence on a particular bystander colour or contact layout.
            noise[..., :FAST_CHAIN] *= 0.05
            noise[..., 45:61] *= 0.05
            noise[..., -2:] *= 0.20
            features = features + 0.085 * noise
        raw = core.cell[k](features) + core.bridge(slow).unflatten(-1, (CELLS, 4))[..., k, :]
        with torch.no_grad():
            gate = core.motor_guard(x[..., 10:22], torch.zeros_like(x[..., :1]))
        cmd = torch.tanh(raw) * gate + b.correction[ids]
        per = (cmd - target[ids]).square().mean((1, 2))
        loss = (b.weights[ids] * per).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        inputs = core.motor_features(b.x, b.fast, b.slow)
        raw = core.read_motor(inputs, b.slow, core.affinity(b.x), b.base)
        gate = core.motor_guard(b.x[..., 10:22], torch.zeros_like(b.x[..., :1]))
        cmd = torch.tanh(raw) * gate + b.correction
        cmd[..., :3] -= core.admittance[k] * b.x[..., 5:8]
        err = (cmd - b.control).square().mean(0)
        stats = dict(
            n=len(batch),
            admittance=core.admittance[k].tolist(),
            rmse=err.mean(0).sqrt().tolist(),
            rmse_per_third=[float(block.mean().sqrt()) for block in err.chunk(3, dim=0)],
            epochs=epochs,
        )
    core.cpu().eval()
    return stats


def pack_brain(ag):
    return dict(
        vision=state_copy(ag.vision_encoder),
        core=state_copy(ag.core),
        use_innate_guard=bool(ag.core.use_innate_flag.item()),
        h_slow_active=ag.core.h_slow_active,
    )


def unpack_brain(data):
    from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import SpatialVision24x24Encoder

    v = SpatialVision24x24Encoder()
    v.load_state_dict(data["vision"])
    v.freeze_five_senses_trunk()
    v.eval().requires_grad_(False)
    ag = NativeBrainV4_7D4Agent(v, seed=CORE_SEED, use_innate_guard=data["use_innate_guard"])
    # The pre-probe 2a snapshot has not recruited the local velocity bypass yet.
    # A missing bypass is permitted only here and its action is identically zero.
    tensors = dict(data["core"])
    tensors.setdefault("admittance", torch.zeros_like(ag.core.admittance))
    ag.core.load_state_dict(tensors, strict=True)
    ag.core.g = tuple(ag.core.genome.numpy().copy())
    ag.core.h_slow_active = data["h_slow_active"]
    ag.core.myelinate()
    ag.core.eval()
    return ag


def witness_frozen(ag, frozen):
    assert same_tensors(frozen, ag.core.infant_parameter_snapshot())
    assert (
        ag.core.spinal_guard.k_wrist_raw.requires_grad and ag.core.spinal_guard.k_tip_raw.requires_grad
    )


def first_sleep(arm, root=CACHE, device="cuda"):
    """Read only training shards. No calls to a physics environment."""
    _, (inf, multi, relay) = examples(arm, root)
    probes = read_experience(root / "shared/probe.npz")[:24]
    ag, stats_cal = new_agent(arm, root)
    stats = dict(
        calibration=stats_cal,
        high_rew_Inf=sum(o.ep_reward >= 4 for o in inf),
        high_rew_A=sum(o.ep_reward >= 4 for o in multi),
        high_rew_B=sum(o.ep_reward >= 8 for o in relay),
    )
    stats["identification"] = identify_response(ag.core, inf + multi + relay, probes)
    stats["infant"] = fit_infant(ag, inf, multi, device)
    print(arm, "Stage 1", stats, flush=True)
    snapshot = ag.core.infant_parameter_snapshot()
    stats["infant_hash_at_end_stage1"] = fingerprint(snapshot)
    ag.sleep_consolidate()
    day1 = {}
    if arm == FULL:
        branches, stats["single_factor_day1"] = day_one(ag, inf[0].obs_seq)
        day1 = {k: pack_brain(v) for k, v in branches.items()}
        ag = copy.deepcopy(branches[GROWTH[0]])
        stats["growth"] = stats["single_factor_day1"][GROWTH[0]]
    elif arm == UNC:
        stats["growth"] = ag.core.grow_slow_planning_cortex(mode=GROWTH[-1], seed=CORE_SEED + 77)
    else:
        assert arm == FLAT
        stats["growth"] = {"grown": False}
    witness_frozen(ag, snapshot)
    active = [o for o in relay if o.ep_reward >= 8.0]
    assignments = imprint(ag.core, inf + multi, active + probes)
    assert np.unique(assignments[: len(active)]).size == 1
    k = int(assignments[0])
    stats["relay_cell"] = k
    stats["relay_initial"] = fit_cell(ag, k, active, device, epochs=210, seed=CORE_SEED + 22, lr=0.0033)
    witness_frozen(ag, snapshot)
    print(arm, "Stage 2a", stats["relay_initial"], flush=True)
    return dict(agent=pack_brain(ag), day1=day1, stats=stats)


def support_weights(records):
    """Bounded returns of neighboring motor programs. Never average actions by time."""
    r = np.array([o.ep_reward for o in records])
    a = np.stack([o.act_seq for o in records]).astype(np.float64).reshape(len(r), -1)
    sq = np.sum(a * a, 1)
    delta = np.maximum(sq[:, None] + sq[None, :] - 2 * a @ a.T, 0)
    width = np.quantile(delta[delta > 1e-8], 0.09)
    kernel = np.exp(-0.5 * delta / width)
    np.fill_diagonal(kernel, 0.0)
    touch = np.stack([o.obs_seq[:, [10, 11, 21]] for o in records])
    speed = np.stack([o.obs_seq[:, 5:8] for o in records])
    energy = np.maximum(0., np.diff(-np.square(speed), axis=1)).sum(-1)
    risk = (energy * np.maximum(0., np.diff(touch, axis=1)).max(-1)).max(-1)
    norm = np.minimum(risk / (np.median(risk) + 1e-5), 3.)
    safety = kernel @ (np.clip(r / np.quantile(r, 0.85), -2., 1.) - .11 * norm) / (1. + kernel.sum(1))
    score = safety[r >= 8.0]
    return 24.0 * (score - score.max())


@torch.no_grad()
def aligned_targets(b, records):
    """Phase registration by measured touch, motion and tactile history, within a local window.

    A sustained, heavily loaded grasp stretches the remaining motor pattern to reduce
    impact. All arms receive the same offline targets on identical observations, including
    the short-memory control. Neither the teaching kernel nor a clock runs on the agent.
    """
    device = b.x.device
    logw = torch.tensor(support_weights(records), device=device, dtype=torch.float32)
    n, t, _ = b.x.shape
    touch = b.x[..., [10, 11, 21]]
    delta = torch.diff(touch, dim=1, prepend=touch[:, :1])
    hist = []
    memory = torch.zeros_like(touch[:, 0])
    for frame in touch.unbind(1):
        memory = torch.lerp(memory, frame, 0.14)
        hist.append(memory)
    hist = torch.stack(hist, 1)
    field = torch.cat(
        (b.x[..., :3] * 4.5, b.x[..., 5:8] * 1.5, 3.5 * touch, 2.5 * delta, 4.0 * hist), -1
    )
    # Compare each measured state with supporting demonstrations at adjacent phases.
    # Heavy tails keep rare or noisy contacts from collapsing the effective sample set.
    e = len(logw)
    offsets = torch.arange(-3, 4, device=device)
    ticks = torch.arange(t, device=device)
    location = (ticks[:, None] + offsets[None, :]).clamp(0, t - 1)
    source = field[:e].transpose(0, 1)[location].flatten(1, 2)
    targets = b.control[:e].transpose(0, 1)[location].flatten(1, 2)
    centre = logw[None, :] - 0.5 * (offsets[:, None] / 1.65) ** 2
    aligned, shifts, support = [], [], []
    for ids in ticks.split(6):
        metric = torch.cdist(field[:, ids].transpose(0, 1), source[ids]).square()
        weight = (centre.flatten()[None, None] - 2.0 * torch.log1p(metric / 1.2)).softmax(-1)
        aligned.append(torch.bmm(weight, targets[ids]).transpose(0, 1))
        shifts.append((weight.unflatten(-1, (-1, e)).sum(-1) * offsets).sum(-1))
        support.append(1.0 / weight.unflatten(-1, (-1, e)).sum(-2).square().sum(-1))
    commands = torch.cat(aligned, 1)
    preload = ((hist.amax(-1) - 0.56) / 0.25).clamp(0, 1)
    # Measured unloading impulses and rapid pressure increases slow local replay.
    # Keep the end knot within reach. Never apply a phase label online.
    surge = (delta.amax(-1).relu() * b.x[..., 5:8].abs().amax(-1)).clamp(0., .5)
    delay = torch.cumsum(.206 * preload.square() + .80 * surge, 1)
    phase = (ticks[None, :] - delay).clamp_min(0.0)
    lo = phase.long()
    episodes = torch.arange(n, device=device)[:, None]
    target = torch.lerp(
        commands[episodes, lo], commands[episodes, (lo + 1).clamp_max(t - 1)], (phase - lo).unsqueeze(-1)
    )
    # Preserve start and end knots, where the shift window would otherwise be one-sided.
    target[:, 0] = b.control[:e, 0].mean(0)
    salience = 1.0 + (delta.abs().sum(-1) * 3.2).clamp_max(2.0)
    report = dict(
        effective_support=float(torch.cat(support).mean()),
        phase_shift_abs=float(torch.cat(shifts).abs().mean()),
        stretch_mean=float(delay[:, -1].mean()),
        touch_weight_mean=float(salience.mean()),
        target_dispersion=float(target.std(0).mean()),
    )
    return target, salience, report


def polish(ag, index, records, experience, device, epochs=180):
    """Refit the specialist from measured individual event histories and a metered wake batch."""
    core = ag.core
    elite = [o for o in records if o.ep_reward >= 8.0]
    b = traces(ag, elite + experience, device)
    y, salience, alignment = aligned_targets(b, records)
    w = torch.ones_like(b.weights)
    w[-len(experience) :] = 0.25 * len(elite) / len(experience)
    params = list(core.cell[index].parameters())
    if core.h_slow_active:
        params += list(core.bridge.parameters())
    opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.0, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * ((len(y) + 47) // 48), eta_min=0.00004
    )
    generator = torch.Generator(device=device).manual_seed(CORE_SEED + 512)
    for _, ids, x in steps(b, device, CORE_SEED + 33, epochs, 48):
        x = de_alias(x, generator)
        # Retain the measured causal trace and force response from each public record.
        hs = b.slow[ids]
        features = core.motor_features(x, b.fast[ids], hs)
        raw = core.cell[index](features) + core.bridge(hs).unflatten(-1, (CELLS, 4))[..., index, :]
        with torch.no_grad():
            gate = core.motor_guard(x[..., 10:22], torch.zeros_like(x[..., :1]))
        cmd = torch.tanh(raw) * gate + b.correction[ids]
        per = ((cmd - y[ids]).square().mean(-1) * salience[ids]).mean(-1)
        loss = (w[ids] * per).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():

        def estimate(states):
            feat = core.motor_features(b.x, b.fast, states)
            gate = core.motor_guard(b.x[..., 10:22], torch.zeros_like(b.x[..., :1]))
            raw = core.read_motor(feat, states, core.affinity(b.x), b.base)
            return torch.tanh(raw) * gate + b.correction

        result = estimate(b.slow)
        err = (result - y).square().mean(-1)
        change = (result - estimate(torch.zeros_like(b.slow))).abs()
        stats = dict(
            n_elite=len(elite),
            n_onpolicy=len(experience),
            **alignment,
            mean_abs_slow_effect=float(change.mean()),
            rmse_elite=float(err[: len(elite)].mean().sqrt()),
            rmse_onpolicy=float(err[len(elite) :].mean().sqrt()),
            rmse_thirds=[float(b.mean().sqrt()) for b in err.chunk(3, dim=1)],
        )
    core.cpu().eval()
    return stats


def second_sleep(arm, root=CACHE, device="cuda"):
    import json
    from .collect import sha

    folder = root / arm
    receipt = json.loads((folder / "refine.json").read_text())
    assert sha(folder / "first_sleep.pt") == receipt["initial"]
    assert sha(folder / "refine.npz") == receipt["tape"]
    before = torch.load(folder / "first_sleep.pt", weights_only=True, map_location="cpu")
    ag, stats = unpack_brain(before["agent"]), before["stats"]
    frozen = ag.core.infant_parameter_snapshot()
    assert fingerprint(frozen) == stats["infant_hash_at_end_stage1"]
    k = stats["relay_cell"]
    relay = read_experience(folder / "relay.npz")
    ref = read_experience(folder / "refine.npz")
    cues = ag.core.centres.numpy()
    responsive = [o for o in ref if np.array_equal(o.obs_seq[0, 22:26], cues[k])]
    rehearsal = [o for o in ref if not np.array_equal(o.obs_seq[0, 22:26], cues[k])]
    assert len(responsive) == 16 and len(rehearsal) == 32
    # All original grasping exposures recheck inhibition. No rehearsal gradients enter the infant.
    with torch.no_grad():
        anchor_batch = torch.from_numpy(np.stack([o.obs_seq[:, :26] for o in rehearsal]))
        assert float(ag.core.affinity(anchor_batch).abs().max()) == 0.0
    stats["refinement"] = dict(
        n_rehearsal=len(rehearsal),
        n_active=len(responsive),
        avg_rehearsal_return=float(np.mean([o.ep_reward for o in rehearsal])),
        avg_active_return=float(np.mean([o.ep_reward for o in responsive])),
    )
    stats["relay_final"] = polish(ag, k, relay, responsive, device)
    print(arm, "stabilized", stats["relay_final"], flush=True)
    witness_frozen(ag, frozen)
    relay_before = state_copy(ag.core.cell[k])
    bridge_before = ag.core.bridge.weight.detach()[4 * k : 4 * k + 4].clone()
    stats["independent_probes"] = {}
    probes = read_experience(root / "shared/probe.npz")[:24]
    for j, centre in enumerate(cues):
        if j != k:
            selected = [o for o in probes if np.array_equal(o.obs_seq[0, 22:26], centre)]
            trace = fit_cell(
                ag, j, selected, device, epochs=760, seed=CORE_SEED + 50 + j, lr=0.0035, probe=True
            )
            stats["independent_probes"][str(j)] = trace
    witness_frozen(ag, frozen)
    assert same_tensors(relay_before, ag.core.cell[k].state_dict())
    assert torch.equal(bridge_before, ag.core.bridge.weight[4 * k : 4 * k + 4])
    stats["infant_hash_at_end_stage2"] = fingerprint(ag.core.infant_parameter_snapshot())
    stats["relay_intact_after_probes"] = True
    stats["fast_lr_scale_stage2"] = 0.0
    print(arm, "probes", stats["independent_probes"], flush=True)
    ag.sleep_consolidate()
    return dict(agent=pack_brain(ag), day1=before["day1"], ledger=receipt["ledger"], stats=stats)

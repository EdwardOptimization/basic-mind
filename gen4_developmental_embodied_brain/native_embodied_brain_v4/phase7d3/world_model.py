"""Offline sensory forecasting and proposal learning. This module has no simulator imports."""

from __future__ import annotations

import argparse
import time

import torch
from torch.nn import functional as F

from .budget import protect_rng, state_copy
from .collect import CACHE, SEED, sha
from .contact_tape import N_FIT
from .sensory import (
    D_H,
    BlindPrior,
    ContactEnsemble,
    M,
    SensoryContext,
    fit_targets,
    drive_basis,
    score_summary,
    shock,
    summary_features,
)


def targets_prior(model, contexts, stats, design, cue, seed):
    """Fit a conditional MSE prior, using only observed travel and tactile costs.

    The 12D command is the experimenter's own motor input. Neither mechanical
    outcomes nor simulator rewards enter the target or any sample weight.
    """
    progress, risk = score_summary(stats, cue)
    weight = ((progress - 2.7 * risk) / 0.19).softmax(-1)
    target = (weight[..., None] * design).sum(1)
    gen = torch.Generator(device=contexts.device).manual_seed(seed)
    model.to(contexts.device)
    current = contexts[:, :4]
    distances = (current[:, None] - current[None, :]).square().sum(-1)
    affinity = (-50.0 * distances).softmax(-1)
    fields = torch.cat((design.amin(1), design.amax(1), design.std(1)), -1)
    limits = torch.linalg.pinv(current.double()) @ (affinity @ fields).double()
    model.bounds.copy_(limits.float())
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 250, eta_min=0.0001)
    for _ in range(250):
        noise = torch.randn((6, *contexts.shape), generator=gen, device=contexts.device) * 0.042
        estimate = model.net(contexts + noise)
        loss = (estimate - target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.cpu().eval()
    return dict(
        rmse=float(loss.detach().sqrt()), effective_options=float((1 / weight.square().sum(-1)).mean())
    )


def train_profiles(model, ctx, x, u, seed, device):
    # Recover velocity response from the four public channels of the blind probes only.
    obs = x[32::33]
    cmd = u[32::33]
    cue = obs[:, 0, 22:26]
    neighbours = (cue[:, None, :] - cue[None, :, :]).square().sum(-1)
    assignment = (-50.0 * neighbours).softmax(-1)
    v = obs[..., 5:8]
    diff = v - (assignment @ v.flatten(1)).reshape_as(v)
    slope = -(diff * cmd[..., :3]).sum(1) / (diff.square().sum(1) + 1e-4)
    pooled = assignment @ slope
    w = torch.linalg.solve(cue.T @ cue + torch.eye(4, device=device) * 1e-3, cue.T @ pooled)
    model.drive_response.copy_(w.cpu())
    summary = summary_features(x[:, 1:], shock(x[:, :-1], x[:, 1:]), x[:, 0, 22:26])
    features = drive_basis(ctx, x[:, 0], u, x[..., 5:8], w)
    metrics = []
    for i, m in enumerate(model.heads):
        net = m.horizon.to(device)
        net.mean.copy_(summary.mean(0))
        net.std.copy_(summary.std(0).clamp_min(0.08))
        targets = (summary - net.mean) / net.std
        gen = torch.Generator(device=device).manual_seed(seed + 13 * i)
        rate = torch.tensor(
            [3.0, 1.5, 1.0, 0.6, 0.6, 1.0, 0.6, 0.6, 0.6, 0.6, 0.9, 0.9, 1.0, 0.9], device=device
        )
        mass = 0.2 - torch.rand((len(x), 1), generator=gen, device=device).clamp_min(0.02).log()
        opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01, fused=device == "cuda")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 185, eta_min=0.00017)
        for _ in range(185):
            for sel in torch.randperm(len(x), device=device, generator=gen).split(256):
                f = features[sel]
                perturb = torch.randn(f.shape, device=device, generator=gen) * 0.035
                prediction = net.net(f + perturb)
                cost = F.smooth_l1_loss(prediction, targets[sel], reduction="none", beta=0.5)
                value = (cost * mass[sel] * rate).mean()
                opt.zero_grad(set_to_none=True)
                value.backward()
                opt.step()
            scheduler.step()
        metrics.append(float(value.detach()))
        net.cpu().eval()
    return metrics


def fit_member(head, ctx, x, u, y, seed, epochs, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    head.to(device).train()
    head.mu.copy_(y.mean((0, 1)))
    floor = torch.tensor([0.10] * 10 + [0.075] * 12 + [0.04] * 16 + [0.10] * 6, device=device)
    head.sigma.copy_(torch.maximum(floor, y.std((0, 1))))
    normalized = (y - head.mu) / head.sigma
    opt = torch.optim.AdamW(head.parameters(), lr=0.004, weight_decay=0.001, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00017)
    # Bayesian bootstrap on whole trials, never independent temporal replicates.
    trial_weights = -torch.rand((len(ctx), 1, 1), device=device, generator=gen).clamp_min(0.03).log()
    trial_weights = 0.44 + 0.56 * trial_weights
    importance = torch.tensor(
        [4, 2.5, 5, 0.2, 0.2, 3.5, 3.5, 4, 0.12, 0.12]
        + [1.2, 1.2]
        + [0.41] * 9
        + [2.0]
        + [0.42] * 16
        + [1.8, 1.5, 0.9, 2.5, 1.5, 2.2],
        device=device,
    )
    weighting = torch.ones((119, 1), device=device)
    weighting[:7] = 4
    weighting[-10:] = 2
    for k in range(epochs):
        for ids in torch.randperm(len(ctx), generator=gen, device=device).split(128):
            b = x[ids].clone()
            noise = torch.randn((len(ids), 120, 3), generator=gen, device=device)
            b[..., 5:8] += noise * 0.04
            condition = ctx[ids] + 0.025 * torch.randn(ctx[ids].shape, generator=gen, device=device)
            yhat = head(condition, b, u[ids])
            err = F.smooth_l1_loss(yhat, normalized[ids], reduction="none", beta=0.7)
            loss = (err * trial_weights[ids] * weighting * importance).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        sched.step()
        if k in (0, epochs // 2, epochs - 1):
            print("member", seed, k, round(float(loss.detach()), 5), flush=True)
    head.cpu().eval()
    return float(loss.detach())


@torch.no_grad()
def validate(model, ctx, x, u):
    """Unseen dynamics-fit groups, actual command sequence, own predicted sensory feedback."""
    batch = len(x)
    wm = model.start(ctx, x[:, 0])
    now = x[None, :, 0].expand(M, -1, -1)
    h = torch.zeros((M, batch, D_H))
    forecasts = []
    for t in range(x.shape[1] - 1):
        now, p, mx, h = wm.tick(now, u[None, :, t].expand(M, -1, -1), h)
        forecasts.append(torch.cat((now, p, mx), -1))
    average = torch.stack(forecasts, 2).mean(0)
    truth = torch.cat([x[:, 1:], fit_targets(x)[..., 38:]], -1)
    err = (average - truth).square()
    a = average[:, :, :42]
    b = truth[:, :, :42]
    goal = x[:, 0, 22:26]

    def score(z):
        return score_summary(summary_features(z, shock(x[:, :-1], z), goal), goal)[0]

    av = average[..., 42:45].amax(1)
    tv = truth[..., 42:45].amax(1)
    return dict(
        n_episodes=batch,
        horizon=119,
        state_mse=float(err[:, :, :42].mean()),
        first_two_state_mse=float(err[:, :2, :42].mean()),
        shock_first_two_rmse=err[:, :2, 42:45].mean((0, 1)).sqrt().tolist(),
        running_peak_first_seven_rmse=err[:, 6, 45:].mean(0).sqrt().tolist(),
        running_peak_all_rmse=err[:, -1, 45:].mean(0).sqrt().tolist(),
        raw_peak_all_rmse=(av - tv).square().mean(0).sqrt().tolist(),
        progress_correlation=float(torch.corrcoef(torch.stack([score(a), score(b)]))[0, 1]),
    )


def build(root=CACHE, epochs=140, device="cuda"):
    source = root / "shared" / "contacts.pt"
    data = torch.load(source, weights_only=True, map_location="cpu")
    ctx_encoder = SensoryContext()
    x, u = data["x"], data["u"]
    ctx = ctx_encoder(x[:, 0], u[:, 0])
    crew = ContactEnsemble()
    n = N_FIT
    pc, po = BlindPrior(SEED + 910), BlindPrior(SEED + 911)
    # Rows 1..16 and 17..32 share the exact 34 development-training contexts.
    # The controller's blind first try and the common probe never supervise the prior.
    stats = {}
    for i, (which, prior) in enumerate([("closed", pc), ("open", po)]):
        selection = slice(1 + 16 * i, 17 + 16 * i)
        v = x[:n, selection]
        cue = v[:, :, 0, 22:26]
        goals = summary_features(v[:, :, 1:], shock(v[:, :, :-1], v[:, :, 1:]), cue)
        stats[which] = targets_prior(
            prior, ctx[:n], goals, data["design"][:n, 16 * i : 16 * (i + 1)], cue, SEED + 501 + i
        )
    count = x.shape[1] - 1
    contexts = ctx.repeat_interleave(count, dim=0)
    features = x[:, 1:].flatten(0, 1)
    actions = u[:, 1:].flatten(0, 1)
    split = n * count
    train = [v[:split].to(device) for v in (contexts, features, actions)]
    y = fit_targets(train[1])
    stats.update(
        training_groups=n,
        validation_groups=len(ctx) - n,
        training_contacts=split,
        epochs=epochs,
        steps_per_member=epochs * ((split + 127) // 128),
        n_ensemble=M,
        observation_period_ms=15,
        shock_order=["touch_peak", "force_rise", "speed_loss"],
    )
    stats["loss"] = [
        fit_member(head, *train, y, SEED + 1500 + i, epochs, device) for i, head in enumerate(crew.heads)
    ]
    stats["long_term_loss"] = train_profiles(crew, *train, SEED + 1700, device)
    stats["validation"] = validate(crew, contexts[split:], features[split:], actions[split:])
    print(stats, flush=True)
    return dict(
        ledger=data["ledger"],
        stats=stats,
        agent_sha256=data["agent_sha256"],
        contacts_sha256=sha(source),
        ctx_encoder=state_copy(ctx_encoder),
        world_model=state_copy(crew),
        prior_closed=state_copy(pc),
        prior_open=state_copy(po),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", default=140, type=int)
    p.add_argument("--name", default="wm.pt")
    args = p.parse_args()
    torch.set_num_threads(1)
    path = CACHE / "shared" / args.name
    if path.exists():
        raise FileExistsError(path)
    start = time.monotonic()
    output = protect_rng(build, epochs=args.epochs)
    with path.open("xb") as f:
        torch.save(output, f)
    print("elapsed", time.monotonic() - start, flush=True)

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
    SHOCK_NAMES, contact_history, D_IMPACT, progress_score,
    summary_features,
)


from .interoception import contacts, crossfit, inverse_response, deficit, fit_law, public_returns, rank_auc


def targets_prior(model, contexts, stats, design, cue, seed):
    """Fit a conditional MSE prior, using only observed travel and tactile costs.

    The 12D command is the experimenter's own motor input. The independent loss
    calibration enters through model.risk_law. No outcomes supervise the dynamics.
    """
    progress, risk = score_summary(stats, cue, model.risk_law)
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


def train_profiles(model, ctx, x, u, seed, device, obs, cmd, rehearsed):
    # Recover velocity response from the four public channels of the blind probes only.
    cue = obs[:, 0, 22:26]
    neighbours = (cue[:, None, :] - cue[None, :, :]).square().sum(-1)
    assignment = (-50.0 * neighbours).softmax(-1)
    v = obs[..., 5:8]
    diff = v - (assignment @ v.flatten(1)).reshape_as(v)
    slope = -(diff * cmd[..., :3]).sum(1) / (diff.square().sum(1) + 1e-4)
    pooled = assignment @ slope
    w = torch.linalg.solve(cue.T @ cue + torch.eye(4, device=device) * 1e-3, cue.T @ pooled)
    model.drive_response.copy_(w.cpu())
    summary = contacts(x, u, model.inverse.to(device))
    features = drive_basis(ctx, x[:, 0], u, x[..., 5:8], w)
    rehearsal = drive_basis(ctx, x[:, 0], *rehearsed, w)
    metrics = []
    for i, m in enumerate(model.heads):
        net = m.horizon.to(device)
        net.mean.copy_(summary.mean(0))
        net.std.copy_(summary.std(0).clamp_min(0.08))
        targets = (summary - net.mean) / net.std
        gen = torch.Generator(device=device).manual_seed(seed + 13 * i)
        rate = torch.tensor(
            [4.5, 2.5] + 2 * [1., .7, .9, 1., .8, .9, 2.2, 1., 1., 1., .6, .6, 1., 1., 1., .8], device=device
        )
        # A spread of sensory expectiles. Return labels are never supplied.
        level = torch.full_like(rate, (.22 + .14 * i))
        level[:2] = .5
        mass = 0.2 - torch.rand((len(x), 1), generator=gen, device=device).clamp_min(0.02).log()
        opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01, fused=device == "cuda")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 185, eta_min=0.00017)
        for _ in range(185):
            for sel in torch.randperm(len(x), device=device, generator=gen).split(256):
                # Same motor program under measured feedback or autonomous
                # reafference. Both regress only the observed sensor targets.
                alpha = (torch.rand((len(sel), 1), device=device, generator=gen) < .66).float()
                f = torch.lerp(features[sel], rehearsal[sel], alpha)
                perturb = torch.randn(f.shape, device=device, generator=gen) * 0.035
                prediction = net.net(f + perturb)
                cost = F.smooth_l1_loss(prediction, targets[sel], reduction="none", beta=0.5)
                asymmetry = 1. + (2.*level-1.) * (targets[sel]-prediction.detach()).sign()
                value = (cost * mass[sel] * rate * asymmetry).mean()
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
    floor = torch.tensor([0.10] * 10 + [0.075] * 12 + [0.04] * 16 + [0.075] * (D_IMPACT * 2), device=device)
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
        + [1.8, 1.5, 1., 1.3, .9, 1., 2., 1., 1.5, 1., .8, 1., 1., 1., 1., .7] * 2,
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
    truth = torch.cat([x[:, 1:], fit_targets(x, u, model.inverse)[..., 38:]], -1)
    err = (average - truth).square()
    a = average[:, :, :42]
    b = truth[:, :, :42]
    goal = x[:, 0, 22:26]

    def score(z):
        return progress_score(summary_features(z, average[..., 42:42+D_IMPACT], goal), goal)

    av = average[..., 42:42+D_IMPACT].amax(1)
    tv = truth[..., 42:42+D_IMPACT].amax(1)
    return dict(
        n_episodes=batch,
        horizon=119,
        state_mse=float(err[:, :, :42].mean()),
        first_two_state_mse=float(err[:, :2, :42].mean()),
        shock_first_two_rmse=err[:, :2, 42:42+D_IMPACT].mean((0, 1)).sqrt().tolist(),
        running_peak_first_eight_rmse=err[:, 7, 42+D_IMPACT:].mean(0).sqrt().tolist(),
        running_peak_late_rmse=err[:, -1, 42+D_IMPACT:].mean(0).sqrt().tolist(),
        raw_peak_all_rmse=(av - tv).square().mean(0).sqrt().tolist(),
        progress_correlation=float(torch.corrcoef(torch.stack([score(a), score(b)]))[0, 1]),
    )


@torch.no_grad()
def imagine(crew, ctx, root, x, design, device):
    """Use the fitting groups only. No new physics and no scalar inputs."""
    from .collect import FULL
    from .planner import simulated_forecast
    from .v4_7d4_trainer import unpack_brain
    path = root / FULL / "learner.pt"
    nominal = unpack_brain(torch.load(path, map_location="cpu", weights_only=True)["agent"])
    columns = torch.cat((torch.zeros(len(x), 1, 12), design), 1)
    curves = []
    for lo, hi in ((0, 17), (17, 33)):
        params = columns[:, lo:hi].flatten(0, 1)
        history = ctx.repeat_interleave(hi-lo, 0)
        x0 = x[:, 0, 0].repeat_interleave(hi-lo, 0)
        dynamics = crew.start(history, x0)
        seq = simulated_forecast(dynamics, x0, params, nominal, closed=lo == 0).mean(0)
        vel = torch.cat((x0[:, None, 5:8], seq[:, :-1, 5:8]), 1)
        curves.append(torch.cat((seq[..., -4:], vel), -1).view(len(x), hi-lo, 120, 7))
    samples = torch.cat(curves, 1).flatten(0, 1).to(device)
    return samples[..., :4], samples[..., 4:]


def build(root=CACHE, epochs=140, device="cuda"):
    source = root / "shared" / "contacts.pt"
    data = torch.load(source, weights_only=True, map_location="cpu")
    ctx_encoder = SensoryContext()
    n = N_FIT
    x, u = data["x"][:n], data["u"][:n]
    ctx = ctx_encoder(x[:, 0], u[:, 0])
    crew = ContactEnsemble()
    features, actions = (a[:, :33].flatten(0, 1) for a in (x, u))
    inverse = inverse_response(features, actions)
    crew.inverse.copy_(inverse)
    split = n * 33
    train = [v.to(device) for v in (ctx.repeat_interleave(33, dim=0), features, actions)]
    y = fit_targets(train[1], train[2], inverse.to(device))
    stats = {}
    stats.update(
        training_groups=n,
        validation_groups=len(data["x"]) - n,
        training_contacts=split,
        epochs=epochs,
        steps_per_member=epochs * ((split + 127) // 128),
        n_ensemble=M,
        observation_period_ms=15,
        shock_order=list(SHOCK_NAMES),
        huber_expectiles=[.22+.14*i for i in range(M)],
    )
    stats["loss"] = [
        fit_member(head, *train, y, SEED + 1500 + i, epochs, device) for i, head in enumerate(crew.heads)
    ]
    stats["long_term_loss"] = train_profiles(crew, *train, SEED + 1700, device,
                                              x[:, 33].to(device), u[:, 33].to(device),
                                              imagine(crew, ctx, root, x, data["design"][:n], device))
    # No scalar has been loaded to this point. Dynamics are now fixed.
    crew.requires_grad_(False)
    pc, po = BlindPrior(SEED + 910), BlindPrior(SEED + 911)
    public = public_returns(root, range(n))
    risk, loss = crossfit(features, actions, public)
    goals = contacts(features, actions, inverse)
    law = fit_law(goals, deficit(goals, features[:, 0, 22:26], public))
    stats["sensory_oof"] = dict(folds=5, n=split, deficit_auc=rank_auc(loss > .5, risk),
                                 severe_auc=rank_auc(public < -1, risk))
    for i, (which, prior) in enumerate([("closed", pc), ("open", po)]):
        prior.risk_law.copy_(law)
        selection = slice(1 + 16 * i, 17 + 16 * i)
        v = x[:, selection]
        stats[which] = targets_prior(
            prior, ctx, goals.view(n, 33, -1)[:, selection], data["design"][:n, 16*i:16*(i+1)],
            v[:, :, 0, 22:26], SEED + 501 + i)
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

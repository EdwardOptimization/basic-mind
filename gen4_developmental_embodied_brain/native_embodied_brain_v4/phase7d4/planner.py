"""Full-rate, closed-loop, pessimistic planning from the first sensory trajectory."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import torch
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_dream_planner import (
    DreamRehearsalResult7CBis,
    _shadow_cost_from_outcome,
    make_open_loop_spline_policy,
)
from .sensory import D_H, M, D_IMPACT, free_coeff, shock, observed, hazard_parts, summary_features
from .genome import DEFAULT, judgement, safety_filter
from .v4_7d4_brain_agent import fast_zero, local_response, move


class FeedbackRollout:
    """Mirror the arena callback order on arbitrary batches of sensed features."""

    def __init__(self, agent, params):
        shape = params.shape[:-1]
        self.agent = agent
        self.params = params
        self.hidden = (torch.zeros(*shape, 48), torch.zeros(*shape, 48), torch.zeros(*shape, 1))
        self.local = fast_zero(shape)
        self.bank = agent.core.response.numpy()
        self.active = 0.0
        self.u = np.zeros((*shape, 4), np.float32)
        self.previous = np.zeros((*shape, 22), np.float32)

    def command(self, x):
        # The shadow API delivers the post-action proprioception at the *next* invocation.
        a = self.agent
        after = x.numpy()[..., :22]
        state = local_response(
            self.previous,
            self.u,
            after,
            self.hidden[0].numpy(),
            self.local,
            self.bank,
            a.fast_lr,
            a.fast_decay,
            a.reference, a.core.g, impulse_on=a.core.impulse,
        )
        self.local = tuple(part * self.active for part in state)
        self.active = 1.0
        self.previous = after
        self.u, self.hidden, _ = move(a.core, x, self.hidden, self.params, self.local, a.reference)
        return self.u


class EmptyHandController:
    """No external contacts or new pixels on the empty rig. Hold the observed retinal fix."""

    def __init__(self, agent, params, x0):
        self.loop = FeedbackRollout(agent, params)
        self.afference = torch.cat((torch.zeros(12), x0[22:]))

    def __call__(self, prop):
        return self.loop.command(torch.cat((torch.from_numpy(prop), self.afference)))


def spline_tensor(params, horizon=120):
    """Match the original 120-tick open controller's linear interpolants exactly."""
    steps = torch.arange(horizon, dtype=torch.float64) / (horizon - 1) * 2.0
    lo = steps.floor().long().clamp_max(1)
    # At the last interpolation node retain the final knot.
    w = (steps - lo.double())[:, None]
    p = params.reshape(-1, 3, 4)
    return ((1 - w).float() * p[:, lo] + w.float() * p[:, lo + 1]).clamp(-1, 1)


@dataclass
class Rehearsal(DreamRehearsalResult7CBis):
    decision_margin: float = 0.0
    prior_risk: float = 0.0
    prior_std: float = 0.0
    prior_shadow: float = 0.0
    prior_j: float = 0.0
    selected_j: float = 0.0
    early_selected: tuple = ()
    early_prior: tuple = ()
    shortlist: tuple = ()
    simulated_candidates: int = 0


def simulated_forecast(dynamics, x0, params, agent, steps=120, closed=True):
    """Each individual member runs a separate cortex, load observer and eligibility state."""
    n = params.shape[0]
    x = x0.expand(M, n, -1)
    h = torch.zeros(M, n, D_H)
    if closed:
        controller = FeedbackRollout(agent, params.expand(M, n, -1))
    else:
        spline = spline_tensor(params, steps)
    coeff = free_coeff(x0[..., 21:22], dynamics.inverse)
    signals = []
    for t in range(steps):
        if closed:
            u = torch.from_numpy(controller.command(x))
        else:
            u = spline[None, :, t].expand(M, -1, -1)
        nxt, rise, peak, h = dynamics.tick(x, u, h)
        signals.append(torch.cat((nxt, 0.5 * (rise + shock(x, u, nxt, coeff)), peak, u), -1))
        x = nxt
    return torch.stack(signals, dim=2)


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


class DreamPlanner:
    """One objective for the prior and every sample. Margin applies only to replacement."""

    def __init__(
        self,
        vision,
        ctx_encoder,
        world_model,
        prior_net,
        open_loop_prior_net,
        cem_iters=5,
        cem_pop=128,
        cem_elites=16,
        shadow_top_k=6,
        genes=DEFAULT,
    ):
        self.vision = vision
        self.encoder = ctx_encoder
        self.model = world_model
        self.prior_net = prior_net
        self.open_prior = open_loop_prior_net
        self.iters = cem_iters
        self.pop = cem_pop
        self.elites = min(cem_elites, cem_pop // 3)
        self.top = shadow_top_k
        self.g = torch.from_numpy(np.array(genes, dtype=np.float32))
        self.beta, self.risk_gain, self.trust, self.margin, self.shadow_weight = (
            float(self.g[i]) for i in (29, 27, 28, 30, 31)
        )

    @torch.no_grad()
    def rehearse_prior_only(self, obs, act):
        x, u = observed(self.vision, obs, act)
        ctx = self.encoder(x, u).unsqueeze(0)
        par = self.prior_net(ctx)[0].numpy()
        return Rehearsal(
            "prior_only", par, par.copy(), float(ctx.norm()), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
        )

    @staticmethod
    def forecast_stats(signals, dynamics, cue):
        tick = profile(signals, cue)
        long = dynamics.outcome(signals)
        # The horizon head is trained on physical summaries, independent of the
        # scalar law. Blend at the sensor level, including after the eighth tick.
        return torch.lerp(tick, long, .75)

    def candidate_scores(self, params, prior, dynamics, x0, agent, closed):
        # Canonical rows remove batch-position rounding differences for duplicate
        # proposals. No special index for the prior or the current search centre.
        params, inverse = torch.unique(
            torch.cat((params, prior[None])), sorted=True, return_inverse=True, dim=0)
        signals = simulated_forecast(dynamics, x0, params, agent, closed=closed)
        summary = self.forecast_stats(signals, dynamics, x0[22:26])
        net = self.prior_net if closed else self.open_prior
        width = net.support(dynamics.ctx)[2]
        trust = ((params - prior) / (width + 0.04)).square().mean(-1)
        verdict = judgement(summary, x0[22:26], trust, self.g, hazard_parts, net.risk_law)
        score, admitted = safety_filter(verdict, verdict[inverse[-1]], self.g)
        pair = signals[..., :2, 42:45].mean(0).flatten(1)
        table = torch.cat((score[:, None], verdict[:, 1:5], summary.mean(0), pair,
                           verdict[:, 5:7], verdict[:, :1], admitted.float()[:, None]), 1)
        return table.index_select(0, inverse[:-1])

    @torch.no_grad()
    def search(self, obs, act, env, rng, agent, closed, use_shadow):
        enc = agent.vision_encoder if closed else self.vision
        x, u = observed(enc, obs, act)
        ctx = self.encoder(x, u).unsqueeze(0)
        x0 = x[0]
        dynamics = self.model.start(ctx, x[:1])
        proposal = self.prior_net if closed else self.open_prior
        prior = proposal(ctx)[0]
        low, high, dev = (a[0].numpy() for a in proposal.support(ctx))
        mean = prior.numpy().copy()
        dispersion = 0.90 * dev
        samples = []
        values = []
        for _ in range(self.iters):
            # The search centre and prior are scored in the exact same call as other proposals.
            batch = rng.normal(size=(self.pop, 12)).astype(np.float32)
            batch = (batch * dispersion + mean).clip(low, high).clip(-1, 1)
            batch[0] = prior.numpy()
            batch[1] = mean
            score = self.candidate_scores(
                torch.from_numpy(batch), prior, dynamics, x0, agent, closed
            ).numpy()
            assert np.isfinite(score).all()
            elite = batch[np.argsort(-score[:, 0], kind="stable")[: self.elites]]
            mean = 0.25 * mean + 0.75 * elite.mean(0)
            dispersion = np.maximum(0.032, 0.25 * dispersion + 0.75 * elite.std(0))
            samples.extend(batch)
            values.extend(score)
        finalists = [0]
        for i in np.argsort(-np.array(values)[:, 0], kind="stable"):
            if min(np.linalg.norm(samples[i] - samples[j]) for j in finalists) > 0.055:
                finalists.append(int(i))
            if len(finalists) == self.top + 1:
                break
        # A very narrow learned support can leave fewer than k separated points.
        for i in np.argsort(-np.array(values)[:, 0], kind="stable"):
            if len(finalists) == self.top + 1:
                break
            if i not in finalists:
                finalists.append(int(i))
        assert len(finalists) == self.top + 1
        # The only selection of empty rig is from the observed instruction. Never read a handle.
        rig = ("peg_c", "drawer_c")[int(torch.argmax(x0[23:25]))]
        penalties = []
        contact = 0.0
        for i in finalists:
            penalty = 0.0
            if use_shadow:
                if closed:
                    controller = EmptyHandController(agent, torch.from_numpy(samples[i]), x0)
                    sh = env.shadow_rollout_empty_hand_policy(rig, controller, horizon=60)
                else:
                    policy = make_open_loop_spline_policy(samples[i], horizon=120)
                    seq = np.stack([policy(None) for _ in range(60)])
                    sh = env.shadow_rollout_empty_hand(rig, seq, horizon=60)
                contact = max(contact, float(sh.max_ext_contact_force_N))
                penalty = max(0., _shadow_cost_from_outcome(sh))
            penalties.append(penalty)
        excess = np.maximum(np.array(penalties, dtype=np.float64) - penalties[0], 0.)
        scores = np.array([values[i][0] for i in finalists], np.float64) - self.shadow_weight * excess
        choose = int(scores.argmax())
        if scores[choose] - scores[0] <= self.margin:
            choose = 0
        selected = finalists[choose]
        best = values[selected]
        anchor = values[0]
        telemetry = tuple(
            dict(
                parameters=samples[i].tolist(),
                dynamics=values[i].tolist(),
                shadow=float(penalties[k]),
                shadow_debit=float(self.shadow_weight * excess[k]),
                objective=float(scores[k]),
            )
            for k, i in enumerate(finalists)
        )
        return Rehearsal(
            "closed_loop_pessimistic" if closed else "open_loop_pessimistic",
            samples[selected].copy(),
            prior.numpy().copy(),
            float(ctx.norm()),
            float(best[0]),
            float(anchor[0]),
            float(best[2]),
            float(best[3]),
            float(penalties[choose]),
            contact,
            len(finalists) * int(use_shadow),
            self.margin,
            float(anchor[3]),
            float(anchor[2]),
            float(penalties[0]),
            float(scores[0]),
            float(scores[choose]),
            tuple(best[7:10].tolist()),
            tuple(anchor[7:10].tolist()),
            telemetry,
            len(samples),
        )

    def rehearse_closed_loop(self, obs, act, env, handle, rng, agent, use_shadow=True):
        return self.search(obs, act, env, rng, agent, True, use_shadow)

    def rehearse_open_loop_chunk(self, obs, act, env, handle, rng, use_shadow=True):
        return self.search(obs, act, env, rng, None, False, use_shadow)

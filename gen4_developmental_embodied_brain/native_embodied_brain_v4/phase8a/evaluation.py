"""Factual physical acquisition and paired counterfactual retries. No training or outcome-based routing."""

import copy
from dataclasses import fields, asdict
import hashlib
import numpy as np
import torch

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import (
    build_suite_a_handles,
    build_suite_b_handles,
    build_suite_c_handles,
)
from native_embodied_brain_v4.phase7d4.checkpoint import materialize
from native_embodied_brain_v4.phase7d4.evaluation import Transcript, SubstepAudit
from native_embodied_brain_v4.phase7d4.genome import install, ZERO
from native_embodied_brain_v4.phase7d4.planner import DreamPlanner
from .panel import ARMS, SEARCH, AB


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def net_sha(nets):
    h = hashlib.sha256()
    for name, net in nets.items():
        for k, v in sorted(net.state_dict().items()):
            h.update(f"{name}/{k}/{v.shape}/{v.dtype}".encode())
            h.update(v.numpy().tobytes())
    return h.hexdigest()


class Monitor(SubstepAudit):
    def __init__(self):
        super().__init__()
        self.tape = []

    def on_return(self, code, offset, value):
        self.tape.append(value)
        super().on_return(code, offset, value)


class Run:
    def __init__(self, blob):
        s = materialize(blob)
        a = s.full_agent
        b = copy.deepcopy(a)
        install(
            b.core, ZERO
        )  # only a non-learned evaluation buffer of the detached copy
        for k, v in a.core.state_dict().items():
            if k != "genome":
                assert torch.equal(v, b.core.state_dict()[k])
        assert net_sha({"v": a.vision_encoder}) == net_sha({"v": b.vision_encoder})
        self.ag = {"3": a, "0": b}
        self.ab = dict(zip(AB, (a, b, s.flat_agent, s.vla_agent), strict=True))
        self.planners = {
            k: DreamPlanner(
                v.vision_encoder,
                s.ctx_encoder,
                s.world_model,
                s.prior_closed,
                s.prior_open,
                genes=v.core.g,
            )
            for k, v in self.ag.items()
        }
        self.nets = dict(
            G3D=a.core,
            G0=b.core,
            Flat=s.flat_agent.core,
            VLA=s.vla_agent,
            v3=a.vision_encoder,
            v0=b.vision_encoder,
            vf=s.flat_agent.vision_encoder,
            ctx=s.ctx_encoder,
            model=s.world_model,
            prior=s.prior_closed,
        )
        self.check = net_sha(self.nets)

    @staticmethod
    def clear(agent, theta=None):
        if hasattr(agent, "clear_consolidated_theta"):
            agent.clear_consolidated_theta()
            assert not any(agent.sleep_consolidate(dream_theta=theta).values())
        agent.reset_episode()

    def execute(self, key, arm, handle, agent, rng, theta=None, source=None):
        self.clear(agent, theta)
        out = self.tap.rollout_opaque(
            handle,
            agent.act,
            rng,
            category="real_eval",
            on_step_feedback=getattr(agent, "on_step_feedback", None),
        )
        x, u = out.obs_seq, out.act_seq
        self.records.append(
            dict(
                key=key,
                arm=arm,
                world=handle.name,
                first_row=sha(x[0]),
                source=source,
                theta=None if theta is None else theta.tolist(),
                **{
                    k.name: getattr(out, k.name)
                    for k in fields(out)
                    if k.name not in ("obs_seq", "act_seq")
                },
            )
        )
        self.streams.append((x, u))
        self.clear(agent)
        return x, u

    def crossover(self, pair, targets):
        env = self.tap.arena
        histories, siblings, handles = {}, {}, {}
        for key in pair:
            row = targets[key]
            s = row["seed"]
            if s not in handles:
                handles[s] = build_suite_c_handles(env, seed=s, tag="eval")
            h = handles[s][row["i"]]
            assert h.name == row["name"] and h.high_inertia == (row["layer"][1] == "H")
            siblings[key] = env.resample_layout_handle(
                h, np.random.default_rng(row["layout"]), layout_tag="att2"
            )
            for k, agent in self.ag.items():
                histories[key, k] = self.execute(
                    key, "att1_" + k, h, agent, np.random.default_rng(row["first"])
                )
        for key in pair:
            row = targets[key]
            results, decisions = {}, {}
            for tag in SEARCH:
                src = row["donor"] if tag.startswith("X") else key
                acq, use = tag[-2:]
                x, u = histories[src, acq]
                assert np.array_equal(x[:, 22:26], histories[key, acq][0][:, 22:26])
                policy, p = self.ag[use], self.planners[use]
                self.clear(policy)
                rng = np.random.default_rng(row["planner"])
                r = p.rehearse_closed_loop(
                    x, u, self.tap, None, rng, agent=policy, use_shadow=True
                )
                prior = p.rehearse_prior_only(x, u)
                assert np.array_equal(r.prior_params, prior.best_params)
                assert (
                    r.n_shadow_evals,
                    r.simulated_candidates,
                    r.shadow_max_force_N,
                ) == (7, 640, 0.0)
                results[tag] = (r.best_params, prior.best_params)
                decisions[tag] = dict(
                    source=src,
                    acquisition=acq,
                    planner=use,
                    obs=sha(x),
                    act=sha(u),
                    rng_end=rng.bit_generator.state,
                    result=asdict(r),
                )
            self.decisions[key] = decisions
            for tag, (plan, take_prior, online) in ARMS.items():
                self.execute(
                    key,
                    tag,
                    siblings[key],
                    self.ag[online],
                    np.random.default_rng(row["second"]),
                    theta=results[plan][int(take_prior)],
                    source=decisions[plan]["source"],
                )

    def generalization(self, seed):
        for suite, build in (
            ("A", build_suite_a_handles),
            ("B", build_suite_b_handles),
        ):
            handles = build(self.tap.arena, seed=seed, n_worlds=6, tag="eval")
            for arm, agent in self.ab.items():
                rng = np.random.default_rng(seed)
                for i, h in enumerate(handles):
                    self.execute(f"{suite}{seed}-{i}", arm, h, agent, rng)

    @torch.no_grad()
    def run(self, job, assignment, targets):
        self.tap = Transcript().group("all")
        self.records, self.streams, self.decisions = [], [], {}
        with Monitor() as audit:
            if job.startswith("AB"):
                self.generalization(assignment)
                n, m = 48, 0
            else:
                self.crossover(assignment, targets)
                n, m = 28, 84
        self.tap.verify()
        witness = audit.receipt(n, m)
        assert self.check == net_sha(self.nets)
        data = dict(
            job=job,
            parameters=self.check,
            episodes=self.records,
            decisions=self.decisions,
            readouts=self.tap.sensory["all"],
            hashes=self.tap.traces["all"],
            ledger=self.tap.ledger.to_dict(),
            witness=witness,
        )
        xs, us = zip(*self.streams)
        tape = dict(
            obs=np.stack(xs),
            act=np.stack(us),
            force=np.array(audit.tape, dtype="<f8").reshape(n, 120, 3, 4),
        )
        return data, tape

"""One-way C acquisition. All candidate controls are sampled before any second attempt.

The policy sees only public observations and its own intervention. Never copy world
handles, rewards, private variables, or outcome labels into the dynamics dataset.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import time

import numpy as np
import torch

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import CountedMultiObjArenaEnv7CBis
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_dream_planner import make_open_loop_spline_policy
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_trainer import _sample_blind_suite_c_spline
from .budget import protect_rng
from .collect import CACHE, FULL, SEED, probe_handles, sha
from .budget import GlobalSimLedger
from .v4_7d4_trainer import unpack_brain

N_EXPERIMENTS, N_FIT = 40, 34


def perturbations(rng, cue):
    """Orthogonal + randomized mechanical excitation. No mechanical-family oracle."""
    polarity = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], np.float32)
    grid = np.tile(polarity, (4, 1))
    rng.shuffle(grid[:4])
    rng.shuffle(grid[4:8])
    rng.shuffle(grid[8:12])
    rng.shuffle(grid[12:])
    # Public intent scales approach distance, never the unknown direction.
    reach = cue[2] / np.linalg.norm(cue[:3])
    scale = np.repeat([0.106, 0.174, 0.24, 0.33], 4)[:, None]
    offsets = np.zeros((16, 12), np.float32)
    offsets[:, :2] = grid * scale * (1 + 0.63 * reach) + rng.normal(0, 0.018, (16, 2))
    offsets[:, 3:5] = grid * scale * rng.uniform(0.18, 0.93, (16, 1))
    # Include independently varying return forces, compliance, rise and latch dynamics.
    offsets[8:, 3:5] = rng.uniform(-0.18, 0.21, (8, 2))
    offsets[:, 2] = rng.uniform(-0.48, 0.93, 16)
    offsets[:, 5] = rng.uniform(-0.37, 0.42, 16)
    offsets[:, 6:8] = rng.uniform(-0.40, 0.40, (16, 2))
    offsets[:, 8] = rng.uniform(-0.08, 0.34 + 0.48 * reach, 16)
    offsets[:, 9:12] = rng.uniform(-0.65, 0.65, (16, 3))
    return offsets


def record(start, stop, root=CACHE):
    dest = root / "shared" / "contact"
    dest.mkdir(parents=True, exist_ok=True)
    model = root / FULL / "learner.pt"
    h = sha(model)
    nominal = unpack_brain(torch.load(model, weights_only=True, map_location="cpu")["agent"])
    for i in range(start, stop):
        tick = time.monotonic()
        path = dest / f"{i:02d}"
        path.mkdir(exist_ok=False)
        env = CountedMultiObjArenaEnv7CBis(GlobalSimLedger(), horizon=120)
        handle = probe_handles(env)[i]
        rng = np.random.default_rng(SEED + 3000 + i)
        obs, actions, cmds, returns = [], [], [], []

        def log(trial, theta):
            obs.append(trial.obs_seq)
            actions.append(trial.act_seq)
            cmds.append(theta)
            returns.append(float(trial.ep_reward))

        def closed(theta):
            nominal.sleep_consolidate(theta)
            nominal.reset_episode()
            trial = env.rollout_opaque(
                handle,
                nominal.act,
                rng,
                category="suite_c_wm_pretrain",
                on_step_feedback=nominal.on_step_feedback,
            )
            log(trial, theta)
            nominal.sleep_consolidate()

        closed(np.zeros(12, np.float32))
        cue = obs[0][0, 22:26]
        design = perturbations(rng, cue)
        knots = [_sample_blind_suite_c_spline(rng, cue) for _ in range(16)]
        for par in design:
            closed(par)
        for par in knots:
            result = env.rollout_opaque(
                handle, make_open_loop_spline_policy(par), rng, category="suite_c_wm_pretrain"
            )
            log(result, par)
        assert env.ledger.suite_c_wm_pretrain_episodes == 33
        assert env.ledger.suite_c_wm_pretrain_steps == 33 * 120
        tape = path / "sensory.npz"
        np.savez_compressed(tape, obs=np.stack(obs), actions=np.stack(actions), params=np.stack(cmds))
        rewards = path / "public_return.npy"
        np.save(rewards, np.array(returns, dtype=np.float64), allow_pickle=False)
        receipt = dict(returns=sha(rewards), index=i, training_model=h, data=sha(tape), ledger=asdict(env.ledger))
        (path / "seal.json").write_text(json.dumps(receipt, indent=2))
        print(i, os.getpid(), "33 trajectories", round(time.monotonic() - tick, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    args = p.parse_args()
    assert 0 <= args.start < args.stop <= N_EXPERIMENTS
    torch.set_num_threads(1)
    protect_rng(record, args.start, args.stop)

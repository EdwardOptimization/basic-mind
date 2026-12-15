"""Build disjoint, metered, public-only experience shards. No evaluation worlds here."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import (
    CountedMultiObjArenaEnv7CBis,
    OpaqueWorldHandle,
    build_infant_single_handles,
    build_suite_a_handles,
    build_suite_b_handles,
    build_suite_c_handles,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import GlobalSimLedger
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_trainer import (
    _discover_generic_waypoints_blackbox,
    make_blind_tactile_probe_policy,
    pretrain_frozen_five_senses_vision,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/native_embodied_brain_v4/phase7d3"
CACHE = RESULTS / "training_shards"
SEED = 9800
FULL, FLAT, UNC, VLA = ARMS = (
    "NativeBrain_V4_7D3_Full",
    "V4_Flat_NoSlowCortex_Abl",
    "V4_Unconstrained_NoInnate_Abl",
    "Static_ActionChunk_VLA_Baseline",
)


@dataclass(frozen=True)
class Experience:
    obs_seq: np.ndarray
    act_seq: np.ndarray
    ep_reward: float


def train_handles(env) -> tuple[list[OpaqueWorldHandle], ...]:
    return (
        build_infant_single_handles(env, seed=SEED + 11, n_worlds=24),
        build_suite_a_handles(env, seed=SEED + 22, n_worlds=24, tag="train"),
        build_suite_b_handles(env, seed=SEED + 33, n_worlds=16, tag="train"),
    )


def probe_handles(env):
    return [h for k in range(5) for h in build_suite_c_handles(env, seed=SEED + 100 * k, tag="vla_c")]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_experience(path, data):
    np.savez_compressed(
        path,
        obs=np.stack([out.obs_seq for out in data]),
        act=np.stack([out.act_seq for out in data]),
        r=np.array([out.ep_reward for out in data], dtype=np.float64),
    )
    print(path.name, len(data), "max", max(out.ep_reward for out in data), flush=True)


def read_experience(path):
    with np.load(path, allow_pickle=False) as d:
        return [Experience(o, a, float(r)) for o, a, r in zip(d["obs"], d["act"], d["r"], strict=True)]


def read_shard(arm, root=CACHE):
    folder = root / arm
    receipt = json.loads((folder / "ledger.json").read_text())
    assert receipt["arm"] == arm and receipt["seed"] == SEED
    assert all(sha(folder / k) == v for k, v in receipt["sha256"].items())
    return GlobalSimLedger(**receipt["ledger"])


def collect(arm, root=CACHE, device="cuda"):
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    env = CountedMultiObjArenaEnv7CBis(GlobalSimLedger(), horizon=120)
    if arm == "shared":
        trunk = pretrain_frozen_five_senses_vision(
            env, seed_pretrain=SEED, n_episodes=160, train_epochs=240, device=device
        )
        torch.save(trunk.cpu().state_dict(), folder / "vision.pt")
        rng = np.random.default_rng(SEED + 999)
        probes = [
            env.rollout_opaque(
                h, make_blind_tactile_probe_policy(env.horizon), rng, category="suite_c_wm_pretrain"
            )
            for h in probe_handles(env)
        ]
        save_experience(folder / "probe.npz", probes)
        assert env.ledger.blind_vision_pretrain_episodes == 160
        assert env.ledger.suite_c_wm_pretrain_episodes == 40
    else:
        assert arm in ARMS
        hi, ha, hb = train_handles(env)
        rng = np.random.default_rng(SEED + 1001)
        mu = None
        for handles, name, budget, segments, params in (
            (hi, "infant", 600, [(0, 2), (2, 4)], False),
            (ha, "multi", 576, [(0, 2), (2, 4)], True),
            (hb, "relay", 800, [(0, 2), (2, 3), (3, 4), (4, 5)], False),
        ):
            stream = rng if name != "relay" else np.random.default_rng(SEED + 1003)
            outs, mu = _discover_generic_waypoints_blackbox(
                env, handles, segments, budget, f"train:{arm}", stream, init_mu=mu if params else None
            )
            save_experience(folder / (name + ".npz"), outs)
            print("meter", asdict(env.ledger), time.perf_counter() - t, flush=True)
        assert env.ledger.arm_train_episodes == {arm: 1976}
    payload = dict(
        arm=arm,
        seed=SEED,
        ledger=asdict(env.ledger),
        seconds=time.perf_counter() - t,
        sha256={p.name: sha(p) for p in sorted(folder.iterdir())},
    )
    (folder / "ledger.json").write_text(json.dumps(payload, indent=2))
    print(payload, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["shared", *ARMS])
    args = parser.parse_args()
    collect(args.arm)

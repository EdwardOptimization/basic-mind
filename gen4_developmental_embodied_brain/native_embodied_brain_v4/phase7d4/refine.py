"""The 48 metered perturbation episodes for each native recipient. Outputs only public data."""

import argparse
from dataclasses import asdict
import json

import numpy as np
import torch
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import CountedMultiObjArenaEnv7CBis
from .budget import protect_rng
from .collect import CACHE, FULL, FLAT, UNC, read_shard, save_experience, sha
from .v4_7d4_trainer import CORE_SEED, unpack_brain


def refine(arm, root=CACHE):
    target = root / arm
    path = target / "first_sleep.pt"
    data = torch.load(path, weights_only=True, map_location="cpu")
    ag = unpack_brain(data["agent"])
    ledger = read_shard(arm, root)
    env = CountedMultiObjArenaEnv7CBis(ledger, horizon=120)
    from .collect import train_handles

    _, a, b = train_handles(env)
    pool = a + b
    rng = np.random.default_rng(CORE_SEED)
    runs = []
    for i in range(48):
        ag.reset_episode()
        ns = float(rng.uniform(0.02, 0.07))

        def policy(obs):
            jitter = rng.normal(0.0, ns, 4).astype(np.float32)
            return np.clip(ag.act(obs) + jitter, -1.0, 1.0)

        runs.append(
            env.rollout_opaque(
                pool[i % len(pool)],
                policy,
                rng,
                category=f"train:{arm}",
                on_step_feedback=ag.on_step_feedback,
            )
        )
        ag.sleep_consolidate()
    assert ledger.arm_train_episodes == {arm: 2024}
    save_experience(target / "refine.npz", runs)
    receipt = dict(ledger=asdict(ledger), initial=sha(path), tape=sha(target / "refine.npz"))
    (target / "refine.json").write_text(json.dumps(receipt, indent=2))
    print(arm, np.round([o.ep_reward for o in runs], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=(FULL, FLAT, UNC))
    who = p.parse_args().arm
    if (CACHE / who / "refine.npz").exists():
        raise FileExistsError(who)
    protect_rng(refine, who)

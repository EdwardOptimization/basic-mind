"""Fit the unmodified 7C-bis contact predictor and both blind priors on counted contacts."""

import time
from dataclasses import asdict

import torch

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import CountedMultiObjArenaEnv7CBis
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_trainer import pretrain_ban8b_pure_sensory_wm_and_priors
from .collect import CACHE, SEED, FULL, read_shard, sha
from .budget import backbone, protect_rng, state_copy
from .v4_7d1_trainer import unpack_brain


def build(root=CACHE):
    ledger = read_shard("shared", root)
    full_path = root / FULL / "learner.pt"
    agent = unpack_brain(torch.load(full_path, weights_only=True, map_location="cpu")["agent"])
    env = CountedMultiObjArenaEnv7CBis(ledger=ledger, horizon=120)
    # The original procedure copies the nominal agent and supplies its base encoder
    # for this collection pass. The held-out attempts use the calibrated recipient.
    ctx, wm, prior_c, prior_o, tape, metrics = pretrain_ban8b_pure_sensory_wm_and_priors(
        env,
        backbone(root),
        agent,
        seed_pretrain=SEED,
        n_world_sets=5,
        n_blind_closed_per_world=16,
        n_blind_open_per_world=16,
        wm_epochs=80,
        prior_epochs=42,
    )
    assert len(tape) == 1320 and ledger.suite_c_wm_pretrain_episodes == 1360
    print("WM", metrics, asdict(ledger), flush=True)
    return dict(
        ledger=asdict(ledger),
        stats=metrics,
        agent_sha256=sha(full_path),
        ctx_encoder=state_copy(ctx),
        world_model=state_copy(wm),
        prior_closed=state_copy(prior_c),
        prior_open=state_copy(prior_o),
    )


if __name__ == "__main__":
    torch.set_num_threads(16)
    path = CACHE / "shared/wm.pt"
    if path.exists():
        raise FileExistsError(path)
    start = time.monotonic()
    torch.save(protect_rng(build), path)
    print("elapsed", time.monotonic() - start, flush=True)

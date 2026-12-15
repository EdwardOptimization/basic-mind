"""Transform the counted physical shards once. Preserve no privileged simulator telemetry."""

from __future__ import annotations
import json
from dataclasses import asdict
import numpy as np
import torch

from .budget import GlobalSimLedger, merge_ledgers, protect_rng
from .collect import CACHE, FULL, read_shard, sha
from .contact_tape import N_EXPERIMENTS
from .sensory import shock, summary_features
from .v4_7d3_trainer import unpack_brain


@torch.no_grad()
def pack(root=CACHE):
    receipts = []
    shard = root / "shared"
    meters = [read_shard("shared", root)]
    model = root / FULL / "learner.pt"
    h = sha(model)
    vision = unpack_brain(
        torch.load(model, map_location="cpu", weights_only=True)["agent"]
    ).vision_encoder.cuda()
    with np.load(shard / "probe.npz", allow_pickle=False) as old:
        sensory, cmds = old["obs"], old["act"]
    xs, us, params = [], [], []
    for i in range(N_EXPERIMENTS):
        sub = shard / "contact" / f"{i:02d}"
        a = json.loads((sub / "seal.json").read_text())
        tape = sub / "sensory.npz"
        assert a["index"] == i and a["training_model"] == h and a["data"] == sha(tape)
        receipts.append(sha(sub / "seal.json"))
        meters.append(GlobalSimLedger(**a["ledger"]))
        with np.load(tape, allow_pickle=False) as raw:
            obs = torch.from_numpy(np.concatenate([raw["obs"], sensory[i : i + 1]], 0))
            act = torch.from_numpy(np.concatenate([raw["actions"], cmds[i : i + 1]], 0))
            intervention = torch.from_numpy(raw["params"][1:])
        flat = obs.flatten(0, 1).cuda()
        vis = torch.cat([vision.encode_features(s[:, 26:], s[:, 22:26]) for s in flat.split(512)])
        x = torch.cat([obs[..., :26], vis.cpu().view(*obs.shape[:2], 16)], -1)
        xs.append(x)
        us.append(act)
        params.append(intervention)
    ledger = merge_ledgers(*meters)
    assert ledger.suite_c_wm_pretrain_episodes == 1360 and ledger.suite_c_wm_pretrain_steps == 163200
    x, u, design = map(torch.stack, (xs, us, params))
    assert x.shape == (40, 34, 120, 42) and u.shape == (40, 34, 120, 4) and design.shape == (40, 32, 12)
    y = summary_features(x[:, :, 1:], shock(x[:, :, :-1], x[:, :, 1:]), x[:, :, 0, 22:26])
    print("Pure sensory records", x.shape, y.shape, ledger, flush=True)
    return dict(x=x, u=u, design=design, ledger=asdict(ledger), source_receipts=receipts, agent_sha256=h)


if __name__ == "__main__":
    path = CACHE / "shared" / "contacts.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.save(protect_rng(pack), path)

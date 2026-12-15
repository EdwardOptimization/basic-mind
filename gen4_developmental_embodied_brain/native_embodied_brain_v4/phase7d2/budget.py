"""Metered input to the four independent learners. The arena owns all physics counters."""

from collections import Counter
from dataclasses import asdict

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import GlobalSimLedger
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_trainer import _calibrate_postnatal_adapter
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import SpatialVision24x24Encoder
from .collect import CACHE, read_shard, read_experience


def merge_ledgers(*shards):
    totals = asdict(GlobalSimLedger())
    for current in shards:
        for key, val in asdict(current).items():
            if key == "shadow_max_external_contact_force_N":
                totals[key] = max(val, totals[key])
            elif isinstance(val, dict):
                totals[key] = dict(Counter(totals[key]) + Counter(val))
            else:
                totals[key] += val
    return GlobalSimLedger(**totals)


def backbone(root=CACHE):
    read_shard("shared", root)
    net = SpatialVision24x24Encoder()
    net.load_state_dict(torch.load(root / "shared/vision.pt", map_location="cpu", weights_only=True))
    net.freeze_five_senses_trunk()
    return net.eval()


def examples(arm, root=CACHE):
    ledger = read_shard(arm, root)
    data = [read_experience(root / arm / (s + ".npz")) for s in ("infant", "multi", "relay")]
    return ledger, data


def calibrated(encoder, experiences, seed, device):
    """Count real optimizer updates by tensor identity, then remove adapter gradients permanently."""
    targets = {id(p) for p in encoder.postnatal_calibration_parameters()}
    before = {k: p.detach().clone() for k, p in encoder.named_parameters() if id(p) not in targets}
    meter = Counter()

    def tick(opt, args, kwargs):
        meter.update(id(p) for group in opt.param_groups for p in group["params"] if id(p) in targets)

    hook = register_optimizer_step_post_hook(tick)
    try:
        loss = _calibrate_postnatal_adapter(
            encoder, experiences, steps=200, lr=1.2e-2, seed=seed, device=device
        )
    finally:
        hook.remove()
    assert set(meter) == targets and set(meter.values()) == {200}
    assert encoder.postnatal_param_count() <= 128
    assert all(torch.equal(before[n], p) for n, p in encoder.named_parameters() if n in before)
    encoder.requires_grad_(False).eval()
    return dict(steps=min(meter.values()), params=encoder.postnatal_param_count(), loss=loss)


def state_copy(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def protect_rng(fn, *args, **kwargs):
    """Fail on any ambient generator change, including the local CUDA device."""
    cpu = torch.random.get_rng_state()
    cuda = torch.cuda.get_rng_state_all()
    npr = np.random.get_state()
    result = fn(*args, **kwargs)
    assert torch.equal(cpu, torch.random.get_rng_state())
    assert all(torch.equal(x, y) for x, y in zip(cuda, torch.cuda.get_rng_state_all(), strict=True))
    assert all(np.array_equal(x, y) for x, y in zip(npr, np.random.get_state(), strict=True))
    return result

"""Build a tensor-only 3D training substrate. This module never imports an evaluator.

The cloud receives the exact stateless methods used locally, the tensor core, pre-encoded
C priors and state-response anchors from the *common* paid discovery trajectories.
No rooms, simulator, success labels, attempt handles or extra policy rollouts are needed.
"""

from __future__ import annotations
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import numpy as np
import torch

from . import v4_7d4_brain_agent as control
from . import sensory as senses
from . import planner
from . import genome
from .budget import protect_rng
from .collect import FULL, FLAT, UNC, CACHE, SEED, RESULTS, sha, read_shard
from .contact_tape import N_FIT
from .v4_7d4_trainer import unpack_brain

META = RESULTS / "meta"
INPUT = META / "inputs"


def public_code():
    """Transport only used inference methods, copied by value. No import-time VM dependencies."""
    source = inspect.getsource
    text = '''# Extracted by meta_export.public_code, with no simulator imports.
from __future__ import annotations
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from genome import DEFAULT
G = tuple(DEFAULT)
CELLS, ACT_DIM, FAST_CHAIN, SLOW_CHAIN = 3, 4, 36, 16
M, D_H, D_IMPACT, D_SUMMARY = 5, 96, 16, 34
'''
    for f in (control.limbs, control.fast_zero, control.incidence, control.efference, control.equilibrium, control.momentum_response,
              control.local_response, control.local_offset, control.event_latch, control.modulate,
              senses.free_coeff, senses.dynamic_coeff, senses.simultaneous,
              senses.dose_profile, senses.shock, senses.load_triplet, senses.motion_projection, senses.summary_features,
              senses.progress_score, senses.hazard_parts, senses.score_summary, senses.response_input,
              senses.pack_prediction, senses.drive_basis, planner.profile):
        text += "\n" + source(f)
    text += "\nclass Guard:\n" + source(control.InnateSpinalForceGuard.forward)
    text += "\nclass LearnedGate:\n" + source(control._BlackBoxMLPForceGate.forward)
    text += "\nclass Core:\n"
    for name in ("fast_state", "recur", "event_readout", "affinity", "infant", "spinal",
                 "motor_guard", "motor_features", "read_motor", "decision", "control_genes"):
        text += source(getattr(control.DevelopmentalFastSlowCore, name))
    text += "\nclass Recurrent:\n" + source(senses.ParallelRecurrence.tick)
    text += "\nclass Summary:\n" + source(planner.DreamPlanner.forecast_stats)
    return text


def bank_fit(raw, acts, stream):
    """Five bootstrapped local actuator-to-sensory Jacobians per trajectory family.

    The local deviation model is anchored at a measured high-return episode.
    Lasting departure from the observed tube is limited instead of extrapolating
    an unsupported visual/contact law. Only public input-output transitions are used.
    """
    z = raw[:, :, :22].astype(np.float64)
    prev = np.concatenate((z[:, :-1], acts[:, :-1]), -1)
    slope = []
    test_errors = []
    for _ in range(5):
        ids = stream.integers(len(z), size=len(z))
        keep = np.setdiff1d(np.arange(len(z)), ids)
        x = prev[ids].reshape(-1, 26)
        y = z[ids, 1:].reshape(-1, 22)
        mean_x, mean_y = x.mean(0), y.mean(0)
        x -= mean_x
        y -= mean_y
        beta = np.linalg.solve(x.T @ x + np.eye(26) * .75, x.T @ y)
        pred = (prev[keep] - mean_x) @ beta + mean_y
        test_errors.append(float(np.square(pred - z[keep, 1:]).mean()))
        slope.append(beta)
    return np.stack(slope), test_errors


def group(agent, folder, seed, name):
    with np.load(folder / (name + ".npz"), allow_pickle=False) as d:
        x, u, r = d["obs"], d["act"], d["r"]
    rng = np.random.default_rng(seed)
    beta, err = bank_fit(x, u, rng)
    # Only the phase-consistent discovery subset is retained by the original collector.
    elite = np.flatnonzero(r >= (8. if name == "relay" else 4.))
    keep = rng.choice(elite, size=32, replace=False)
    t = torch.from_numpy(x[keep]).flatten(0, 1)
    latent = torch.cat([agent.vision_encoder.encode_features(b[:, 26:], b[:, 22:26])
                        for b in t.split(256)], 0)
    z = torch.cat((t[..., :26], latent), -1).view(len(keep), 120, 42)
    return (z, torch.from_numpy(u[keep]), torch.from_numpy(beta)), dict(
        retained=len(r), anchors=keep.tolist(), out_of_bag_one_step_mse=err)


def sample_c(model, record):
    x, u = record["x"][:N_FIT, 0], record["u"][:N_FIT, 0]
    ctx = senses.SensoryContext()(x, u)
    pc = senses.BlindPrior()
    pc.load_state_dict(model["prior_closed"])
    net = senses.ContactEnsemble()
    net.load_state_dict(model["world_model"])
    wm = net.start(ctx, x[:, 0])
    inputs = {name: obj for name, obj in vars(wm).items() if torch.is_tensor(obj)}
    for key in net.heads[0].horizon.state_dict():
        inputs["hh." + key] = torch.stack([m.horizon.state_dict()[key] for m in net.heads])
    inputs["lo"], inputs["hi"], inputs["std"] = pc.support(ctx)
    inputs["pc"] = pc(ctx)
    inputs["risk_law"] = pc.risk_law
    return inputs


@torch.no_grad()
def generate(dest):
    dest.mkdir(parents=True, exist_ok=False)
    code = public_code()
    compile(code, "operators.py", "exec")
    (dest / "operators.py").write_text(code)
    for name in ("genome.py", "meta_worker.py"):
        shutil.copyfile(Path(__file__).with_name(name), dest / name)
    for arm in (FULL, FLAT, UNC):
        read_shard(arm)
        for group_name in ("infant", "multi", "relay"):
            assert sha(CACHE / arm / (group_name + ".npz")) == sha(CACHE / FULL / (group_name + ".npz"))
    read = lambda p: torch.load(p, weights_only=True, map_location="cpu")
    policy = read(CACHE / FULL / "learner.pt")["agent"]
    agent = unpack_brain(policy)
    common = CACHE / "shared"
    model, clips = read(common / "wm.pt"), read(common / "contacts.pt")
    assert model["contacts_sha256"] == sha(common / "contacts.pt")
    c = sample_c(model, clips)
    tensors, receipts = [], {}
    for i, panel in enumerate(("infant", "multi", "relay")):
        values, receipts[panel] = group(agent, CACHE / FULL, SEED + 12000 + i, panel)
        tensors.append(values)
    data = dict(core=policy["core"], c=c,
                windows=[torch.stack(t) for t in zip(*tensors, strict=True)])
    torch.save(data, dest / "policy_and_dynamics.pt")
    check = read(dest / "policy_and_dynamics.pt")
    assert torch.equal(check["c"]["ctx"], c["ctx"])
    assert all(torch.isfinite(t).all() for t in check["windows"])
    receipts.update(observed_daily_budget=3384, extra_episodes=0,
                    physical_contacts=int(clips["x"].shape[0] * clips["x"].shape[1]),
                    proposal_contexts=N_FIT,
                    source={str(p.relative_to(CACHE)): sha(p)
                            for p in [CACHE / FULL / "learner.pt", common / "wm.pt", common / "contacts.pt"]})
    (dest / "exposures.json").write_text(json.dumps(receipts, indent=2))
    print("First-stage observations and Jacobians", receipts, flush=True)
    (dest / "inputs.sha256").write_text("".join(
        f"{sha(p)}  {p.name}\n" for p in sorted(dest.iterdir()) if p.is_file()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    protect_rng(generate, INPUT)

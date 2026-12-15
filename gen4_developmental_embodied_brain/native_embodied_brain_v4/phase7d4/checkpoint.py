"""Portable, tensor/primitive-only 7D-4 checkpoint with auditable training counters."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import torch
import numpy as np
from .genome import decode
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import GlobalSimLedger
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_trainer import Phase7CBisTrainedSuite
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import (
    SpatialVision24x24Encoder,
)
from .sensory import SensoryContext, ContactEnsemble, BlindPrior
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vla_baseline import StaticActionChunkVLA7CBis
from .budget import merge_ledgers
from .collect import ARMS, FULL, FLAT, UNC, VLA, CACHE, RESULTS, read_shard, sha
from .v4_7d4_trainer import GROWTH, unpack_brain, same_tensors, fingerprint

MODEL = RESULTS / "v4_7d4_models.pt"
DAY = ("day1_ungrown", "day1_conserved", "day1_bridge_only", "day1_full_unconstrained")
NATIVE = ("full", "flat", "unconstrained")
TRUNK = tuple(
    f"{m}.{field}" for m in ("conv1", "conv2", "intent_film", "proj") for field in ("weight", "bias")
)
FORMAT = "phase7d4_weights_only_v1"


def safe(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


def validate(blob):
    assert blob["format"] == FORMAT
    dna = blob["gene"]
    assert tuple(dna.shape) == (32,) and dna.dtype == torch.int8
    assert dna.tolist() == blob["train_stats"]["meta"]["gene"]
    expr = torch.from_numpy(decode(dna.numpy()))
    assert expr.tolist() == blob["train_stats"]["meta"]["decoded"]
    for name in NATIVE + DAY:
        assert torch.equal(expr, blob[name]["core"]["genome"])
    ref = blob["vision_base"]
    for k in TRUNK:
        assert torch.equal(ref[k], blob["vla"]["vision_encoder." + k])
        for name in NATIVE + DAY:
            assert torch.equal(ref[k], blob[name]["vision"][k]), (name, k)
    assert blob["train_stats"]["wm_pretrain"]["n_ensemble"] == 5
    law = blob["prior_closed"]["risk_law"]
    assert torch.equal(law, blob["prior_open"]["risk_law"])
    assert law.shape == (3,2,16,6) and law.isfinite().all() and (law[2]>=0.).all()
    assert blob["world_model"]["inverse"].shape == (4,7)
    assert blob["train_stats"]["wm_pretrain"]["training_contacts"] == 1122
    for name in NATIVE:
        core = blob[name]["core"]
        assert core["response"].shape == (4, 3, 4) and core["admittance"].shape == (3, 3)
        assert all(bool(v.isfinite().all()) for v in core.values())
    for name in NATIVE + ("vla",):
        stats = blob["train_stats"][name]
        assert stats["calibration"]["steps"] == 200
        assert stats["calibration"]["params"] == 128
        if name != "vla":
            assert stats["infant_hash_at_end_stage1"] == stats["infant_hash_at_end_stage2"]
            assert stats["relay_intact_after_probes"]
    for name in ("full", "flat", *DAY):
        for key, v in blob["day1_ungrown"]["core"].items():
            if key.startswith(
                (
                    "aim.",
                    "hand.",
                    "predict.",
                    "mlp_gate.",
                    "spinal_guard.",
                    "plant",
                    "guard_axis_logits",
                    "use_innate_flag",
                    "use_mlp_flag",
                )
            ):
                assert torch.equal(blob[name]["core"][key], v), (name, key)
    for name in NATIVE + DAY:
        assert same_tensors(blob["full"]["vision"], blob[name]["vision"])
    assert blob["flat"]["h_slow_active"] == 0 and blob["full"]["h_slow_active"] == 48
    assert blob["day1_ungrown"]["h_slow_active"] == 0
    assert all(blob[n]["h_slow_active"] == 48 for n in DAY[1:])
    assert not blob["unconstrained"]["use_innate_guard"]
    assert all(blob[name]["use_innate_guard"] for name in ("full", "flat", *DAY))
    led = GlobalSimLedger(**blob["training_ledger"])
    assert led.policy_exposure_by_arm() == {a: 3384 for a in ARMS}
    assert led.arm_train_episodes == {FULL: 2024, FLAT: 2024, UNC: 2024, VLA: 3384}
    assert led.arm_train_steps == {k: 120 * v for k, v in led.arm_train_episodes.items()}
    assert led.suite_c_wm_pretrain_episodes == 1360 and led.suite_c_wm_pretrain_steps == 163200
    assert led.blind_vision_pretrain_episodes == 160 and led.blind_vision_pretrain_steps == 19200
    assert led.uncounted_probe_episodes == led.empty_hand_shadow_episodes == led.real_eval_episodes == 0


def assemble(root=CACHE):
    """Build from the just-trained shards only. Keep real simulation budgets additive."""
    shards = [read_shard(arm, root) for arm in ARMS]
    assert all(s.arm_train_episodes == {n: 1976} for s, n in zip(shards, ARMS, strict=True))
    read_shard("shared", root)
    manifests = {n: json.loads((root / n / "ledger.json").read_text()) for n in ARMS}
    assert len({json.dumps(m["sha256"], sort_keys=True) for m in manifests.values()}) == 1
    wm = safe(root / "shared/wm.pt")
    assert wm["contacts_sha256"] == sha(root / "shared/contacts.pt")
    assert wm["agent_sha256"] == sha(root / FULL / "learner.pt")
    agents = {
        name: safe(root / n / "learner.pt") for name, n in zip((*NATIVE, "vla"), ARMS, strict=True)
    }
    ledger = merge_ledgers(
        *(GlobalSimLedger(**a["ledger"]) for a in agents.values()), GlobalSimLedger(**wm["ledger"])
    )
    stats = {k: a["stats"] for k, a in agents.items()}
    stats.update(
        symmetric_policy_exposure_episodes_per_arm=3384,
        suite_c_budget_matched=1360,
        discovery_sha256=manifests[FULL]["sha256"],
        wm_pretrain=wm["stats"],
    )
    payload = dict(
        format=FORMAT,
        vision_base=safe(root / "shared/vision.pt"),
        training_ledger=asdict(ledger),
        train_stats=stats,
        vla=agents["vla"]["model"],
    )
    payload.update({k: wm[k] for k in ("ctx_encoder", "world_model", "prior_closed", "prior_open")})
    payload.update({name: agents[name]["agent"] for name in NATIVE})
    payload.update(
        {name: agents["full"]["day1"][key] for name, key in zip(DAY, ("ungrown", *GROWTH), strict=True)}
    )
    meta = root.parent / "meta"
    stats["meta"] = json.loads((meta / "evolution.json").read_text())
    dna = np.fromfile(meta / "G3D.i8", dtype=np.int8)
    payload["gene"] = torch.from_numpy(dna)
    expr = torch.from_numpy(decode(dna))
    # One transcribed genotype for all recipients. Do not update an acquired synapse.
    for name in NATIVE + DAY:
        payload[name]["core"]["genome"] = expr.clone()
    validate(payload)
    return payload


def materialize(blob):
    """Strict state loading into clean recipients. The checkpoint is self-contained."""
    validate(blob)

    def instantiate(net, key):
        net.load_state_dict(blob[key], strict=True)
        return net.cpu().eval()

    vis = instantiate(SpatialVision24x24Encoder(), "vision_base").requires_grad_(False)
    vla = instantiate(StaticActionChunkVLA7CBis(SpatialVision24x24Encoder()), "vla")
    vla.vision_encoder.requires_grad_(False)
    models = {k: unpack_brain(blob[k]) for k in (*NATIVE, *DAY)}
    for name in NATIVE:
        trained = models[name].core.infant_parameter_snapshot()
        assert fingerprint(trained) == blob["train_stats"][name]["infant_hash_at_end_stage1"]
    return Phase7CBisTrainedSuite(
        vision_encoder_base=vis,
        ctx_encoder=instantiate(SensoryContext(), "ctx_encoder"),
        world_model=instantiate(ContactEnsemble(), "world_model"),
        prior_closed=instantiate(BlindPrior(), "prior_closed"),
        prior_open=instantiate(BlindPrior(), "prior_open"),
        vla_agent=vla,
        **{name + "_agent": ag for name, ag in models.items()},
        day1_growth_audit=blob["train_stats"]["full"]["single_factor_day1"],
        train_stats=blob["train_stats"],
    )


def freeze(path=MODEL, root=CACHE):
    blob = assemble(root)
    materialize(blob)
    with Path(path).open("xb") as f:
        torch.save(blob, f)
    check = safe(path)
    validate(check)
    for name in ("vision_base", "vla", "ctx_encoder", "world_model", "prior_closed", "prior_open"):
        assert same_tensors(check[name], blob[name])
    for name in NATIVE + DAY:
        for key in ("core", "vision"):
            assert same_tensors(check[name][key], blob[name][key])
    return blob


def load_phase7d4_checkpoint(path=MODEL):
    return materialize(safe(path))

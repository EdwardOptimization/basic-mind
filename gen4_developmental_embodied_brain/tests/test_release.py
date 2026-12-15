"""Pytest wrapper for `gen4_developmental_embodied_brain` isolated release verification."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import verify_release as vr


def test_no_external_imports_and_frozen_code_pins():
    res = vr.check_1_no_external_imports_and_frozen_code_pins()
    assert res["external_leaks"] == 0 and res["pinned_code_files"] == 51


def test_checkpoints_g3d_compression_and_dual_gpu_ancestry():
    res = vr.check_2_checkpoints_g3d_compression_and_dual_gpu_ancestry()
    assert res["g3d_bytes"] == 32
    assert res["core_scalars"] == 108445
    assert res["compression_ratio"] > 3388.0
    assert res["dual_gpu_overlap_disagreements"] == 0


def test_live_mujoco_world_model_and_closed_loop_shadow_parity():
    res = vr.check_4_live_mujoco_world_model_and_closed_loop_shadow_parity()
    assert all(res.values())


def test_five_generation_scoreboard_replays_and_honest_lifecycle_ledger():
    res = vr.check_5_five_generation_scoreboard_replays_and_honest_lifecycle_ledger()
    assert res["replay_digests_zero_diff"] == 3703
    assert res["honest_attempt1_audit_present"] is True


def test_phase8a_fresh_264world_causal_dissection():
    res = vr.check_6_phase8a_fresh_264world_causal_dissection()
    assert res["fresh_worlds"] == 264
    assert res["blind_peg_matched_vs_mismatched"] == "48/48 -> 0/48"
    assert res["replay_zero_diff_substeps"] == 898560

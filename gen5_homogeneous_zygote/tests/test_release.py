"""Pytest wrapper for `gen5_homogeneous_zygote` isolated release verification."""
from __future__ import annotations

from pathlib import Path
import os
import sys

_P95_LIM_NS = 5_000_000 if os.environ.get("CI") == "true" else 1_500_000

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import verify_release as vr


def test_no_external_imports_and_frozen_pins():
    res = vr.check_1_no_external_imports_and_frozen_pins()
    assert res["pinned_inputs_verified"] == 40 and res["g_bytes"] == 16


def test_dual_gpu_pedigree_and_overlap_replay():
    res = vr.check_2_dual_gpu_pedigree_and_overlap_replay()
    assert res["selection_births"] == 12_582_912
    assert res["overlap_births"] == 1_572_864


def test_live_cpp17_kernel_latency_and_mujoco_apparatus():
    res = vr.check_3_live_cpp17_kernel_latency_and_mujoco_apparatus()
    assert res["unit_ok"] and res["mujoco_apparatus_ok"]
    assert max(res["p95_us"]) < 1500.0


def test_honest_falsification_and_replay_ledger():
    res = vr.check_5_honest_falsification_and_replay_ledger()
    assert res["criterion_7_2"] is False
    assert res["holm_passed"] == "8/39"
    assert res["division_checks_all_negative"] == 856_403
    assert res["three_independent_16worker_replays_zero_diff"] is True


def test_phase8b2_continuous_2d_sensory_closure_and_shortcut_audit():
    res = vr.check_6_phase8b2_continuous_2d_sensory_closure_and_shortcut_audit()
    assert res["selection_births"] == 37_748_736
    assert res["replay_different_bytes"] == 0
    assert max(res["p95_ns"]) < _P95_LIM_NS


def test_phase8b12_2d_foundation_positive_graduation():
    res = vr.check_7_phase8b12_2d_foundation_positive_graduation()
    assert res["science_conjunction"] is True
    assert res["selection_births"] == 50_331_648
    assert res["replay_different_bytes"] == 0
    assert max(res["p95_ns"]) < _P95_LIM_NS


def test_phase8c_256cell_scaling_law_and_natural_vs_multiscale():
    res = vr.check_8_phase8c_256cell_scaling_law_and_natural_vs_multiscale()
    assert res["science_conjunction"] is True
    assert res["required_passed"] == "58/58 (77/101 Holm)"
    assert res["replay_different_bytes"] == 0
    assert max(res["p95_256cell_ns"]) < _P95_LIM_NS


def test_phase8d_zero_shot_cross_physics_transfer_and_b2a_anatomy():
    res = vr.check_9_phase8d_zero_shot_cross_physics_transfer_and_b2a_anatomy()
    assert res["criterion_7_2"] is False
    assert res["mujoco_substeps"] == 13_152_265
    assert res["replay_different_bytes"] == 0
    assert res["p95_256cell_ns"] < _P95_LIM_NS


def test_phase9a_crutch_diagnostic_and_honest_falsification():
    res = vr.check_10_phase9a_crutch_diagnostic_and_honest_falsification()
    assert res["science_conjunction"] is False
    assert res["nosigned_ablation_delta_solo"] < -400_000.0
    assert res["replay_different_bytes"] == 0
    assert res["p95_256cell_ns"] < _P95_LIM_NS


def test_phase9b_crutch_free_2x2_and_alignment_bottleneck_audit():
    res = vr.check_11_phase9b_crutch_free_2x2_and_alignment_bottleneck_audit()
    assert res["science_conjunction_2d"] is False and res["external_authorized"] is False
    assert res["replay_different_bytes"] == 0
    assert res["p95_1024cell_ns"] < _P95_LIM_NS


def test_phase9c_open_water_self_alignment_and_reef_ceiling_audit():
    res = vr.check_12_phase9c_open_water_self_alignment_and_reef_ceiling_audit()
    assert res["science_conjunction_2d"] is False and res["external_authorized"] is False
    assert res["openwater_reward_free_aligned"].startswith("1021/1024")
    assert res["replay_different_bytes"] == 0
    assert res["p95_1024cell_ns"] < _P95_LIM_NS


def test_phase10a_tidal_world_conservation_and_zero_weight_internal_audit():
    res = vr.check_13_phase10a_tidal_world_conservation_and_zero_weight_internal_audit()
    assert res["science_conjunction_2d"] is False
    assert res["history_horizon_gates"].startswith("12/12")
    assert res["openwater_reward_free_aligned"].startswith("1024/1024")
    assert res["replay_different_bytes"] == 0
    assert res["p95_1024cell_ns"] < _P95_LIM_NS


def test_phase10b_advective_plume_and_live_internal_synapse_audit():
    res = vr.check_14_phase10b_advective_plume_and_live_internal_synapse_audit()
    assert res["science_conjunction_2d"] is False
    assert res["history_horizon_gates"].startswith("14/14")
    assert res["internal_edges_nonzero"].startswith("184831/184831")
    assert res["barren_desert_cells"] < 3.0
    assert res["replay_different_bytes"] == 0
    assert res["p95_1024cell_ns"] < _P95_LIM_NS


def test_phase10c_baffled_tidal_audit_and_feedback_quantization_diagnosis():
    res = vr.check_15_phase10c_baffled_tidal_audit_and_feedback_quantization_diagnosis()
    assert res["science_conjunction_2d"] is False
    assert res["selection_births"] == 655_360
    assert res["openwater_reward_free_aligned"].startswith("1024/1024")
    assert res["returning_edges_1024"] > 100.0
    assert res["returning_nonzero_output_fraction_1024"] < 0.01
    assert res["replay_different_bytes"] == 0
    assert res["p95_1024cell_ns"] < _P95_LIM_NS


def test_phase11a_covariant_multiload_and_feedback_impedance_audit():
    res = vr.check_16_phase11a_covariant_multiload_and_feedback_impedance_audit()
    assert res["science_conjunction_2d"] is False
    assert res["selection_births"] == 491_520
    assert res["openwater_reward_free_aligned"].startswith("1023/1024")
    assert res["replay_different_bytes"] == 0
    assert res["p95_1024cell_ns"] < _P95_LIM_NS








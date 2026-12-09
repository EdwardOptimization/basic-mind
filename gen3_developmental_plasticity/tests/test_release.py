"""Pytest wrapper over the isolated release verification suite (`scripts/verify_release.py`)."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import verify_release as vr


def test_no_parent_imports():
    res = vr.check_1_no_parent_imports()
    assert res["external_leaks"] == 0 and res["checked_py_files"] >= 25


def test_ast_lines_and_rng():
    res = vr.check_2_ast_lines_and_rng()
    assert res["phase6d_global_torch_manual_seed"] == 0


def test_bans_4_and_6abc():
    res = vr.check_3_bans_4_and_6abc()
    assert res["obs_dim"] == 166 and res["chamfer_force_N"] > 1.0


def test_ban6d_zero_shock_growth_and_graft():
    res = vr.check_4_ban6d_zero_shock_growth_and_graft()
    assert max(res.values()) <= 1e-6


def test_zero_collision_shadow():
    res = vr.check_5_zero_collision_shadow()
    assert res["rigs_tested"] == 6 and res["max_ext_contact_force_N"] == 0.0


def test_o12_orthogonal_invariance():
    res = vr.check_6_o12_orthogonal_invariance()
    for k in ("rot_det_pos1", "ref_det_neg1"):
        assert max(res[k].values()) <= 1e-5


def test_sha256_weights_only_and_figures():
    res = vr.check_7_sha256_weights_only_and_figures()
    assert res["weights_only_checkpoints"] == 46 and res["figures"] == 4


def test_recompute_archived_json_summaries():
    res = vr.check_8_recompute_archived_json_summaries()
    assert res["6d1_shadow_succ_dmg"] == [16, 19]
    assert res["6d2b_sleep_graft_combined"] == 73
    assert res["6abis_rollouts_per_arm"] == 62421


def test_live_mujoco_smoke_replay():
    res = vr.check_9_live_mujoco_smoke_replay()
    assert res["legacy_models_with_real_wrist"] == 6
    assert res["drawer_normal_smoke_success"] is True
    assert res["bayonet_smoke_success"] is True

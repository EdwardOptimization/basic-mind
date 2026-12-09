"""
One-command deterministic release verification for `lifelong-plasticity-adapt`.
Safe under `python3 -O` (uses explicit RuntimeError checks, never relies on `assert`).
"""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import sys
import numpy as np
import torch
import mujoco

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lifelong_plasticity.coupled_spatial_crucible_env import (
    CoupledSpatialCrucibleEnv,
    SPATIAL_REGIMES,
    build_spatial_mjcf,
)
from lifelong_plasticity.prototype5_tensor_plasticity import NominalJacobianNet, SpatialSlowBaseMLP
from lifelong_plasticity.prototype6_endogenous_meta import EpistemicNoveltyHead, TwinSensoryPredictor
from lifelong_plasticity.prototype9_grand_slam import (
    P9Config,
    Phase3GrandSlamModulator,
    Proto9GrandSlamLifelongNet,
)
from lifelong_plasticity.run_prototype9_benchmark import _conjugate_p9_policy_to_rotated
from lifelong_plasticity.train_prototype6_outcome_es import sample_p6_meta_training_worlds


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def verify_ast_and_line_budget() -> None:
    p9_path = ROOT / "lifelong_plasticity" / "prototype9_grand_slam.py"
    src = p9_path.read_text(encoding="utf-8")
    n_lines = len(src.splitlines())
    _check(n_lines <= 500, f"prototype9_grand_slam.py has {n_lines} lines > 500")

    tree = ast.parse(src)
    # Ban 1 & Ban 2: zero loads of y_err_next or step_idx anywhere in file
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ("y_err_next", "step_idx"):
            _check(isinstance(node.ctx, ast.Del), f"Forbidden access to {node.id} at line {node.lineno}")
        # Ban 1: no integer physical-axis indexing on y_next, y_dot, u_cmd, u_base
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id in ("y_next", "y_dot", "u_cmd", "u_base"):
                raise RuntimeError(f"Forbidden axis indexing on {node.value.id} at line {node.lineno}")

    _check("self._wake_hipp_buf.clear()" in src, "Ban 4: sleep_consolidate must clear _wake_hipp_buf")
    print(f"[PASS] AST Anti-Crutch Bans 1-4 & line budget ({n_lines} <= 500 lines)")


def verify_ban3_provenance() -> None:
    res_dir = ROOT / "results" / "lifelong_plasticity"
    ckpt = torch.load(res_dir / "prototype9_meta_modulator.pt", map_location="cpu", weights_only=True)
    prov_file = json.loads((res_dir / "prototype9_meta_modulator_provenance.json").read_text(encoding="utf-8"))
    _check(ckpt["provenance"] == prov_file, "Checkpoint embedded provenance != sidecar JSON")
    _check(prov_file["uniform_random_visuals_all_worlds"] is True, "Ban 3 requires uniform random visuals")
    _check(prov_file["uses_w_star"] is False and prov_file["uses_class_labels"] is False, "Ban 3 flags violated")

    raw_worlds = sample_p6_meta_training_worlds(
        seed=int(prov_file["train_seed"]),
        n_worlds=int(prov_file["n_worlds"]),
        exclude_families=tuple(prov_file["exclude_families"]),
    )
    fam_counts = {}
    spec_lines = []
    for sp, kd in raw_worlds:
        fam_counts[kd] = fam_counts.get(kd, 0) + 1
        spec_lines.append(
            f"{kd}:{sp.motor_matrix}:{sp.ee_payload_mass:.4f}:{sp.ee_payload_offset}:"
            f"{sp.block_mass:.4f}:{sp.block_friction:.4f}:{sp.crush_force_limit:.4f}"
        )
    digest = hashlib.sha256("\n".join(spec_lines).encode()).hexdigest()
    _check(digest == prov_file["world_specs_sha256"], f"SHA-256 mismatch: {digest} != {prov_file['world_specs_sha256']}")
    _check("load" not in fam_counts and "compound" not in fam_counts, f"Excluded families leaked: {fam_counts}")

    mod = Phase3GrandSlamModulator()
    mod.load_state_dict(ckpt["g_psi_heldout_load"])
    n_params = sum(p.numel() for p in mod.parameters())
    _check(n_params == prov_file["param_count"], f"Param count mismatch: {n_params} != {prov_file['param_count']}")
    print(f"[PASS] Ban 3 checkpoint provenance & SHA-256 ({digest[:16]}..., {n_params} params, 0 load/compound)")


def verify_json_summary_exact() -> None:
    p9 = json.loads((ROOT / "results" / "lifelong_plasticity" / "prototype9_grand_slam_results.json").read_text(encoding="utf-8"))
    per_seed = p9["per_seed"]
    _check(len(per_seed) == 5, f"Expected 5 seeds, got {len(per_seed)}")
    for mname, s_rec in p9["summary"].items():
        for src_k, dst_k, dec in [
            ("p1_h90", "p1_h90_mean", 4),
            ("p1_h60", "p1_h60_mean", 4),
            ("p2_frag_ok", "p2_frag_ok_mean", 4),
            ("p2_frag_cr", "p2_frag_cr_mean", 4),
            ("p2_frag_cf", "p2_frag_cf_mean", 3),
            ("p2_frag_imp5ms", "p2_frag_imp5ms_mean", 4),
            ("p4_oof_all", "p4_oof_all_mean", 4),
            ("p4_oof_lc", "p4_oof_lc_mean", 4),
            ("p4_ufr_ok", "p4_ufr_ok_mean", 4),
            ("p4_ufr_cr", "p4_ufr_cr_mean", 4),
            ("p5_disguise", "p5_disguise_mean", 4),
        ]:
            vals = [rec["methods"][mname][src_k] for rec in per_seed]
            expected = round(float(np.mean(vals)), dec)
            _check(abs(expected - s_rec[dst_k]) <= 1e-9, f"{mname}.{dst_k}: {expected} != {s_rec[dst_k]}")
    print("[PASS] 5-seed Prototype 9 JSON summary recomputed with zero error")


def verify_env_sleep_and_conjugation() -> None:
    env_def = CoupledSpatialCrucibleEnv(seed=1)
    _check(abs(env_def.init_clearance - 0.072) < 1e-12, "Default init_clearance 0.072 must be preserved")

    env_u = CoupledSpatialCrucibleEnv(seed=8100, horizon=30, rotate_channels=False, init_clearance=0.088)
    env_r = CoupledSpatialCrucibleEnv(seed=8100, horizon=30, rotate_channels=True, rotation_seed=15877, init_clearance=0.088)

    torch.manual_seed(42)
    base = SpatialSlowBaseMLP().eval()
    jnet = NominalJacobianNet().eval()
    twin = TwinSensoryPredictor().eval()
    nov = EpistemicNoveltyHead(seed=42).eval()
    ckpt = torch.load(ROOT / "results" / "lifelong_plasticity" / "prototype9_meta_modulator.pt", map_location="cpu", weights_only=True)
    mod = Phase3GrandSlamModulator().eval()
    mod.load_state_dict(ckpt["g_psi_heldout_load"])

    pol_u = Proto9GrandSlamLifelongNet(base, jnet, twin, nov, mod, cfg=P9Config(use_wake_sleep=True, use_rem_dreams=True), seed=42)
    sp = SPATIAL_REGIMES["B_ActuatorCrossMix"]
    m_u = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp)); d_u = mujoco.MjData(m_u)
    m_r = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp)); d_r = mujoco.MjData(m_r)
    v = env_u.vis_protos["B_ActuatorCrossMix"]

    # Record Wake + Sleep -> verify buf == 0
    pol_u.reset_episode()
    out_w = env_u.rollout_spec(sp, m_u, d_u, v, pol_u.act, np.random.default_rng(100), on_step_feedback=pol_u.on_step_feedback)
    _check(out_w.contact_impulse_5ms >= 0.0, "contact_impulse_5ms must be non-negative")
    pol_u.record_wake_episode(out_w.obs_seq, out_w.peak_contact_force, out_w.crushed, True)
    pol_u.sleep_consolidate()
    _check(pol_u.active_wake_buffer_size() == 0, "Ban 4: wake buffer must be 0 after Sleep")

    # Conjugate post-Sleep controller and verify BOTH open-loop exact algebra (< 1e-4) & closed-loop match
    pol_r = _conjugate_p9_policy_to_rotated(pol_u, env_r.R_prop, env_r.R_act, env_r.R_task)
    pol_u.reset_episode(); pol_r.reset_episode()
    ou = env_u.rollout_spec(sp, m_u, d_u, v, pol_u.act, np.random.default_rng(200), on_step_feedback=pol_u.on_step_feedback)
    or_ = env_r.rollout_spec(sp, m_r, d_r, v, pol_r.act, np.random.default_rng(200), on_step_feedback=pol_r.on_step_feedback)
    max_cl_err = float(np.max(np.abs(ou.act_seq - (env_r.R_act.T @ or_.act_seq.T).T)))
    _check(max_cl_err < 1e-2 and ou.success == or_.success, f"Closed-loop conjugated mismatch: err={max_cl_err:.3e}")

    # Direct open-loop action check on identical rotated observation
    pol_u.reset_episode(); pol_r.reset_episode()
    obs_u0 = ou.obs_seq[0]
    obs_r0 = np.concatenate([env_r.R_prop @ obs_u0[: env_u.PROP_DIM], obs_u0[env_u.PROP_DIM :]])
    u_u0 = pol_u.act(obs_u0, 0)
    u_r0 = env_r.R_act.T @ pol_r.act(obs_r0, 0)
    open_err = float(np.max(np.abs(u_u0 - u_r0)))
    _check(open_err < 1e-4, f"Open-loop conjugation algebra error too large: {open_err:.3e}")

    # Verify standalone 2-DoF Contact Crucible + bundled LHBMCoreV2 import cleanly
    from lifelong_plasticity.contact_crucible_env import ContactCrucibleEnv
    from fast_track.lhbm_v2.lhbm_core_v2 import LHBMCoreV2
    _check(ContactCrucibleEnv is not None and LHBMCoreV2 is not None, "2-DoF imports failed")
    print(f"[PASS] Env clearance=0.072 default, Sleep buf==0, & exact post-Sleep conjugation (open={open_err:.2e}, closed={max_cl_err:.2e})")


def verify_figures_and_docs() -> None:
    for rel in [
        "README.md",
        "docs/TECHNICAL_REPORT.md",
        "docs/AUDIT_AND_EVOLUTION.md",
        "docs/BENCHMARK_SPEC.md",
        "figures/fig1_paradigm_comparison.png",
        "figures/fig2_safety_vs_oof_evolution.png",
        "figures/fig3_wakesleep_rem_ablation.png",
        "figures/fig4_fragile_force_and_gates.png",
    ]:
        p = ROOT / rel
        _check(p.exists() and p.stat().st_size > 100, f"Missing or empty release artifact: {rel}")
    print("[PASS] All 4 figures and 4 documentation artifacts present")


def main() -> None:
    verify_ast_and_line_budget()
    verify_ban3_provenance()
    verify_json_summary_exact()
    verify_env_sleep_and_conjugation()
    verify_figures_and_docs()
    print("\nALL RELEASE VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

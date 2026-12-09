"""
One-command isolated verification suite for `developmental-plasticity-adapt`.

Verifies 9 release invariants directly via live execution (ZERO external parent-repo imports):
  1. Zero parent-directory external import leaks across every `.py` file.
  2. Strict `(0, 0, 0, 0)` AST (`If, IfExp, Compare, BoolOp`) & physical line caps on V2 & V3 online loops,
     plus zero global `torch.manual_seed` calls in `developmental_v3/phase6d/`.
  3. Ban 4 (sleep buffer wipe == 0), Ban 6a/b/c (166D zero `task_cue`, zero `damaged_t` callback,
     zero outcome booleans in `rehearse()`, `geom_bodyid` full-subtree contact telemetry incl. chamfers).
  4. Ban 6d (`<= 1e-6` open-loop zero-shock growth `WidthMitosis` / `SlowHierarchyStack` / `grow_zero_shock_6d2`
     & zero-shock `graft_torque_wrist_organ`).
  5. `0.0 N` zero-collision empty-hand shadow practice across all 6 `(body_mode, high_inertia)` rigs.
  6. Live O(12) orthogonal invariance (det=+1 rotation & det=-1 reflection) on Track 1 & Track 2.
  7. SHA-256 manifest integrity (`results/SHA256SUMS.json`), `weights_only=True` safe loading of all 46 `.pt`
     checkpoints, and presence of all 4 figures.
  8. Exact recomputation of headline summary metrics from raw records across all archived benchmark JSONs.
  9. Fast deterministic MuJoCo closed-loop smoke replay (including 6/6 legacy `g_roll` models, drawer sign,
     6D-1 world model inference, and 6D-2B torque-wrist execution).

Usage:
    PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python -B scripts/verify_release.py
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import pathlib
import sys

import mujoco
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _ast_branch_counts(fn_node: ast.FunctionDef) -> tuple[int, int, int, int]:
    return tuple(
        sum(isinstance(n, t) for n in ast.walk(fn_node))
        for t in (ast.If, ast.IfExp, ast.Compare, ast.BoolOp)
    )


def check_1_no_parent_imports() -> dict:
    forbidden = {"lifelong_plasticity", "embodied_plasticity_v2", "developmental_plasticity_v3", "fast_track"}
    py_files = sorted(ROOT.rglob("*.py"))
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"
    return {"checked_py_files": len(py_files), "external_leaks": 0}


def check_2_ast_lines_and_rng() -> dict:
    targets = [
        ("embodied_v2/recurrent_neuromod_agent.py", 500, {
            ("RecurrentNeuromodCell", "step"),
            ("EmbodiedPlasticityV2Agent", "act"),
            ("EmbodiedPlasticityV2Agent", "on_step_feedback"),
        }),
        ("developmental_v3/v3_developmental_agent.py", 550, {
            ("DevelopmentalNeuromodCore", "step"),
            ("DevelopmentalPlasticityV3Agent", "act"),
            ("DevelopmentalPlasticityV3Agent", "on_step_feedback"),
        }),
        ("developmental_v3/phase6d/v3_phase6d_agent.py", 550, {
            ("Phase6DTriadicAgent", "act"),
            ("Phase6DTriadicAgent", "on_step_feedback"),
        }),
        ("developmental_v3/phase6d/v3_phase6d2_env_ops.py", None, {
            ("Phase6D2Core", "step"),
            ("Phase6D2Agent", "act"),
            ("Phase6D2Agent", "on_step_feedback"),
        }),
    ]
    report = {}
    for rel, max_lines, pairs in targets:
        p = ROOT / rel
        src = p.read_text(encoding="utf-8")
        n_lines = len(src.splitlines())
        if max_lines is not None:
            assert n_lines <= max_lines, f"{rel} has {n_lines} > {max_lines} physical lines"
        tree = ast.parse(src, filename=rel)
        found = {}
        for cls_node in tree.body:
            if isinstance(cls_node, ast.ClassDef):
                for m_node in cls_node.body:
                    if isinstance(m_node, ast.FunctionDef) and (cls_node.name, m_node.name) in pairs:
                        cnt = _ast_branch_counts(m_node)
                        assert cnt == (0, 0, 0, 0), f"{rel}:{cls_node.name}.{m_node.name} violated AST (0,0,0,0): {cnt}"
                        found[f"{cls_node.name}.{m_node.name}"] = list(cnt)
        expected_keys = {f"{c}.{m}" for c, m in pairs}
        assert set(found.keys()) == expected_keys, f"{rel} missing audited methods: {expected_keys - set(found.keys())}"
        report[rel] = {"lines": n_lines, "ast": found}

    # Zero global torch.manual_seed in developmental_v3/phase6d/*.py
    manual_seed_calls = []
    for pf in sorted((ROOT / "developmental_v3" / "phase6d").glob("*.py")):
        t = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for n in ast.walk(t):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "manual_seed":
                if isinstance(n.func.value, ast.Name) and n.func.value.id == "torch":
                    manual_seed_calls.append(f"{pf.name}:{n.lineno}")
    assert len(manual_seed_calls) == 0, f"Global torch.manual_seed calls found: {manual_seed_calls}"
    report["phase6d_global_torch_manual_seed"] = 0
    return report


def check_3_bans_4_and_6abc() -> dict:
    from developmental_v3.v3_arena_env import V3_REGIMES, V3SensoryArenaEnv, build_v3_mjcf, robot_body_subtree
    from developmental_v3.v3_developmental_agent import DevelopmentalPlasticityV3Agent
    from developmental_v3.phase6d.v3_phase6d_agent import Phase6DConfig, Phase6DTriadicAgent
    from developmental_v3.phase6d.v3_phase6d_world_model import MultiStepWorldModelPlanner

    env = V3SensoryArenaEnv()
    assert env.OBS_DIM == 166 and env.PROP_DIM == 10, f"Ban 6a violated: OBS_DIM={env.OBS_DIM}, PROP_DIM={env.PROP_DIM}"

    # Ban 6b: zero damaged_t in on_step_feedback; zero att1_success/att1_damaged in rehearse()
    for cls in (DevelopmentalPlasticityV3Agent, Phase6DTriadicAgent):
        params = list(inspect.signature(cls.on_step_feedback).parameters.keys())
        assert params == ["self", "obs_t", "u_cmd", "obs_next"], f"Ban 6b violated on {cls.__name__}: {params}"
    for fn in (MultiStepWorldModelPlanner.rehearse, Phase6DTriadicAgent.rehearse_and_queue):
        params = list(inspect.signature(fn).parameters.keys())
        for bad in ("att1_success", "att1_damaged", "success", "damaged"):
            assert bad not in params, f"Outcome boolean {bad} leaked into {fn.__qualname__}"

    # Ban 6c: geom_bodyid full-subtree telemetry catches peg chamfers without geom-name whitelist
    xml = build_v3_mjcf(V3_REGIMES["Peg_OffsetPos"])
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    r_bodies = robot_body_subtree(m)
    assert m.body("carriage").id in r_bodies
    # Drive peg onto chamfer and confirm positive external force
    mujoco.mj_resetData(m, d)
    d.qpos[m.jnt_qposadr[m.joint("gx").id]] = 0.008
    d.qpos[m.jnt_qposadr[m.joint("gz").id]] = -0.028
    mujoco.mj_forward(m, d)
    max_cf = 0.0
    for _ in range(15):
        d.ctrl[2] = -0.6
        mujoco.mj_step(m, d)
        max_cf = max(max_cf, env._contact_force_mag(m, d, r_bodies))
    assert max_cf > 1.0, f"Ban 6c chamfer contact not detected! max_cf={max_cf}"

    # Ban 4: sleep buffer wipe == 0
    from developmental_v3.v3_latent_stack import (
        V3LatentJacobianNet, V3LatentNominalRefTwin, V3SensoryLatentJEPA, V3SlowBaseMLP
    )
    ag = Phase6DTriadicAgent(
        V3SensoryLatentJEPA(), V3LatentJacobianNet(), V3SlowBaseMLP(), V3LatentNominalRefTwin(),
        cfg=Phase6DConfig(), seed=0,
    )
    ag._rehearsal_buf.append((np.zeros((10, 16), np.float32), np.zeros((10, 11), np.float32), np.zeros((10, 4), np.float32)))
    ag.sleep_consolidate()
    assert ag.active_wake_buffer_size() == 0 and ag.active_rehearsal_buffer_size() == 0
    return {"obs_dim": env.OBS_DIM, "chamfer_force_N": round(max_cf, 3), "ban4_buffers_after_sleep": [0, 0]}


def check_4_ban6d_zero_shock_growth_and_graft() -> dict:
    from developmental_v3.v3_developmental_agent import DevelopmentalNeuromodCore
    from developmental_v3.v3_growth_operators import SlowHierarchyStackOperator, WidthMitosisOperator
    from developmental_v3.phase6d.v3_phase6d2_env_ops import (
        Phase6D2Core, graft_torque_wrist_organ, grow_zero_shock_6d2, measure_open_loop_core_delta
    )

    gen = torch.Generator().manual_seed(42)
    phi_seq = torch.randn((4, 30, 36), generator=gen)

    def _run_v3_core(core: DevelopmentalNeuromodCore) -> torch.Tensor:
        rf = torch.zeros((4, core.n_branches, core.h_fast))
        rs = torch.zeros((4, core.h_slow))
        outs = []
        for t in range(30):
            rf, rs, _, _, a, du, et, gm, bt = core.step(phi_seq[:, t], rf, rs)
            outs.append(torch.cat([a, du, et.unsqueeze(-1), gm.unsqueeze(-1), bt.unsqueeze(-1)], dim=-1))
        return torch.stack(outs, dim=1)

    c_inf = DevelopmentalNeuromodCore(1, 7, 0).eval()
    c_w, _ = WidthMitosisOperator().apply(c_inf)
    c_w.eval()
    d_width = float((_run_v3_core(c_inf) - _run_v3_core(c_w)).abs().max().item())
    c_d, _ = SlowHierarchyStackOperator(delta_h=6).apply(c_w)
    c_d.eval()
    d_depth = float((_run_v3_core(c_w) - _run_v3_core(c_d)).abs().max().item())
    assert d_width <= 1e-6 and d_depth <= 1e-6, f"V3 growth shock violated: width={d_width}, depth={d_depth}"

    phis_np = phi_seq.numpy().astype(np.float32)
    c6_0 = Phase6D2Core(1, 7, 0, seed=1)
    c6_1 = grow_zero_shock_6d2(c6_0, 2, 6, seed=2)
    d_6d_grow = measure_open_loop_core_delta(c6_0, c6_1, phis_np)
    c6_g = graft_torque_wrist_organ(c6_1, zero_shock=True, seed=3)
    d_6d_graft = measure_open_loop_core_delta(c6_1, c6_g, phis_np)
    assert d_6d_grow <= 1e-6 and d_6d_graft <= 1e-6, f"6D-2 shock violated: grow={d_6d_grow}, graft={d_6d_graft}"

    return {
        "width_mitosis_max_delta": d_width,
        "depth_stack_max_delta": d_depth,
        "phase6d2_grow_max_delta": d_6d_grow,
        "phase6d2_graft_max_delta": d_6d_graft,
    }


def check_5_zero_collision_shadow() -> dict:
    from developmental_v3.phase6d.v3_phase6d_env import CountedPhase6DEnv
    from developmental_v3.phase6d.v3_phase6d_ledger import GlobalSimLedger

    ledger = GlobalSimLedger()
    env = CountedPhase6DEnv(seed=0, horizon=45, ledger=ledger)
    rng = np.random.default_rng(123)
    u_aggr = rng.uniform(-1.0, 1.0, size=(45, 4))
    max_f = 0.0
    n_runs = 0
    for bm in ("cup_lift", "drawer", "peg_insert"):
        for hi in (False, True):
            sh = env.shadow_rollout_empty_hand(u_aggr, body_mode=bm, high_inertia=hi)
            assert sh.max_ext_contact_force_N == 0.0, f"Shadow contact on ({bm}, hi={hi}): {sh.max_ext_contact_force_N}"
            max_f = max(max_f, sh.max_ext_contact_force_N)
            n_runs += 1
    assert ledger.shadow_max_external_contact_force_N == 0.0 and ledger.empty_hand_shadow_episodes == n_runs
    return {"rigs_tested": n_runs, "max_ext_contact_force_N": max_f}


def check_6_o12_orthogonal_invariance() -> dict:
    """Tests LIVE O(12) rotation (det=+1) and reflection (det=-1) invariance on BOTH Track 1 (V2) & Track 2 (V3)."""
    from embodied_v2.dexterous_arena_env import DexterousSensoryArenaEnv, DEXTEROUS_REGIMES, build_dexterous_mjcf
    from embodied_v2.latent_predictive_coder import (
        DexterousSlowBaseMLP, LatentJacobianNet, LatentNominalRefTwin, SensoryLatentJEPA
    )
    from embodied_v2.recurrent_neuromod_agent import EmbodiedPlasticityV2Agent, RecurrentNeuromodCell, V2Config
    from developmental_v3.v3_arena_env import V3_REGIMES, V3SensoryArenaEnv, build_v3_mjcf
    from developmental_v3.v3_developmental_agent import DevelopmentalNeuromodCore, DevelopmentalPlasticityV3Agent, V3Config
    from developmental_v3.v3_latent_stack import (
        V3LatentJacobianNet, V3LatentNominalRefTwin, V3SensoryLatentJEPA, V3SlowBaseMLP
    )

    rng = np.random.default_rng(2026)

    def _rand_orth(det_sign: int) -> np.ndarray:
        A = rng.normal(size=(12, 12))
        Q, R = np.linalg.qr(A)
        Q = Q @ np.diag(np.sign(np.diag(R)))
        if np.linalg.det(Q) * det_sign < 0:
            Q[:, 0] *= -1.0
        return Q.astype(np.float32)

    def _wrap_stack(jepa, jnet, base, twin, Q_np: np.ndarray):
        Q_t = torch.as_tensor(Q_np, dtype=torch.float32)
        QT_t = Q_t.T

        class _RotJEPA(torch.nn.Module):
            def encode(self, s):
                return jepa.encode(s) @ QT_t

        class _RotJNet(torch.nn.Module):
            def forward(self, z_q):
                J, b = jnet(z_q @ Q_t)
                return torch.einsum("ij,bja->bia", Q_t, J), b @ QT_t

        class _RotBase(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.motor_head = base.motor_head
            def encode_hidden(self, z_q, prop):
                return base.encode_hidden(z_q @ Q_t, prop)

        class _RotTwin(torch.nn.Module):
            def forward_ensemble(self, z_q, u):
                dz, epi = twin.forward_ensemble(z_q @ Q_t, u)
                return dz @ QT_t, epi

        return _RotJEPA(), _RotJNet(), _RotBase(), _RotTwin()

    # Track 1 (embodied_v2) live O(12) check
    env1 = DexterousSensoryArenaEnv(seed=0, horizon=15)
    m1 = mujoco.MjModel.from_xml_string(build_dexterous_mjcf(DEXTEROUS_REGIMES["Cup_Nominal"]))
    d1 = mujoco.MjData(m1)
    obs1 = env1.rollout_spec(DEXTEROUS_REGIMES["Cup_Nominal"], m1, d1, lambda o: np.array([0.0, 0.0, 0.45, 0.55]), np.random.default_rng(7)).obs_seq
    j1, jn1, b1, tw1, c1 = SensoryLatentJEPA().eval(), LatentJacobianNet().eval(), DexterousSlowBaseMLP().eval(), LatentNominalRefTwin().eval(), RecurrentNeuromodCell().eval()

    def _run_v2(Q_np: np.ndarray):
        rj, rjn, rb, rtw = _wrap_stack(j1, jn1, b1, tw1, Q_np)
        ag = EmbodiedPlasticityV2Agent(rj, rjn, rb, rtw, c1, cfg=V2Config(use_wake_sleep=False), seed=0)
        ag.reset_episode()
        acts = []
        for t in range(len(obs1) - 1):
            u = ag.act(obs1[t])
            ag.on_step_feedback(obs1[t], u, obs1[t + 1], False)
            acts.append(u)
        return np.stack(acts, axis=0), ag.W_fast.copy()

    # Track 2 (developmental_v3) live O(12) check
    env2 = V3SensoryArenaEnv(seed=0, horizon=15)
    m2 = mujoco.MjModel.from_xml_string(build_v3_mjcf(V3_REGIMES["Cup_Nominal"]))
    d2 = mujoco.MjData(m2)
    obs2 = env2.rollout_spec(V3_REGIMES["Cup_Nominal"], m2, d2, lambda o: np.array([0.0, 0.0, 0.45, 0.55]), np.random.default_rng(7)).obs_seq
    j2, jn2, b2, tw2, c2 = V3SensoryLatentJEPA().eval(), V3LatentJacobianNet().eval(), V3SlowBaseMLP().eval(), V3LatentNominalRefTwin().eval(), DevelopmentalNeuromodCore(2, 7, 6).eval()

    def _run_v3(Q_np: np.ndarray):
        rj, rjn, rb, rtw = _wrap_stack(j2, jn2, b2, tw2, Q_np)
        ag = DevelopmentalPlasticityV3Agent(rj, rjn, rb, rtw, c2, cfg=V3Config(use_wake_sleep=False), seed=0)
        ag.reset_episode()
        acts = []
        for t in range(len(obs2) - 1):
            u = ag.act(obs2[t])
            ag.on_step_feedback(obs2[t], u, obs2[t + 1])
            acts.append(u)
        return np.stack(acts, axis=0), ag.W_fast.copy()

    I12 = np.eye(12, dtype=np.float32)
    u1_ref, w1_ref = _run_v2(I12)
    u2_ref, w2_ref = _run_v3(I12)
    diffs = {}
    for label, sign in [("rot_det_pos1", +1), ("ref_det_neg1", -1)]:
        Q = _rand_orth(sign)
        u1_q, w1_q = _run_v2(Q)
        u2_q, w2_q = _run_v3(Q)
        du1, dw1 = float(np.max(np.abs(u1_ref - u1_q))), float(np.max(np.abs(w1_ref - w1_q)))
        du2, dw2 = float(np.max(np.abs(u2_ref - u2_q))), float(np.max(np.abs(w2_ref - w2_q)))
        assert max(du1, dw1, du2, dw2) <= 1e-5, f"Live O(12) broken ({label}): v2=({du1},{dw1}) v3=({du2},{dw2})"
        diffs[label] = {"v2_max_du": du1, "v2_max_dW": dw1, "v3_max_du": du2, "v3_max_dW": dw2}
    return diffs


def check_7_sha256_weights_only_and_figures() -> dict:
    manifest = json.loads((ROOT / "results" / "SHA256SUMS.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    pt_ok = 0
    for rel, meta in files.items():
        p = ROOT / rel
        assert p.exists(), f"Missing archived file: {rel}"
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == meta["sha256"], f"SHA-256 mismatch on {rel}"
        assert p.stat().st_size == meta["bytes"], f"Size mismatch on {rel}"
        if p.suffix == ".pt":
            torch.load(p, map_location="cpu", weights_only=True)
            pt_ok += 1
    assert pt_ok == manifest["checkpoint_count"] == 46

    expected_figs = [
        "figures/fig1_v2_dense_wall_and_fguard.png",
        "figures/fig2_v3_growth_and_pruning_tradeoff.png",
        "figures/fig3_v3_organ_grafting_causal.png",
        "figures/fig4_v3_multistep_wm_shadow_5arm.png",
    ]
    for rf in expected_figs:
        fp = ROOT / rf
        assert fp.exists() and fp.stat().st_size > 20_000, f"Missing or corrupt figure: {rf}"
    return {"verified_files": len(files), "weights_only_checkpoints": pt_ok, "figures": len(expected_figs)}


def check_8_recompute_archived_json_summaries() -> dict:
    # 1) Recompute 6D-1 5-arm totals directly from per_seed_records
    d1 = json.loads((ROOT / "results/developmental_v3/phase6d/v3_6d1_benchmark_results.json").read_text(encoding="utf-8"))
    all_w = [w for sr in d1["per_seed_records"] for w in sr["worlds"]]
    assert len(all_w) == 80
    for arm, summ in d1["summary_by_arm"].items():
        s2 = sum(int(w["arms"][arm]["att2_success"]) for w in all_w)
        d2 = sum(int(w["arms"][arm]["att2_damaged"]) for w in all_w)
        assert s2 == summ["att2_success"] and d2 == summ["att2_damaged"], f"6D-1 mismatch on {arm}"
    assert d1["global_sim_ledger"]["shadow_max_external_contact_force_N"] == 0.0
    assert d1["global_sim_ledger"]["uncounted_probe_episodes"] == 0

    # 2) Recompute 6D-2 totals directly from raw_records_2a and raw_records_2b
    d2 = json.loads((ROOT / "results/developmental_v3/phase6d/v3_6d2_benchmark_results.json").read_text(encoding="utf-8"))
    for arm, panels in d2["raw_records_2a"].items():
        for pname, recs in panels.items():
            s = sum(int(r["success"]) for r in recs)
            dm = sum(int(r["damaged"]) for r in recs)
            assert s == d2["exp_6d2a_final_cold_summary"][arm][pname]["success"]
            assert dm == d2["exp_6d2a_final_cold_summary"][arm][pname]["damaged"]
    for arm, panels in d2["raw_records_2b"].items():
        leg_s = sum(int(r["success"]) for r in panels["LegacyRetention"])
        bay_s = sum(int(r["success"]) for r in panels["BayonetTwistLock"])
        assert leg_s == d2["exp_6d2b_final_cold_summary"][arm]["LegacyRetention"]["success"]
        assert bay_s == d2["exp_6d2b_final_cold_summary"][arm]["BayonetTwistLock"]["success"]
        assert (leg_s + bay_s) == d2["exp_6d2b_final_cold_summary"][arm]["Combined"]["success"]

    # 3) Verify 6A-bis strict 0-diff training budget
    v3b = json.loads((ROOT / "results/developmental_v3/phase6a_bis/v3b_benchmark_results.json").read_text(encoding="utf-8"))
    assert v3b["exact_actual_train_rollouts_per_arm"] == 62421
    assert v3b["rollout_difference_across_all_arms"] == 0

    return {
        "6d1_shadow_succ_dmg": [d1["summary_by_arm"]["MultiStep_WM_Plus_Shadow"]["att2_success"], d1["summary_by_arm"]["MultiStep_WM_Plus_Shadow"]["att2_damaged"]],
        "6d2b_sleep_graft_combined": d2["exp_6d2b_final_cold_summary"]["SleepGraft_Reg"]["Combined"]["success"],
        "6abis_rollouts_per_arm": v3b["exact_actual_train_rollouts_per_arm"],
    }


def check_9_live_mujoco_smoke_replay() -> dict:
    from developmental_v3.v3_arena_env import V3_REGIMES
    from developmental_v3.phase6d.v3_phase6d_ledger import GlobalSimLedger
    from developmental_v3.phase6d.v3_phase6d_world_model import MultiStepContactWorldModel
    from developmental_v3.phase6d.v3_phase6d2_env_ops import (
        BayonetWorldSpec, CountedPhase6D2Env, build_bayonet_torque_wrist_mjcf
    )

    # 1) Verify archived 6D-1 world model loads safely & runs deterministic autoregressive batch rollout
    wm = MultiStepContactWorldModel(seed=9600)
    wm.load_state_dict(torch.load(ROOT / "results/developmental_v3/phase6d/v3_6d1_world_model.pt", map_location="cpu", weights_only=True))
    wm.eval()
    with torch.no_grad():
        sp, fp = wm.rollout_batch(
            torch.zeros((2, 10)), torch.zeros((2, 1)), torch.zeros((2, 15, 4)), torch.zeros((2, 12)), autoregressive=True
        )
    assert sp.shape == (2, 15, 10) and fp.shape == (2, 15, 1)

    # 2) Verify all 6 legacy models compile with real g_roll & act_roll (nu == 6) + Drawer_Normal opens cleanly
    env2 = CountedPhase6D2Env(seed=0, horizon=90, ledger=GlobalSimLedger())
    for k in ("Cup_Nominal", "Cup_FragileGlass", "Cup_HeavySlippery", "Drawer_Normal", "Drawer_Sticky", "Peg_Nominal"):
        xml = build_bayonet_torque_wrist_mjcf(None, V3_REGIMES[k], enable_wrist_roll=True)
        m = mujoco.MjModel.from_xml_string(xml)
        assert m.nu == 6 and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "g_roll") >= 0
    o_drw = env2.rollout_world_6d2(V3_REGIMES["Drawer_Normal"], lambda o, g: np.array([-0.45, 0, 0, 0, 0]), enable_wrist_roll=True, bucket="real_eval")
    assert o_drw.success and (not o_drw.damaged), f"Drawer_Normal smoke failed: {o_drw}"

    # 3) Verify Bayonet twist-lock succeeds with right-sign act_roll
    bay = BayonetWorldSpec("Smoke_Bayonet_Pos", +1.0)
    o_bay = env2.rollout_world_6d2(bay, lambda o, g: np.array([0, 0, 0, 0.65, +0.90]), enable_wrist_roll=True, bucket="real_eval")
    assert o_bay.success and (not o_bay.damaged), f"Bayonet smoke failed: {o_bay}"

    return {
        "wm_params": int(sum(p.numel() for p in wm.parameters())),
        "legacy_models_with_real_wrist": 6,
        "drawer_normal_smoke_success": bool(o_drw.success),
        "bayonet_smoke_success": bool(o_bay.success),
    }


def main() -> None:
    checks = [
        ("1_no_parent_imports", check_1_no_parent_imports),
        ("2_ast_lines_and_rng", check_2_ast_lines_and_rng),
        ("3_bans_4_and_6abc", check_3_bans_4_and_6abc),
        ("4_ban6d_zero_shock_growth_and_graft", check_4_ban6d_zero_shock_growth_and_graft),
        ("5_zero_collision_shadow", check_5_zero_collision_shadow),
        ("6_o12_orthogonal_invariance", check_6_o12_orthogonal_invariance),
        ("7_sha256_weights_only_and_figures", check_7_sha256_weights_only_and_figures),
        ("8_recompute_archived_json_summaries", check_8_recompute_archived_json_summaries),
        ("9_live_mujoco_smoke_replay", check_9_live_mujoco_smoke_replay),
    ]
    summary = {}
    for name, fn in checks:
        res = fn()
        summary[name] = res
        print(f"[PASS] {name}: {res}")
    print("\nALL 9 RELEASE VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

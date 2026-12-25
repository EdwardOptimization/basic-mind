"""
7D-4 extensions of the Phase 7C-bis Automated Hard-Gate Test Suite (9 Mandatory Anti-Crutch, Physics, Symmetry & Determinism Gates)
(`native_embodied_brain_v4/phase7d4/tests/test_phase7d4_gates.py`).

Tests:
  1. Agent line count <= 550, online methods AST strictly `(0,0,0,0)`, learnable `InnateSpinalForceGuard`.
  2. Ban 8a static AST scan forbidding private env truth AND simulator outcome labels
     (`.progress_metric`, `.success`, `.damaged`, `.collateral_fragile_broken`, `.stage1_cleared`)
     across ALL non-env, non-eval modules + zero `mujoco.Renderer`.
  3. Ban 8c immediate sleep memory drain BEFORE `reset_episode()` across all 6 lists + `W_fast`.
  4. Ban 8c same-recipient 4-way single-factor growth + bit-exact infant core preservation.
  5. Pure `NoInnate` orthogonality (mutating `spinal_guard` has exact `0.0` effect on BOTH cortical
     and Suite-C reflex blend paths when `use_innate_guard=False`).
  6. Zero global `torch.manual_seed` / `torch.cuda.manual_seed`, global CPU + CUDA RNG preservation,
     AND ambient-RNG-invariant deterministic postnatal calibration.
  7. All-scene 3D fragile shatter physics (rest ~ 0 N, free-fall drop shatter, cup-cabinet impact
     with `cabinet_body id != 0`, downward gripper press into table), non-Markovian Suite B visual
     identity (`0.0` pixel diff before/after hidden latch flip), zero Suite-C bystander-color/inertia
     correlation (`|r| == 0`), and all 8 empty-hand shadow rigs (open + closed, 60 steps) `== 0.0 N`.
  8. Warmed 1-thread CPU latency (`p95 < 1.5 ms`) and exact dynamic split FLOPs (zero VLA literal `16`).
  9. Archived checkpoint (`weights_only=True`), bit-exact `torch.equal` frozen `conv1+conv2` across
     ALL arms, `postnatal_param_count() <= 128`, `uncounted_probe_episodes == 0`, `0.0 N` shadow,
     and 100% equal `policy_exposure_by_arm` across Full, Flat, Unconstrained, and Static VLA.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
from pathlib import Path
import mujoco
import numpy as np
import pytest
import torch

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import (
    CountedMultiObjArenaEnv7CBis,
    OBS_DIM,
    build_infant_single_handles,
    build_suite_a_handles,
    build_suite_b_handles,
    build_suite_c_handles,
    robot_body_subtree,
)
from native_embodied_brain_v4.phase7d4.v4_7d4_brain_agent import (
    DevelopmentalFastSlowCore,
    local_response,
    limbs,
    equilibrium,
    local_offset,
    move,
    modulate,
    fast_zero,
    NativeBrainV4_7D4Agent,
    event_latch, momentum_response, incidence, efference,
)
from native_embodied_brain_v4.phase7d4.planner import DreamPlanner, FeedbackRollout, EmptyHandController
from native_embodied_brain_v4.phase7d4.sensory import BlindPrior, SensoryContext, ContactEnsemble
from native_embodied_brain_v4.phase7d4.v4_7d4_ledger import (
    GlobalSimLedger,
    trace_split_policy_step_flops,
)
from native_embodied_brain_v4.phase7d4.v4_7d4_trainer import _calibrate_postnatal_adapter
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import (
    InnateSpinalForceGuard,
    SpatialVision24x24Encoder,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vla_baseline import (
    StaticActionChunkVLA7CBis,
)

PHASE7D_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PHASE7D_DIR.parents[1]


def _ast_branch_counts(fn) -> tuple[int, int, int, int]:
    src = inspect.getsource(fn)
    lines = src.splitlines()
    min_ind = min((len(line) - len(line.lstrip()) for line in lines if line.strip()), default=0)
    tree = ast.parse("\n".join(line[min_ind:] for line in lines))
    counts = [0, 0, 0, 0]
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            counts[0] += 1
        elif isinstance(node, ast.IfExp):
            counts[1] += 1
        elif isinstance(node, ast.Compare):
            counts[2] += 1
        elif isinstance(node, ast.BoolOp):
            counts[3] += 1
    return (counts[0], counts[1], counts[2], counts[3])


def test_agent_line_count_online_ast_and_learnable_guard():
    agent_path = PHASE7D_DIR / "v4_7d4_brain_agent.py"
    n_lines = len(agent_path.read_text(encoding="utf-8").splitlines())
    assert n_lines <= 550, f"v4_7d4_brain_agent.py has {n_lines} lines (> 550)"

    for fn in (
        NativeBrainV4_7D4Agent.act,
        NativeBrainV4_7D4Agent.on_step_feedback,
        DevelopmentalFastSlowCore.step,
        DevelopmentalFastSlowCore.fast_state,
        DevelopmentalFastSlowCore.slow_state,
        DevelopmentalFastSlowCore.recur,
        DevelopmentalFastSlowCore.event_readout,
        DevelopmentalFastSlowCore.decision,
        DevelopmentalFastSlowCore.control_genes,
        event_latch,
        momentum_response, incidence, efference,
        DevelopmentalFastSlowCore.infant,
        DevelopmentalFastSlowCore.motor_features,
        DevelopmentalFastSlowCore.affinity,
        DevelopmentalFastSlowCore.read_motor,
        DevelopmentalFastSlowCore.motor_guard,
        DevelopmentalFastSlowCore.spinal,
        local_response,
        DevelopmentalFastSlowCore.control,
        limbs,
        equilibrium,
        local_offset,
        move,
        modulate,
        fast_zero,
        NativeBrainV4_7D4Agent.local_state,
        NativeBrainV4_7D4Agent.set_state,
        FeedbackRollout.__init__,
        FeedbackRollout.command,
        EmptyHandController.__init__,
        EmptyHandController.__call__,
        InnateSpinalForceGuard.forward,
        SpatialVision24x24Encoder.encode_single,
    ):
        assert _ast_branch_counts(fn) == (0, 0, 0, 0), (
            f"Non-zero AST branches in {fn.__qualname__}: {_ast_branch_counts(fn)}"
        )

    # The risk targets and free response functions also stay branch-free.
    from native_embodied_brain_v4.phase7d4 import sensory
    for fn in (sensory.shock, sensory.free_coeff, sensory.dynamic_coeff, sensory.simultaneous,
               sensory.hazard_parts, sensory.score_summary, sensory.summary_features):
        assert _ast_branch_counts(fn) == (0,0,0,0)
    assert tuple(inspect.signature(NativeBrainV4_7D4Agent.on_step_feedback).parameters) == (
        "self",
        "obs_t",
        "u_cmd",
        "obs_next",
    )
    # Ban 7.3: InnateSpinalForceGuard sensitivity parameters MUST remain learnable (`requires_grad=True`)!
    g = InnateSpinalForceGuard()
    assert g.k_wrist_raw.requires_grad and g.k_tip_raw.requires_grad


def test_ban8a_zero_privileged_and_outcome_label_ast_scan():
    # Strict Ban-8a forbidden attributes across ALL non-env, non-eval-harness modules!
    forbidden_attrs_and_names = {
        "body_mode",
        "high_inertia",
        "_worlds",
        "spec",
        "target_pos",
        "block_pos",
        "latch_mode",
        "socket_offset",
        "damage_force_limit",
        "is_fragile",
        "push_thresh_range",
        "side_thresh_range",
        "qpos",
        "xpos",
        "xmat",
        "att1_success",
        "att1_damaged",
        "damaged_t",
        "progress_metric",
        "success",
        "damaged",
        "collateral_fragile_broken",
        "stage1_cleared",
    }
    inherited = PHASE7D_DIR.parent / "phase7c_bis"
    non_env_non_eval = [
        p
        for p in PHASE7D_DIR.glob("*.py")
        if p.name not in ("run_phase7d4_benchmark.py", "evaluation.py", "audit_results.py")
    ]
    non_env_non_eval += [p for p in inherited.glob("v4_7cbis_*.py") if p.name != "v4_7cbis_arena_env.py"]
    for path in non_env_non_eval:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs_and_names:
                raise AssertionError(f"Ban-8a violation in {path.name}:{node.lineno}: .{node.attr}")
            if isinstance(node, ast.Name) and node.id in forbidden_attrs_and_names:
                raise AssertionError(f"Ban-8a violation in {path.name}:{node.lineno}: name {node.id}")

    # Check both the imported and new online code. Do not allow hidden routing by handles.
    for path in sorted(PHASE7D_DIR.glob("*.py")) + sorted(inherited.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if path.name in ("v4_7d4_brain_agent.py", "v4_7d4_trainer.py"):
                assert not (
                    isinstance(node, ast.Attribute)
                    and node.attr in ("body_mode", "world_id", "suite", "high_inertia")
                )
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in ("out", "trial")
            ):
                if path in non_env_non_eval and path.parent == PHASE7D_DIR:
                    assert node.attr in ("obs_seq", "act_seq", "ep_reward"), (
                        path.name,
                        node.attr,
                    )
            if isinstance(node, ast.Attribute) and node.attr == "Renderer":
                raise AssertionError(f"Forbidden mujoco.Renderer in {path.name}:{node.lineno}")


def test_ban8c_immediate_sleep_memory_drain_before_reset():
    vis = SpatialVision24x24Encoder(seed=101)
    ag = NativeBrainV4_7D4Agent(vis, seed=102)
    rng = np.random.default_rng(7)
    for _ in range(15):
        obs_t = rng.uniform(0.0, 0.5, size=OBS_DIM).astype(np.float32)
        obs_n = rng.uniform(0.0, 0.5, size=OBS_DIM).astype(np.float32)
        u = ag.act(obs_t)
        ag.on_step_feedback(obs_t, u, obs_n)
    assert len(ag.raw_memory_buffer_lengths()) == 6
    assert all(v == 15 for v in ag.raw_memory_buffer_lengths().values())
    assert float(np.max(np.abs(ag.W_fast))) > 0.0

    # Verify immediate drain BEFORE `reset_episode()`!
    post_lens = ag.sleep_consolidate()
    assert all(v == 0 for v in post_lens.values()), f"Buffers not drained before reset: {post_lens}"
    assert float(np.max(np.abs(ag.W_fast))) == 0.0
    assert all(not np.count_nonzero(a) for a in ag.local_state())
    assert not np.any(ag.brake) and not np.any(ag._last_h_fast_np)
    assert all(not torch.count_nonzero(v) for v in (ag.h_fast, ag.h_slow, ag.s_latch))


def test_ban8c_same_recipient_single_factor_growth_and_bit_exact_infant_core():
    vis = SpatialVision24x24Encoder(seed=201)
    base_ag = NativeBrainV4_7D4Agent(vis, seed=202)
    rng = np.random.default_rng(19)
    probe = [rng.uniform(-0.2, 0.5, size=OBS_DIM).astype(np.float32) for _ in range(25)]

    base_ag.reset_episode()
    u_pre = np.stack([base_ag.act(o) for o in probe])
    snap_base = base_ag.core.infant_parameter_snapshot()

    for mode in (
        "conserved_zero_residual",
        "bridge_only_unconstrained",
        "full_unconstrained",
    ):
        clone = copy.deepcopy(base_ag)
        clone.core.grow_slow_planning_cortex(mode=mode, unconstrained_std=0.15, seed=303)
        snap_post = clone.core.infant_parameter_snapshot()
        for k in snap_base:
            assert torch.equal(snap_base[k], snap_post[k]), (
                f"Infant param {k} mutated under mode={mode}!"
            )
        clone.reset_episode()
        u_post = np.stack([clone.act(o) for o in probe])
        max_du = float(np.max(np.abs(u_post - u_pre)))
        if mode == "conserved_zero_residual":
            assert max_du <= 1e-6, f"Zero-shock violated: {max_du}"
        else:
            assert max_du > 0.01, f"Expected non-zero shock in mode={mode}, got {max_du}"


def test_no_innate_guard_orthogonality_across_all_paths():
    """Verifies `V4_Unconstrained_NoInnate_Abl` has EXACT 0.0 dependence on `spinal_guard` on ALL paths (incl. Suite C!)."""
    vis = SpatialVision24x24Encoder(seed=401)
    ag1 = NativeBrainV4_7D4Agent(vis, use_innate_guard=False, seed=402)
    ag2 = copy.deepcopy(ag1)
    # Perturb `spinal_guard` wildly on `ag2`
    with torch.no_grad():
        ag2.core.spinal_guard.k_wrist_raw.fill_(10.0)
        ag2.core.spinal_guard.k_tip_raw.fill_(10.0)

    rng = np.random.default_rng(23)
    obs_hi_force = rng.uniform(0.0, 0.8, size=OBS_DIM).astype(np.float32)
    obs_hi_force[10:22] = 0.95  # extreme tactile + wrist force!

    # 1. Cortical path (theta_reflex == 0)
    ag1.reset_episode()
    ag2.reset_episode()
    u1_cor = ag1.act(obs_hi_force)
    u2_cor = ag2.act(obs_hi_force)
    assert np.array_equal(u1_cor, u2_cor), "NoInnate cortical path leaked spinal_guard!"

    # 2. Suite-C reflex blend path (theta_reflex != 0)
    th = np.full(12, 0.5, dtype=np.float32)
    ag1.sleep_consolidate(dream_theta=th)
    ag2.sleep_consolidate(dream_theta=th)
    ag1.reset_episode()
    ag2.reset_episode()
    u1_ref = ag1.act(obs_hi_force)
    u2_ref = ag2.act(obs_hi_force)
    assert np.array_equal(u1_ref, u2_ref), "NoInnate Suite-C reflex path leaked spinal_guard!"


def test_zero_global_manual_seed_and_ambient_rng_invariance():
    for path in PHASE7D_DIR.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in (
                "manual_seed",
                "manual_seed_all",
            ):
                if isinstance(node.value, ast.Name) and node.value.id == "torch":
                    raise AssertionError(f"Global torch.manual_seed in {path.name}:{node.lineno}")
                if isinstance(node.value, ast.Attribute) and node.value.attr == "cuda":
                    raise AssertionError(f"Global torch.cuda.manual_seed in {path.name}:{node.lineno}")

    # Verify global CPU + initialized CUDA RNG preservation across constructors
    from native_embodied_brain_v4.phase7d4.budget import protect_rng

    if torch.cuda.is_available():
        _ = torch.zeros(1, device="cuda")
    if torch.cuda.is_available():
        torch.cuda.init()
    cpu_before = torch.random.get_rng_state()
    cuda_before = (
        torch.cuda.get_rng_state_all()
        if (torch.cuda.is_available() and torch.cuda.is_initialized())
        else None
    )
    vis = SpatialVision24x24Encoder(seed=501)
    vis.freeze_five_senses_trunk()
    _ = NativeBrainV4_7D4Agent(vis, seed=502)
    _ = (ContactEnsemble(), BlindPrior(), SensoryContext())
    _ = StaticActionChunkVLA7CBis(copy.deepcopy(vis), seed=503)
    assert torch.equal(cpu_before, torch.random.get_rng_state())
    if cuda_before is not None:
        for b, a in zip(cuda_before, torch.cuda.get_rng_state_all()):
            assert torch.equal(b, a)

    # Verify ambient-RNG-invariant deterministic postnatal calibration!
    env = CountedMultiObjArenaEnv7CBis(GlobalSimLedger())
    h = build_infant_single_handles(env, seed=9900, n_worlds=2)[0]
    outs = [
        env.rollout_opaque(
            h,
            lambda o: np.zeros(4, dtype=np.float32),
            np.random.default_rng(i),
            "real_eval",
        )
        for i in range(4)
    ]

    v1 = copy.deepcopy(vis)
    v2 = copy.deepcopy(vis)
    protect_rng(_calibrate_postnatal_adapter, v1, outs, steps=12, seed=777, device="cpu")
    _ = torch.randn(1024)  # scramble ambient CPU RNG!
    protect_rng(_calibrate_postnatal_adapter, v2, outs, steps=12, seed=777, device="cpu")
    for p1, p2 in zip(v1.postnatal_calibration_parameters(), v2.postnatal_calibration_parameters()):
        assert torch.equal(p1, p2), "Postnatal calibration depended on ambient Torch RNG!"


def test_3d_fragile_shatter_physics_hidden_latch_and_zero_correlation():
    from native_embodied_brain_v4.phase7d4 import evaluation as tested
    from native_embodied_brain_v4.phase7c_bis import (
        run_phase7cbis_benchmark as original,
    )
    from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import (
        OpaqueWorldHandle,
    )

    for item in (
        CountedMultiObjArenaEnv7CBis,
        OpaqueWorldHandle,
        build_infant_single_handles,
        build_suite_a_handles,
        build_suite_b_handles,
        build_suite_c_handles,
        original._eval_suite_ab_or_infant,
        original._eval_suite_c_arm,
    ):
        assert getattr(tested, item.__name__) is item
    env = CountedMultiObjArenaEnv7CBis(GlobalSimLedger())
    hb = build_suite_b_handles(env, seed=8100, n_worlds=2, tag="gate")[0]
    sp, m, d = env._worlds[hb.world_id]
    cab_bid = int(m.body("cabinet_body").id)
    blk_bid = int(m.body("blocking_fragile").id)
    rob_bids = robot_body_subtree(m)
    f_lims = {blk_bid: (18.5, True)}
    assert cab_bid != 0, "cabinet_body must have bodyid != 0"

    # 1. Stationary resting cup -> ~0.0 N excess table force
    mujoco.mj_resetData(m, d)
    for _ in range(40):
        mujoco.mj_step(m, d)
    _, f_rest, fb_rest, _ = env._contact_forces_all_scene_3d(m, d, rob_bids, f_lims)
    assert f_rest < 0.05 and not fb_rest

    # 2. Mandatory Shatter #1: Free-fall drop from z=0.32 m
    mujoco.mj_resetData(m, d)
    qadr = m.jnt_qposadr[m.joint("blk_free").id]
    d.qpos[qadr + 2] = 0.32
    f_drop, fb_drop = 0.0, False
    for _ in range(120):
        mujoco.mj_step(m, d)
        _, ff, fb, _ = env._contact_forces_all_scene_3d(m, d, rob_bids, f_lims)
        f_drop = max(f_drop, ff)
        fb_drop = fb_drop or fb
    assert f_drop > 18.5 and fb_drop, f"Free-fall drop failed to shatter: {f_drop} N"

    # 3. Mandatory Shatter #2: Cup-cabinet impact into `cabinet_body` (`bodyid != 0`)
    mujoco.mj_resetData(m, d)
    vadr = m.jnt_dofadr[m.joint("blk_free").id]
    d.qpos[qadr : qadr + 3] = [0.02, -0.108, 0.042]
    d.qvel[vadr] = -2.2
    f_cab, fb_cab = 0.0, False
    for _ in range(40):
        mujoco.mj_step(m, d)
        _, ff, fb, _ = env._contact_forces_all_scene_3d(m, d, rob_bids, f_lims)
        f_cab = max(f_cab, ff)
        fb_cab = fb_cab or fb
    assert f_cab > 18.5 and fb_cab, f"Cabinet impact failed to shatter: {f_cab} N"

    # 4. Mandatory Shatter #3: Downward gripper press into table
    mujoco.mj_resetData(m, d)
    bx, by = sp.block_pos
    d.qpos[m.jnt_qposadr[m.joint("gx").id]] = bx + 0.020
    d.qpos[m.jnt_qposadr[m.joint("gy").id]] = by
    d.qpos[m.jnt_qposadr[m.joint("gz").id]] = 0.05
    mujoco.mj_forward(m, d)
    f_crush, fb_crush = 0.0, False
    for _ in range(80):
        d.ctrl[0] = bx + 0.020
        d.ctrl[1] = by
        d.ctrl[2] = -0.044
        d.ctrl[3] = 0.8
        d.ctrl[4] = 0.8
        mujoco.mj_step(m, d)
        _, ff, fb, _ = env._contact_forces_all_scene_3d(m, d, rob_bids, f_lims)
        f_crush = max(f_crush, ff)
        fb_crush = fb_crush or fb
    assert f_crush > 18.5 and fb_crush, f"Downward table press failed to shatter: {f_crush} N"

    # 5. Non-Markovian Suite B visual identity, physical pad-contact requirement (NO air-unlock!), and hard 4mm lock stop!
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    img1 = env._raycast_rgbd_24x24(m, d).copy()
    img2 = env._raycast_rgbd_24x24(m, d).copy()
    assert np.array_equal(img1, img2)

    # At a fixed pose the latch bit changes the scorer, but there is no optical signal.
    # This is a scorer counterfactual only. It does not interact with a policy.
    pair = mujoco.MjData(m)
    mujoco.mj_resetData(m, pair)
    pair.qpos[qadr + 1] = 0.094
    pair.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]] = 0.060
    mujoco.mj_forward(m, pair)
    locked = env._check_success(m, pair, sp, False)
    closed_img = env._raycast_rgbd_24x24(m, pair).copy()
    released = env._check_success(m, pair, sp, True)
    open_img = env._raycast_rgbd_24x24(m, pair).copy()
    assert locked[2] and released[2] and not locked[0] and released[0]
    assert released[1] - locked[1] == pytest.approx(0.35)
    assert np.array_equal(closed_img, open_img)

    # 5b. Locked drawer pulled without touching pad MUST stay <= 4.000 mm!
    rng_l = np.random.default_rng(99)
    out_locked = env.rollout_opaque(
        hb,
        lambda _o: np.array([-1.0, 0.0, -0.5, 0.0], dtype=np.float32),
        rng_l,
        category="real_eval",
    )
    assert not out_locked.latch_unlocked
    assert float(d.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]]) <= 0.004 + 1e-9

    # 5c. Hovering in air above `cabinet_side_R` (z high -> 0 robot-pad contacts!) MUST NOT unlock hidden latch!
    def _air_hover_pol(obs: np.ndarray) -> np.ndarray:
        return np.array([-0.1, -0.55, 0.95, -0.5], dtype=np.float32)

    out_air = env.rollout_opaque(hb, _air_hover_pol, rng_l, category="real_eval")
    assert not out_air.latch_unlocked, "Suite B hidden latch unlocked in air without pad contact!"

    # 6. Zero RGB-D / color / bystander-side / inertia-quadrant / joint-nuisance shortcuts on BOTH train & eval
    from dataclasses import replace as _dc_replace
    from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import COLOR_PALETTE

    NEUTRAL_MECH = (0.55, 0.55, 0.58, 1.0)
    rng_a2 = np.random.default_rng(4242)
    for split_name, seeds in (
        ("train", (9800, 9900, 10000, 10100, 10200)),
        ("eval", (8100, 8101, 8102, 8103, 8104)),
    ):
        c_cols, his, sxs, sys_, xors, by_sgns = [], [], [], [], [], []
        c_cols_a2, sxs_a2, sys_a2 = [], [], []
        peg_rgbas, drw_rgbas = set(), set()
        for sd in seeds:
            hs_sd = build_suite_c_handles(env, seed=sd, tag=split_name)
            for hc in hs_sd:
                spc = env._worlds[hc.world_id][0]
                if hc.body_mode == "drawer_c":
                    drw_rgbas.add(spc.drawer_rgba)
                elif hc.body_mode == "peg_c":
                    peg_rgbas.add(spc.peg_rgba)
                    c_cols.append(spc.bystander_rgba[0])
                    his.append(float(spc.high_inertia))
                    sx = 1.0 if spc.socket_offset[0] > 0 else -1.0
                    sy = 1.0 if spc.socket_offset[1] > 0 else -1.0
                    sxs.append(sx)
                    sys_.append(sy)
                    xors.append(1.0 if sx != sy else 0.0)
                    by_sgns.append(1.0 if spc.bystander_pos[1] > 0 else -1.0)
                    hc2 = env.resample_layout_handle(hc, rng_a2, layout_tag="att2")
                    spc2 = env._worlds[hc2.world_id][0]
                    c_cols_a2.append(spc2.bystander_rgba[0])
                    sxs_a2.append(1.0 if spc2.socket_offset[0] > 0 else -1.0)
                    sys_a2.append(1.0 if spc2.socket_offset[1] > 0 else -1.0)
        assert peg_rgbas == {NEUTRAL_MECH} and drw_rgbas == {NEUTRAL_MECH}, (
            f"{split_name}: mechanism RGBA must be exact neutral gray!"
        )
        assert NEUTRAL_MECH not in COLOR_PALETTE
        for a, b in (
            (c_cols, sxs),
            (c_cols, sys_),
            (his, sxs),
            (his, sys_),
            (by_sgns, sxs),
            (by_sgns, sys_),
            (by_sgns, xors),
            (c_cols_a2, sxs_a2),
            (c_cols_a2, sys_a2),
        ):
            assert abs(float(np.corrcoef(a, b)[0, 1])) < 1e-12, (
                f"{split_name}: non-zero shortcut correlation!"
            )
        assert abs(float(np.corrcoef(his, xors)[0, 1])) <= 0.25, (
            f"{split_name}: inertia locked to diagonal quadrant!"
        )

    # 6b. Post-mj_forward RGB-D pixel identity across hidden mechanics (peg_c quadrants + drawer_c latch modes)
    hs_chk = build_suite_c_handles(env, seed=8100, tag="rgbd_blind")
    for mode_chk in ("peg_c", "drawer_c"):
        mode_hs = [h for h in hs_chk if h.body_mode == mode_chk]
        imgs_m = []
        for mh in mode_hs:
            sp_m = env._worlds[mh.world_id][0]
            h_norm = env.register_world(
                _dc_replace(sp_m, bystander_pos=(0.16, 0.16), bg_clutter_seed=12345)
            )
            _, m_n, d_n = env._worlds[h_norm.world_id]
            mujoco.mj_resetData(m_n, d_n)
            mujoco.mj_forward(m_n, d_n)
            imgs_m.append(env._raycast_rgbd_24x24(m_n, d_n).copy())
        for k_i in range(1, len(imgs_m)):
            assert np.array_equal(imgs_m[0], imgs_m[k_i]), (
                f"{mode_chk}: hidden mechanic leaked into post-mj_forward RGB-D!"
            )

    # 7. All 8 empty-hand shadow rigs (BOTH open-loop AND closed-loop, 60 steps) == 0.0 N!
    for bm in ("multi_pick", "occluded_drawer", "drawer_c", "peg_c"):
        for hi in (False, True):
            sh_ol = env.shadow_rollout_empty_hand(
                bm,
                np.full((60, 4), 0.35, dtype=np.float32),
                high_inertia=hi,
                horizon=60,
            )
            sh_cl = env.shadow_rollout_empty_hand_policy(
                bm,
                lambda p: np.array([0.35, -0.35, -0.2, 0.0], dtype=np.float32),
                high_inertia=hi,
                horizon=60,
            )
            assert sh_ol.max_ext_contact_force_N == 0.0 and sh_cl.max_ext_contact_force_N == 0.0

    # 8. Planner invariance to flipping simulator-supplied `handle.high_inertia` (ZERO simulator metadata leak!)
    vis_p = SpatialVision24x24Encoder(seed=711)
    ag_p = NativeBrainV4_7D4Agent(vis_p, seed=712)
    pl_p = DreamPlanner(
        vis_p,
        SensoryContext(),
        ContactEnsemble(seed=714),
        BlindPrior(seed=715),
        BlindPrior(seed=716),
        cem_iters=2,
        cem_pop=16,
        shadow_top_k=2,
    )
    obs_dum = np.zeros((120, OBS_DIM), dtype=np.float32)
    obs_dum[:, 24] = 0.7
    obs_dum[:, 25] = 0.7
    act_dum = np.zeros((120, 4), dtype=np.float32)
    h_lo = OpaqueWorldHandle(world_id=0, name="lo", suite="C", body_mode="drawer_c", high_inertia=False)
    h_hi = OpaqueWorldHandle(world_id=0, name="hi", suite="C", body_mode="drawer_c", high_inertia=True)
    r_lo = pl_p.rehearse_closed_loop(
        obs_dum,
        act_dum,
        env,
        h_lo,
        np.random.default_rng(55),
        agent=ag_p,
        use_shadow=True,
    )
    r_hi = pl_p.rehearse_closed_loop(
        obs_dum,
        act_dum,
        env,
        h_hi,
        np.random.default_rng(55),
        agent=ag_p,
        use_shadow=True,
    )
    assert np.array_equal(r_lo.best_params, r_hi.best_params), (
        "Planner depended on simulator-supplied high_inertia!"
    )


def test_warmed_1thread_latency_and_exact_dynamic_flops():
    vis = SpatialVision24x24Encoder(seed=601)
    vis.freeze_five_senses_trunk()
    assert vis.postnatal_param_count() <= 128
    ag = NativeBrainV4_7D4Agent(vis, seed=602)
    ag.core.grow_slow_planning_cortex(mode="conserved_zero_residual", seed=603)
    vla = StaticActionChunkVLA7CBis(copy.deepcopy(vis), seed=604)

    obs = np.zeros(OBS_DIM, dtype=np.float32)
    from native_embodied_brain_v4.phase7c_bis.run_phase7cbis_benchmark import (
        measure_1thread_cpu_latency_ms,
    )

    import os
    lat = measure_1thread_cpu_latency_ms(ag, obs, n_warmup=30, n_steps=120)
    lat_limit_ms = 5.0 if os.environ.get("CI") == "true" else 1.5
    assert lat["p95_ms"] < lat_limit_ms, f"1-thread CPU p95={lat['p95_ms']} ms >= {lat_limit_ms} ms"

    fl_full = trace_split_policy_step_flops(ag, obs)
    fl_vla = trace_split_policy_step_flops(vla, obs)
    assert fl_full["torch_total_gemm_conv_flops_per_step"] > 0
    a, h = ag.W_fast.shape
    assert fl_full["numpy_act_dynamic_est_flops"] == 2 * a * h + h + 23 * a + 6 + 50
    # Four effectors and two anonymous response templates. Count the fast trace,
    # vector residual, predicted matrix, three-factor update and centering separately from sensing.
    assert fl_full["numpy_feedback_dynamic_est_flops"] == 345 + 149 + 235 + 8 * a * h + 8 * h + a + 1
    for stage in ("act", "feedback"):
        assert (
            sum(fl_full["numpy_" + stage + "_trace"].values())
            == fl_full["numpy_" + stage + "_dynamic_est_flops"]
        )
    assert fl_vla["numpy_act_dynamic_est_flops"] == 4


def test_archived_checkpoint_frozen_trunk_and_symmetric_exposure_parity():
    ckpt = REPO_ROOT / "results/native_embodied_brain_v4/phase7d4/v4_7d4_models.pt"
    res_p = REPO_ROOT / "results/native_embodied_brain_v4/phase7d4/v4_7d4_benchmark_results.json"
    assert ckpt.is_file() and res_p.is_file(), "Run the metered benchmark and replay before Gate 9"

    blob = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    base_vis = blob["vision_base"]
    trunk_keys = (
        "conv1.weight",
        "conv1.bias",
        "conv2.weight",
        "conv2.bias",
        "intent_film.weight",
        "intent_film.bias",
        "proj.weight",
        "proj.bias",
    )
    # Bit-exact `torch.equal` verification of ALL 8 frozen five-senses trunk tensors across ALL saved arms!
    for arm_key in (
        "flat",
        "unconstrained",
        "full",
        "day1_ungrown",
        "day1_conserved",
        "day1_bridge_only",
        "day1_full_unconstrained",
    ):
        arm_vis = blob[arm_key]["vision"]
        for pname in trunk_keys:
            assert torch.equal(base_vis[pname], arm_vis[pname]), (
                f"Frozen trunk mismatch on {arm_key}.{pname}!"
            )
    vla_sd = blob["vla"]
    for pname in trunk_keys:
        assert torch.equal(base_vis[pname], vla_sd[f"vision_encoder.{pname}"]), (
            f"Frozen trunk mismatch on vla.{pname}!"
        )

    data = json.loads(res_p.read_text(encoding="utf-8"))
    led = data["global_sim_ledger"]
    assert led["uncounted_probe_episodes"] == 0
    assert led["shadow_max_external_contact_force_N"] == 0.0
    exp = led["policy_exposure_by_arm"]
    assert len(exp) == 4 and set(exp.values()) == {3384}, (
        f"Asymmetric or non-3384 policy exposure: {exp}"
    )
    for key in ("full", "flat", "unconstrained", "vla"):
        stats = data["train_stats"][key]
        assert stats["calibration"]["steps"] == 200 and stats["calibration"]["params"] == 128
        if key != "vla":
            assert stats["infant_hash_at_end_stage1"] == stats["infant_hash_at_end_stage2"]
            assert stats["relay_intact_after_probes"] and stats["fast_lr_scale_stage2"] == 0.0
    for key in (
        "day1_conserved",
        "day1_bridge_only",
        "day1_full_unconstrained",
        "full",
    ):
        for name, tensor in blob["day1_ungrown"]["core"].items():
            if name.startswith(
                (
                    "aim.",
                    "hand.",
                    "predict.",
                    "spinal_guard.",
                    "mlp_gate.",
                    "plant",
                    "guard_axis_logits",
                )
            ):
                assert torch.equal(tensor, blob[key]["core"][name])
    from native_embodied_brain_v4.phase7d4.audit_results import compare_replay

    audit = compare_replay(res_p, res_p.with_name("v4_7d4_replay.json"))
    assert audit["threads"] == 16 and audit["differences"] == 0

    witness = compare_replay(res_p, res_p.with_name("witness_replay.json"))
    assert witness == audit and audit["primary"] + audit["extra"] + audit["shadow"] >= 2369

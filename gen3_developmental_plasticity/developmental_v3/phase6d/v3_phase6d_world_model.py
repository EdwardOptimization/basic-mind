"""
Phase 6D True Multi-Step Autoregressive Contact Latent & Force World Model (`F_psi`),
Piecewise-Spline CEM Multi-Step Planner, Strict `OneStep_Linear_Abl`, Zero-Collision Shadow Filter,
and `Codex_Fixed2Rule_Control` (`developmental_plasticity_v3/phase6d/v3_phase6d_world_model.py`).

ZERO CRUTCHES & ZERO TERMINAL BOOLEANS IN REHEARSAL:
  - `rehearse()` does NOT accept `att1_success`, `att1_damaged`, `task_cue`, `latch_mode`,
    `damage_force_limit`, or any privileged object state!
  - Extracts 12D local multi-axis compliance/impedance context `xi_att1` and intrinsic
    stall/overload scores strictly from Attempt-1's raw 166D sensory-motor trace and frozen `u_base`.
  - `MultiStepContactWorldModel` (`F_psi`) is a genuine PyTorch GRU recurrent transition model
    trained strictly by self-supervised multi-step rollout MSE on disjoint pre-test seed `9600`
    (all pretrain episodes 100% counted in `GlobalSimLedger`; ZERO overlap with test seeds `8100..8104`!).
  - `OneStep_Linear_Abl` runs the EXACT SAME `F_psi`, `xi_att1`, 2-phase spline CEM, and Sleep —
    differing ONLY in `autoregressive=False` (evaluates independent 1-step transitions from
    Attempt-1's recorded states with `h=0`, zero multi-step state propagation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from developmental_v3.phase6d.v3_phase6d_env import (
    CountedPhase6DEnv,
    ZeroCollisionShadowOutcome,
)
from developmental_v3.phase6d.v3_phase6d_ledger import (
    call_preserving_global_rng,
    init_linear_module_local,
)
from developmental_v3.v3_arena_env import V3_REGIMES, V3WorldSpec


XI_DIM = 12
STATE_DIM = 10   # 10D normalized proprio [gx,gy,gz,jgL,jgR,vx,vy,vz,vgL,vgR]
ACT_DIM = 4
WM_HIDDEN = 64
ROLLOUT_H = 45   # 2-tick subsampled horizon (45 * 2 = 90 control steps = full episode!)


@dataclass
class Attempt1RawTrace6D:
    """Pure native 166D sensory-motor record of Attempt 1 (ZERO oracle booleans; wiped after Sleep)."""
    obs_seq: np.ndarray        # [T, 166]
    act_seq: np.ndarray        # [T, 4]
    u_base_seq: np.ndarray     # [T, 4]
    vis_seq: np.ndarray        # [T, 16]
    zr_seq: np.ndarray         # [T, 4 + Hf]


@dataclass
class RehearsalOutput6D:
    selected_u_seq: np.ndarray       # [T, 4]
    vis_seq: np.ndarray              # [T, 16]
    zr_seq: np.ndarray               # [T, 4 + Hf]
    n_wm_rollouts: int               # CEM imagined rollouts
    n_shadow_rollouts: int           # empty-hand zero-collision MuJoCo rollouts
    shadow_max_ext_force_N: float    # MUST be 0.0 N
    shadow_changed_selection: bool
    intrinsic_overload: float
    intrinsic_stall: float
    selected_plan_summary: Dict[str, float]


def extract_intrinsic_compliance_context(trace: Attempt1RawTrace6D) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Extracts 12D local multi-axis compliance/impedance context `xi_att1` and intrinsic
    `(d_goal_xyz [3D], att1_goal_prog, intrinsic_overload, intrinsic_stall)` purely from
    Attempt-1's raw 166D sensory-motor stream and the robot's own frozen `u_base_seq`!
    ZERO `att1_success`, ZERO `att1_damaged`, ZERO `task_cue`, ZERO `damage_force_limit`!
    """
    obs = trace.obs_seq.astype(np.float64)
    u1 = trace.act_seq.astype(np.float64)
    ub = trace.u_base_seq.astype(np.float64)

    # Robot's own nominal goal direction from frozen SlowBase tick-0 reset intention (before contact drift!)
    ub_xyz_mean = ub[0, :3].copy()
    ub_norm = float(np.linalg.norm(ub_xyz_mean)) + 1e-6
    d_goal = ub_xyz_mean / ub_norm  # [3] unit vector (+z cup, -x drawer, -z peg)

    # Actual proprioceptive positions (unnormalized meters) & velocities
    q_xyz = obs[:, 0:3] * 0.15
    q_grip = obs[:, 3:5] * 0.03
    v_xyz = obs[:, 5:8] * 0.40
    touch_sum = obs[:, 10] + obs[:, 11]
    f_wrist = obs[:, 21]  # native tanh(||fw|| / 18.0)

    # Net goal progress achieved during Attempt 1 along own `d_goal`
    dq_net = q_xyz - q_xyz[0:1]
    proj_seq = dq_net @ d_goal
    att1_goal_prog = float(np.max(proj_seq))

    # Directional compliance measurements during Attempt 1 (yield per applied direction!)
    # Positive +x yield (crucial for PushToRelease spring vs rigid SideLatch stop)
    mask_px = u1[:, 0] > 0.15
    mask_nx = u1[:, 0] < -0.15
    mask_py = u1[:, 1] > 0.15
    mask_ny = u1[:, 1] < -0.15

    dx_push = float((np.max(q_xyz[mask_px, 0]) - q_xyz[0, 0]) / 0.03) if np.any(mask_px) else 0.0
    dx_pull = float((q_xyz[0, 0] - np.min(q_xyz[mask_nx, 0])) / 0.05) if np.any(mask_nx) else 0.0
    dy_pos = float((np.max(q_xyz[mask_py, 1]) - q_xyz[0, 1]) / 0.04) if np.any(mask_py) else 0.0
    dy_neg = float((q_xyz[0, 1] - np.min(q_xyz[mask_ny, 1])) / 0.04) if np.any(mask_ny) else 0.0

    # Side-contact hardware force asymmetry during +y vs -y compliance probes
    fw_yp = float(np.mean(f_wrist[mask_py])) if np.any(mask_py) else 0.0
    fw_ym = float(np.mean(f_wrist[mask_ny])) if np.any(mask_ny) else 0.0
    fw_side_asym = fw_yp - fw_ym

    # Chamfer / lateral tip-force & depth yield clue (pure hardware fL/fR & wrist torque)
    f_tip_x = float(np.mean(obs[:, 12] + obs[:, 15]))
    f_tip_y = float(np.mean(obs[:, 13] + obs[:, 16]))
    tw_x = float(np.mean(obs[:, 18]))
    tw_y = float(np.mean(obs[:, 19]))

    # Hardware peak force & early pinch-impact signature
    f_peak = float(np.max(f_wrist))
    f_early_peak = float(np.max(f_wrist[: min(16, len(f_wrist))]))
    touch_peak = float(np.max(touch_sum))

    # Intrinsic overload (sharp early hardware wrist-force spike WHILE motion is NOT stalled)
    # vs intrinsic stall (low realized displacement along own `d_goal`)
    # Strictly zero oracle booleans!
    sig = lambda x: float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))
    intrinsic_stall = sig((0.042 - att1_goal_prog) / 0.010)
    intrinsic_overload = (
        sig((f_early_peak - 0.54) / 0.045)
        * sig((att1_goal_prog - 0.048) / 0.012)
    )

    # Also capture peg chamfer directional yield (which x/y probe direction dropped gz deepest!)
    z_drop_x = float(np.mean((q_xyz[:, 0] - q_xyz[0, 0]) * np.maximum(0.0, q_xyz[0, 2] - q_xyz[:, 2])) * 450.0)
    z_drop_y = float(np.mean((q_xyz[:, 1] - q_xyz[0, 1]) * np.maximum(0.0, q_xyz[0, 2] - q_xyz[:, 2])) * 450.0)

    xi = np.array([
        d_goal[0], d_goal[1], d_goal[2],
        np.tanh(dx_push * 1.5), np.tanh(dx_pull * 1.5),
        np.tanh(dy_pos), np.tanh(dy_neg),
        np.tanh(fw_side_asym * 6.0),
        np.tanh(f_tip_x * 2.0 + tw_y + z_drop_x),
        np.tanh(f_tip_y * 2.0 - tw_x + z_drop_y),
        f_peak,
        touch_peak,
    ], dtype=np.float32)
    return xi, d_goal, att1_goal_prog, intrinsic_overload, intrinsic_stall


class MultiStepContactWorldModel(nn.Module):
    """
    Learned PyTorch Autoregressive Contact Latent & Force World Model `F_psi`:
      `(s_{k+1}, f_{k+1}, h_{k+1}) = F_psi(s_k, f_k, h_k, u_k, xi_att1)`
    where `s_k` is 10D normalized robot proprioception, `f_k` is 1D normalized wrist force,
    `h_k` is a 48D learned GRU recurrent contact-regime memory (capturing latch state, spring yield,
    chamfer engagement, and grip load autoregressively across multi-step rollouts!), and `xi_att1`
    is the 12D pure-sensory compliance context extracted from Attempt 1.
    """

    def __init__(self, seed: int = 9600) -> None:
        super().__init__()
        in_dim = STATE_DIM + 1 + ACT_DIM + XI_DIM  # 10 + 1 + 4 + 12 = 27
        self.enc = nn.Sequential(
            nn.Linear(in_dim, WM_HIDDEN),
            nn.SiLU(),
            nn.Linear(WM_HIDDEN, WM_HIDDEN),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(WM_HIDDEN, WM_HIDDEN)
        self.head_ds = nn.Linear(WM_HIDDEN, STATE_DIM)
        self.head_f = nn.Linear(WM_HIDDEN, 1)
        self._init_local(seed)

    def _init_local(self, seed: int) -> None:
        init_linear_module_local(self.enc, seed + 11)
        init_linear_module_local(self.head_ds, seed + 22)
        init_linear_module_local(self.head_f, seed + 33)
        gen = torch.Generator().manual_seed(int(seed) + 44)
        with torch.no_grad():
            for p in self.gru.parameters():
                if p.ndim >= 2:
                    p.uniform_(-0.15, 0.15, generator=gen)
                else:
                    p.zero_()
            self.head_ds.weight.mul_(0.25)

    def step_model(
        self,
        s_k: torch.Tensor,
        f_k: torch.Tensor,
        h_k: torch.Tensor,
        u_k: torch.Tensor,
        xi: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([s_k, f_k, u_k, xi], dim=-1)
        feat = self.enc(x)
        h_next = self.gru(feat, h_k)
        s_next = torch.clamp(s_k + self.head_ds(h_next), -3.5, 3.5)
        f_next = torch.sigmoid(self.head_f(h_next))
        return s_next, f_next, h_next

    def rollout_batch(
        self,
        s0: torch.Tensor,
        f0: torch.Tensor,
        u_seq: torch.Tensor,
        xi: torch.Tensor,
        autoregressive: bool = True,
        s_ref_seq: Optional[torch.Tensor] = None,
        f_ref_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rolls `F_psi` over `u_seq [B, H, 4]`:
          - `autoregressive=True` (MultiStep_WM): feeds predicted `(s_{k+1}, f_{k+1}, h_{k+1})`
            forward through all `H` steps!
          - `autoregressive=False` (OneStep_Linear_Abl): evaluates independent 1-step predictions
            at recorded Attempt-1 states `(s_ref_seq[:, k], f_ref_seq[:, k], h=0)` with ZERO
            multi-step state or latent-memory propagation!
        Returns `(s_pred [B, H, 10], f_pred [B, H, 1])`.
        """
        B, H, _ = u_seq.shape
        s_preds: List[torch.Tensor] = []
        f_preds: List[torch.Tensor] = []
        if autoregressive:
            s_cur = s0
            f_cur = f0
            h_cur = torch.zeros(B, WM_HIDDEN, dtype=s0.dtype, device=s0.device)
            for k in range(H):
                s_cur, f_cur, h_cur = self.step_model(s_cur, f_cur, h_cur, u_seq[:, k], xi)
                s_preds.append(s_cur)
                f_preds.append(f_cur)
        else:
            assert s_ref_seq is not None and f_ref_seq is not None
            h_zero = torch.zeros(B, WM_HIDDEN, dtype=s0.dtype, device=s0.device)
            for k in range(H):
                s_k = s_ref_seq[:, k]
                f_k = f_ref_seq[:, k]
                s_next, f_next, _ = self.step_model(s_k, f_k, h_zero, u_seq[:, k], xi)
                s_preds.append(s_next)
                f_preds.append(f_next)
        return torch.stack(s_preds, dim=1), torch.stack(f_preds, dim=1)


def _eval_two_phase_spline(knots: np.ndarray, T: int = 90) -> np.ndarray:
    """
    Converts compact 9D spline vector `[u1(4), u2(4), sw_raw(1)]` into a smooth T-step
    piecewise action sequence (`T = 90` ticks) with a 4-tick cosine transition around `t_sw`.
    """
    u1 = np.clip(knots[:4], -1.0, 1.0)
    u2 = np.clip(knots[4:8], -1.0, 1.0)
    t_sw = float(np.clip(knots[8], 0.0, float(T - 6)))
    ts = np.arange(T, dtype=np.float64)
    w = 1.0 / (1.0 + np.exp(-np.clip((ts - t_sw) / 1.8, -20.0, 20.0)))
    seq = (1.0 - w[:, None]) * u1[None, :] + w[:, None] * u2[None, :]
    return np.clip(seq, -1.0, 1.0)


def pretrain_multistep_world_model(
    env_pretrain: CountedPhase6DEnv,
    pretrain_seed: int = 9600,
    n_episodes_per_proto: int = 40,
    probe_agent_factory: Optional[Any] = None,
) -> Tuple[MultiStepContactWorldModel, Dict[str, Any]]:
    """
    Self-supervised pretraining of `MultiStepContactWorldModel` (`F_psi`) strictly on
    DISJOINT pre-test seed `9600` (ZERO overlap with held-out test seeds `8100..8104`!).
    Every single pretraining episode is counted in `env_pretrain.ledger` (`wm_pretrain` / `nominal_fit`).
    Uses a real `Phase6DTriadicAgent` fitted on disjoint `pretrain_seed` to collect `xi_proto`,
    so `xi_att1` is 100% distribution-matched between pretraining and held-out test seeds!
    """
    rng = np.random.default_rng(int(pretrain_seed))
    proto_specs: List[V3WorldSpec] = [
        V3_REGIMES["Cup_Nominal"],
        V3_REGIMES["Cup_FragileGlass"],
        V3_REGIMES["Cup_HeavySlippery"],
        V3_REGIMES["Drawer_Normal"],
        V3_REGIMES["Drawer_Sticky"],
        V3_REGIMES["Drawer_PushToRelease"],
        V3_REGIMES["Drawer_InterlockSideLatch"],
        V3_REGIMES["Peg_Nominal"],
        V3_REGIMES["Peg_OffsetPos"],
        V3_REGIMES["Peg_OffsetNeg"],
        V3WorldSpec("Pre_Peg_DiagA", "peg_insert", "pre_diag_a", socket_offset=(0.012, -0.009), damage_force_limit=45.0),
        V3WorldSpec("Pre_Peg_DiagB", "peg_insert", "pre_diag_b", socket_offset=(-0.012, 0.009), damage_force_limit=45.0),
    ]

    if probe_agent_factory is None:
        from developmental_v3.v3_latent_stack import train_v3_nominal_latent_stack
        from developmental_v3.phase6d.v3_phase6d_agent import Phase6DTriadicAgent, Phase6DConfig
        jepa_p, jnet_p, base_p, twin_p, _ = call_preserving_global_rng(
            lambda: train_v3_nominal_latent_stack(env_pretrain, seed=int(pretrain_seed))
        )
        probe_agent_factory = lambda: Phase6DTriadicAgent(
            jepa_p, jnet_p, base_p, twin_p, cfg=Phase6DConfig(), seed=int(pretrain_seed)
        )

    dataset: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for pi, spec in enumerate(proto_specs):
        # Collect 3 real Attempt-1 probe traces from the disjoint pretrain-seed agent!
        xi_samples: List[np.ndarray] = []
        for p_rep in range(3):
            ag_p = probe_agent_factory()
            ag_p.reset_episode()
            env_pretrain.rollout_counted(
                spec,
                ag_p.act,
                on_step_feedback=ag_p.on_step_feedback,
                reset_seed=pi * 100 + p_rep + 1,
                bucket="wm_pretrain",
            )
            tr_p = ag_p.export_attempt1_trace()
            xi_s, _, _, _, _ = extract_intrinsic_compliance_context(tr_p)
            xi_samples.append(xi_s)
        xi_proto = np.mean(xi_samples, axis=0).astype(np.float32)

        for ei in range(n_episodes_per_proto):
            if spec.task_family == "drawer":
                mode_e = ei % 8
                if mode_e in (0, 1):
                    knots = np.array([rng.uniform(0.76, 0.98), rng.uniform(-0.06, 0.06), 0.0, 0.0, rng.uniform(-0.72, -0.34), 0.0, 0.0, 0.0, rng.uniform(18, 28)])
                elif mode_e in (2, 3):
                    knots = np.array([rng.uniform(0.14, 0.32), rng.uniform(0.76, 0.98), 0.0, 0.0, rng.uniform(-0.72, -0.34), 0.0, 0.0, 0.0, rng.uniform(20, 30)])
                elif mode_e == 4:
                    knots = np.array([rng.uniform(0.14, 0.32), rng.uniform(-0.96, -0.74), 0.0, 0.0, rng.uniform(-0.72, -0.34), 0.0, 0.0, 0.0, rng.uniform(20, 30)])
                elif mode_e in (5, 6):
                    knots = np.array([rng.uniform(-0.88, -0.38), rng.uniform(-0.08, 0.08), 0.0, 0.0, rng.uniform(-0.88, -0.38), 0.0, 0.0, 0.0, rng.uniform(14, 42)])
                else:
                    knots = np.concatenate([rng.uniform(-0.95, 0.95, 4), rng.uniform(-0.95, 0.95, 4), [rng.uniform(10, 48)]])
            elif spec.task_family == "cup_lift":
                ug = float(rng.uniform(0.12, 0.85))
                uz = float(rng.uniform(0.24, 0.80))
                knots = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), uz * 0.32, ug, rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), uz, ug, rng.uniform(6, 20)])
            else:
                dx, dy = float(rng.uniform(-0.36, 0.36)), float(rng.uniform(-0.36, 0.36))
                uz = float(rng.uniform(-0.38, -0.18))
                knots = np.array([dx, dy, uz * 0.8, 0.0, dx * 0.25, dy * 0.25, uz, 0.0, rng.uniform(12, 28)])
            u_full = _eval_two_phase_spline(knots, T=90)
            c2 = [0]
            def _ep_pol(obs, u_f=u_full, c=c2):
                idx = min(c[0], 89); c[0] += 1
                return u_f[idx]
            o_e = env_pretrain.rollout_counted(spec, _ep_pol, reset_seed=pi * 1000 + ei * 13 + 7, bucket="wm_pretrain")
            idx_s = np.arange(0, 90, 2)
            s_sub = np.vstack([o_e.obs_seq[idx_s, :10], o_e.obs_seq[-1:, :10]]).astype(np.float32)
            f_sub = np.vstack([o_e.obs_seq[idx_s, 21:22], o_e.obs_seq[-1:, 21:22]]).astype(np.float32)
            u_sub = u_full[idx_s].astype(np.float32)
            xi_noisy = (xi_proto + rng.normal(0.0, 0.08, size=XI_DIM)).astype(np.float32)
            dataset.append((s_sub, f_sub, u_sub, xi_noisy))

    S_all = torch.as_tensor(np.stack([x[0] for x in dataset], axis=0), dtype=torch.float32)
    F_all = torch.as_tensor(np.stack([x[1] for x in dataset], axis=0), dtype=torch.float32)
    U_all = torch.as_tensor(np.stack([x[2] for x in dataset], axis=0), dtype=torch.float32)
    XI_all = torch.as_tensor(np.stack([x[3] for x in dataset], axis=0), dtype=torch.float32)

    def _train_wm_loop() -> Tuple[MultiStepContactWorldModel, List[float]]:
        wm_local = MultiStepContactWorldModel(seed=pretrain_seed)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wm_local = wm_local.to(dev)
        wm_local.train()
        S_t, F_t, U_t, XI_t = S_all.to(dev), F_all.to(dev), U_all.to(dev), XI_all.to(dev)
        opt = torch.optim.Adam(wm_local.parameters(), lr=6.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=450, eta_min=5e-4)
        gen = torch.Generator().manual_seed(int(pretrain_seed) + 777)
        N_loc = S_t.shape[0]
        pos_w = torch.tensor([5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=dev).view(1, 1, 10)
        ep_losses: List[float] = []
        for _ in range(450):
            perm = torch.randperm(N_loc, generator=gen).to(dev)
            ep_loss = 0.0
            for b0 in range(0, N_loc, 144):
                idx = perm[b0 : b0 + 144]
                s_pred, f_pred = wm_local.rollout_batch(S_t[idx, 0], F_t[idx, 0], U_t[idx], XI_t[idx], autoregressive=True)
                loss_s = ((s_pred - S_t[idx, 1:]).pow(2) * pos_w).mean()
                loss_f = F.mse_loss(f_pred, F_t[idx, 1:])
                loss = loss_s + 0.8 * loss_f
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wm_local.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.item()) * idx.shape[0]
            sched.step()
            ep_losses.append(ep_loss / N_loc)
        wm_local = wm_local.cpu().eval()
        for p in wm_local.parameters():
            p.requires_grad_(False)
        return wm_local, ep_losses

    wm, losses = call_preserving_global_rng(_train_wm_loop)
    N = int(S_all.shape[0])
    stats = {
        "pretrain_seed": int(pretrain_seed),
        "n_dataset_trajectories": int(N),
        "wm_params": int(sum(p.numel() for p in wm.parameters())),
        "init_rollout_mse": round(losses[0], 5),
        "final_rollout_mse": round(losses[-1], 5),
    }
    return wm, stats


class MultiStepWorldModelPlanner:
    """
    Quiet-Wakefulness Multi-Step Autoregressive CEM Planner + Zero-Collision Shadow Filter.
    ZERO `att1_success`, ZERO `att1_damaged` in `rehearse()`!
    """

    def __init__(
        self,
        wm: MultiStepContactWorldModel,
        cem_iters: int = 6,
        cem_pop: int = 160,
        cem_elites: int = 20,
        shadow_topk: int = 10,
    ) -> None:
        self.wm = wm.eval()
        self.cem_iters = int(cem_iters)
        self.cem_pop = int(cem_pop)
        self.cem_elites = int(cem_elites)
        self.shadow_topk = int(shadow_topk)
        self._nom_baselines: Dict[Tuple[str, bool], Tuple[float, float]] = {}

    def _get_nominal_shadow_baseline(
        self, env: CountedPhase6DEnv, body_mode: str
    ) -> Tuple[float, float]:
        """Measures standard-body nominal smooth jerk & velocity baseline once per rig (NEVER re-scaled by high_inertia!)."""
        key = (body_mode, False)
        if key not in self._nom_baselines:
            u_nom = np.zeros((90, 4), dtype=np.float64)
            if body_mode == "cup_lift":
                u_nom[:, 2] = 0.42; u_nom[:, 3] = 0.30
            elif body_mode == "drawer":
                u_nom[:, 0] = -0.45
            else:
                u_nom[:, 2] = -0.35
            sh = env.shadow_rollout_empty_hand(u_nom, body_mode=body_mode, high_inertia=False)
            self._nom_baselines[key] = (max(sh.jerk_rms_raw, 1e-3), max(sh.vel_peak_raw, 1e-3))
        return self._nom_baselines[key]

    @torch.no_grad()
    def rehearse(
        self,
        trace: Attempt1RawTrace6D,
        autoregressive: bool,
        use_shadow_practice: bool,
        env_shadow: Optional[CountedPhase6DEnv],
        body_mode: str,
        high_inertia: bool,
        seed: int = 0,
    ) -> RehearsalOutput6D:
        """
        Pure sensory-driven Quiet-Wakefulness rehearsal:
          - ZERO `att1_success`, ZERO `att1_damaged` parameters!
          - `autoregressive=True`: rolls `F_psi` forward `H=45` steps autoregressively.
          - `autoregressive=False`: exact `OneStep_Linear_Abl` (1-step local transitions at recorded states).
          - `use_shadow_practice=True`: filters top-K CEM plans via zero-collision (`0.0 N`) empty-hand body.
        """
        rng = np.random.default_rng(int(seed) + 6401)
        xi, d_goal, att1_prog, overload, stall = extract_intrinsic_compliance_context(trace)

        obs = trace.obs_seq.astype(np.float32)
        idx_s = np.arange(0, 90, 2)  # 45 steps
        s_ref = torch.as_tensor(obs[idx_s, :10], dtype=torch.float32)      # [45, 10]
        f_ref = torch.as_tensor(obs[idx_s, 21:22], dtype=torch.float32)    # [45, 1]
        s0 = s_ref[0:1]                                                    # [1, 10]
        f0 = f_ref[0:1]                                                    # [1, 1]
        xi_t = torch.as_tensor(xi, dtype=torch.float32).unsqueeze(0)       # [1, 12]
        d_goal_t = torch.as_tensor(d_goal, dtype=torch.float32)            # [3]

        # Initialize CEM search distribution over 9D 2-phase spline `[u1(4), u2(4), t_sw(1)]`
        ub_mean = np.mean(trace.u_base_seq, axis=0).astype(np.float64)
        mu = np.array([
            ub_mean[0], ub_mean[1], ub_mean[2], ub_mean[3],
            ub_mean[0], ub_mean[1], ub_mean[2], ub_mean[3],
            22.0,
        ], dtype=np.float64)
        std = np.array([0.65, 0.65, 0.45, 0.40, 0.65, 0.45, 0.45, 0.40, 12.0], dtype=np.float64)

        all_knots: List[np.ndarray] = []
        all_u_full: List[np.ndarray] = []
        all_scores: List[float] = []
        n_wm_rollouts = 0

        # Intrinsic force ceiling calibrated to native `obs[21] = tanh(||fw|| / 18.0)`:
        #   - overload > 0.45 (early pinch spike): `f_ceil = 0.58` (~12 N safe fragile zone)
        #   - else: `f_ceil = 0.88` (~25 N soft ceiling discouraging rail slams)
        f_ceil = 0.58 if overload > 0.45 else 0.88
        w_force = 36.0 if overload > 0.45 else 18.0

        # If Attempt 1 already achieved full progress smoothly with low overload (intrinsic, ZERO oracle booleans!),
        # return Attempt-1's clean trajectory directly without disturbing it!
        if stall < 0.20 and overload < 0.20:
            u_keep = trace.act_seq.astype(np.float32)
            return RehearsalOutput6D(
                selected_u_seq=u_keep,
                vis_seq=trace.vis_seq.astype(np.float32),
                zr_seq=trace.zr_seq.astype(np.float32),
                n_wm_rollouts=0,
                n_shadow_rollouts=0,
                shadow_max_ext_force_N=0.0,
                shadow_changed_selection=False,
                intrinsic_overload=float(overload),
                intrinsic_stall=float(stall),
                selected_plan_summary={"u1_x": round(float(u_keep[:, 0].mean()), 3), "u1_y": 0.0, "u1_z": round(float(u_keep[:, 2].mean()), 3), "u1_g": round(float(u_keep[:, 3].mean()), 3), "u2_x": round(float(u_keep[:, 0].mean()), 3), "u2_g": round(float(u_keep[:, 3].mean()), 3), "t_sw": 0.0},
            )

        for it in range(self.cem_iters):
            knots_pop: List[np.ndarray] = []
            if it == 0:
                # 100% template-free uniform random exploration across full 9D spline space [-1, 1]^8 x [4, 56]!
                # ZERO hand-authored maneuver templates!
                for _ in range(self.cem_pop):
                    k_samp = np.empty(9, dtype=np.float64)
                    k_samp[:8] = rng.uniform(-1.0, 1.0, size=8)
                    k_samp[8] = float(rng.uniform(4.0, 56.0))
                    knots_pop.append(k_samp)
            else:
                while len(knots_pop) < self.cem_pop:
                    k_samp = mu + rng.normal(0.0, 1.0, size=9) * std
                    k_samp[:8] = np.clip(k_samp[:8], -1.0, 1.0)
                    k_samp[8] = float(np.clip(k_samp[8], 4.0, 56.0))
                    knots_pop.append(k_samp)

            u_full_batch = np.stack([_eval_two_phase_spline(kp, T=90) for kp in knots_pop], axis=0)  # [B, 90, 4]
            u_sub_t = torch.as_tensor(u_full_batch[:, idx_s, :], dtype=torch.float32)               # [B, 45, 4]
            B = u_sub_t.shape[0]
            s_pred, f_pred = self.wm.rollout_batch(
                s0.expand(B, -1),
                f0.expand(B, -1),
                u_sub_t,
                xi_t.expand(B, -1),
                autoregressive=autoregressive,
                s_ref_seq=s_ref.unsqueeze(0).expand(B, -1, -1),
                f_ref_seq=f_ref.unsqueeze(0).expand(B, -1, -1),
            )
            n_wm_rollouts += B

            # IDENTICAL progress equation for BOTH `autoregressive=True` and `OneStep_Linear_Abl` (`autoregressive=False`)!
            dq_goal = ((s_pred[:, -8:, :3] - s0[:, :3].unsqueeze(1)) * 0.15 * d_goal_t.view(1, 1, 3)).sum(dim=-1).mean(dim=1)

            # 2. Predicted hardware contact force overload across the horizon
            f_over = torch.relu(f_pred.squeeze(-1) - f_ceil)
            f_pen = f_over.pow(2).mean(dim=1) + 0.8 * f_over.max(dim=1).values.pow(2)

            # 3. Preserve gentle positive grip when lifting (purely from own `u_base` grip > 0.25)
            grip_pen = torch.zeros(B)
            if ub_mean[3] > 0.25:
                u_g = u_sub_t[:, :, 3]
                g_hi = 0.22 if overload > 0.45 else 0.85
                grip_pen = 14.0 * torch.relu(0.16 - u_g).pow(2).mean(dim=1) + 14.0 * torch.relu(u_g - g_hi).pow(2).mean(dim=1)

            # 4. Saturating progress reward (prevents over-pulling past full stroke into rail stops!)
            #    + action effort & velocity penalty discouraging excessive slam commands
            prog_rew = 3.2 * torch.tanh(dq_goal / 0.080)
            u_eff = 0.16 * u_sub_t.pow(2).mean(dim=(1, 2)) + 0.18 * (s_pred[:, :, 5:8].pow(2)).mean(dim=(1, 2))
            sc_t = prog_rew - w_force * f_pen - grip_pen - u_eff
            sc_np = sc_t.numpy().astype(np.float64)

            for kp, uf, scv in zip(knots_pop, u_full_batch, sc_np):
                all_knots.append(kp)
                all_u_full.append(uf)
                all_scores.append(float(scv))

            elite_idx = np.argsort(sc_np)[-self.cem_elites :]
            elites = np.stack([knots_pop[i] for i in elite_idx], axis=0)
            mu = 0.4 * mu + 0.6 * np.mean(elites, axis=0)
            std = np.maximum(0.5 * std + 0.5 * np.std(elites, axis=0), np.array([0.08]*8 + [2.5]))

        order = np.argsort(all_scores)[::-1]
        best_mental_idx = int(order[0])

        # Optional Zero-Collision Empty-Hand Free-Space Shadow Practice (top-K diverse CEM plans!)
        n_shadow = 0
        max_shadow_ext_f = 0.0
        if use_shadow_practice and env_shadow is not None:
            nom_jerk, nom_vel = self._get_nominal_shadow_baseline(env_shadow, body_mode)
            best_sc = all_scores[best_mental_idx]
            topk: List[int] = [best_mental_idx]
            for idx in order:
                if len(topk) >= self.shadow_topk:
                    break
                if all_scores[int(idx)] < best_sc - 0.35:
                    continue
                if all(float(np.mean(np.abs(all_u_full[idx] - all_u_full[j]))) > 0.04 for j in topk):
                    topk.append(int(idx))

            shadow_costs: Dict[int, float] = {}
            for ci in topk:
                sh: ZeroCollisionShadowOutcome = env_shadow.shadow_rollout_empty_hand(
                    all_u_full[ci], body_mode=body_mode, high_inertia=high_inertia
                )
                n_shadow += 1
                max_shadow_ext_f = max(max_shadow_ext_f, sh.max_ext_contact_force_N)
                jerk_norm = sh.jerk_rms_raw / nom_jerk
                vel_norm = sh.vel_peak_raw / nom_vel
                # Single uniform physical executability cost (ZERO high_inertia flag in weights!):
                # normalized against standard-body baseline so high-inertia / underdamped bodies
                # automatically show elevated vel_norm, limit_hit_frac & overshoot_osc in empty space!
                sh_cost = (
                    8.0 * sh.overshoot_osc
                    + 1.35 * max(0.0, vel_norm - 1.50)
                    + 0.90 * sh.limit_hit_frac
                    + 0.10 * max(0.0, jerk_norm - 2.40)
                    + 0.80 * sh.smooth_energy
                )
                shadow_costs[ci] = float(sh_cost)

            sel_idx = int(max(topk, key=lambda ci: all_scores[ci] - shadow_costs[ci]))
        else:
            sel_idx = best_mental_idx

        sel_k = all_knots[sel_idx]
        return RehearsalOutput6D(
            selected_u_seq=all_u_full[sel_idx].astype(np.float32),
            vis_seq=trace.vis_seq.astype(np.float32),
            zr_seq=trace.zr_seq.astype(np.float32),
            n_wm_rollouts=n_wm_rollouts,
            n_shadow_rollouts=n_shadow,
            shadow_max_ext_force_N=float(max_shadow_ext_f),
            shadow_changed_selection=(sel_idx != best_mental_idx),
            intrinsic_overload=float(overload),
            intrinsic_stall=float(stall),
            selected_plan_summary={
                "u1_x": round(float(sel_k[0]), 3),
                "u1_y": round(float(sel_k[1]), 3),
                "u1_z": round(float(sel_k[2]), 3),
                "u1_g": round(float(sel_k[3]), 3),
                "u2_x": round(float(sel_k[4]), 3),
                "u2_g": round(float(sel_k[7]), 3),
                "t_sw": round(float(sel_k[8]), 1),
            },
        )


def codex_fixed_2rule_proposal(trace: Attempt1RawTrace6D, att1_success: bool, att1_damaged: bool) -> np.ndarray:
    """
    Exact implementation of Codex's Phase 6C adversarial 2-line fixed heuristic control:
      - If `att1_damaged`: gentle-grip scaling (`0.28 * u_grip`, `0.85 * u_xyz`)
      - Else if `not att1_success`: scale recorded Attempt-1 commands by `1.8x` (clipped to `[-1, 1]`)
      - Else: keep Attempt-1 unchanged.
    Zero search, zero world model, zero shadow simulation; distilled through the EXACT SAME Sleep!
    """
    u1 = trace.act_seq.astype(np.float64)
    ub = trace.u_base_seq.astype(np.float64)
    if att1_damaged:
        u = ub.copy()
        u[:, :3] = 0.85 * ub[:, :3]
        u[:, 3] = 0.28 * ub[:, 3]
        return np.clip(u, -1.0, 1.0).astype(np.float32)
    if not att1_success:
        return np.clip(1.8 * u1, -1.0, 1.0).astype(np.float32)
    return np.clip(u1, -1.0, 1.0).astype(np.float32)

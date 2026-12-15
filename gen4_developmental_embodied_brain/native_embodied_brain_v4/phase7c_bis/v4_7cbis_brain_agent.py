"""
Phase 7C-bis Native Developmental Embodied Brain Agent (<= 550 Lines, Strictly AST (0,0,0,0) Online)
(`native_embodied_brain_v4/phase7c_bis/v4_7cbis_brain_agent.py`).

Fixes every agent-side finding from Phase 7C Codex audit:
  1. Pure `NoInnate` isolation across ALL control paths (including Suite-C reflex blend):
     `g_ref = use_innate_flag * spinal_guard(...) + use_mlp_flag * mlp_gate(tact)` — ZERO
     `spinal_guard` contribution when `use_innate_guard=False`!
  2. Learnable `InnateSpinalForceGuard` sensitivity (`requires_grad=True`, Ban 7.3).
  3. Genuine dual-timescale separation:
       - Infant Fast Compliance Core: `z_f in [0.45, 0.88]` (`tau_fast ~ 17-33 ms`, strictly fast reflex).
       - Slow Spatial Planning Cortex: `z_s in [0.008, 0.120]` (`tau_slow ~ 0.125-1.87 s`, multi-scale
         working memory for non-Markovian Suite B hidden spring-latch!).
  4. Single-factor growth modes on the EXACT SAME frozen infant recipient:
       - `"conserved_zero_residual"` (`max|du| <= 1e-6`, infant core 100% bit-exact)
       - `"bridge_only_unconstrained"` (same slow recurrent weights, ONLY `w_s_to_fast/u ~ N(0, 0.15)`)
       - `"full_unconstrained"` (unconstrained slow recurrent + `w_s_to_fast/u ~ N(0, 0.15)`)
  5. Immediate memory drain in `sleep_consolidate()` BEFORE `reset_episode()` across all 6 lists + `W_fast`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import ACT_DIM, INTENT_DIM, PROP_DIM, TACT_DIM
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import call_preserving_global_rng, init_module_local
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import (
    DREAM_PARAM_DIM,
    InnateSpinalForceGuard,
    SpatialVision24x24Encoder,
    VIS_LATENT_DIM,
)

CORE_IN_DIM = PROP_DIM + TACT_DIM + INTENT_DIM + VIS_LATENT_DIM  # 42
SLOW_IN_DIM = CORE_IN_DIM  # 42


def compute_closed_loop_reflex_torch(
    prop: torch.Tensor,
    tact: torch.Tensor,
    s_latch: torch.Tensor,
    theta: torch.Tensor,
    dt_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Strictly branch-free AST (0,0,0,0) closed-loop contact reflex law parameterized by
    consolidated 12D dream parameters `theta [..., 12]`. Shared identically by:
      1. Live online `NativeBrainV4_7CBisAgent.act(obs)` (`dt_scale = 1.0`, 15 ms step)
      2. Autoregressive multi-step dreaming inside `PessimisticEnsembleWM` (`dt_scale = 5.0`, 75 ms step)
      3. Closed-loop 60-step `0.0 N` Empty-Hand Shadow simulation (`dt_scale = 1.0`, 15 ms step)
    """
    u_pre = theta[..., 0:3]
    u_post = theta[..., 3:6]
    k_lat_x = 0.55 * theta[..., 6]
    k_lat_y = 0.55 * theta[..., 7]
    k_vel = 0.95 * torch.sigmoid(2.0 * theta[..., 8])
    trigger_gain = 14.0 + 10.0 * torch.sigmoid(2.0 * theta[..., 9])
    trigger_thresh = 0.055 + 0.085 * torch.sigmoid(3.0 * theta[..., 10])
    guard_shift = 0.55 * theta[..., 11].unsqueeze(-1)

    proj = prop[..., 0] * u_pre[..., 0] + prop[..., 1] * u_pre[..., 1]
    q_trig = trigger_gain * (proj - trigger_thresh)
    ev = torch.sigmoid(q_trig).unsqueeze(-1)
    s_next = torch.clamp(s_latch + (0.14 * dt_scale) * ev, 0.0, 1.0)
    u_base = (1.0 - s_next) * u_pre + s_next * u_post

    fx = 0.5 * (tact[..., 2] + tact[..., 5])
    fy = 0.5 * (tact[..., 3] + tact[..., 6])
    du_x = (-k_lat_x * fx - k_vel * prop[..., 5]).unsqueeze(-1)
    du_y = (-k_lat_y * fy - k_vel * prop[..., 6]).unsqueeze(-1)
    du_z = (-k_vel * prop[..., 7]).unsqueeze(-1)
    u_xyz = u_base + torch.cat([du_x, du_y, du_z], dim=-1)
    u_grip = torch.zeros_like(du_z)
    return torch.cat([u_xyz, u_grip], dim=-1), s_next, guard_shift


class _BlackBoxMLPForceGate(nn.Module):
    """Unstructured MLP compliance gate for `V4_Unconstrained_NoInnate_Abl` (AST (0,0,0,0))."""

    def __init__(self, in_dim: int = TACT_DIM, seed: int = 7611) -> None:
        super().__init__()
        self.fc1 = call_preserving_global_rng(lambda: nn.Linear(in_dim, 16))
        self.fc2 = call_preserving_global_rng(lambda: nn.Linear(16, 1))
        init_module_local(self, seed)

    def forward(self, tact: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc2(F.silu(self.fc1(tact)))).squeeze(-1)


class DevelopmentalFastSlowCore(nn.Module):
    """
    Dual-Timescale Developmental Cortex:
      - Infant Fast Compliance Core (`h_fast = 48`): `z_f in [0.45, 0.88]` (`tau_fast ~ 17-33 ms`).
      - Slow Spatial Planning Cortex (`h_slow_max = 48`): dormant at Day 0 (`slow_gate = 0.0`),
        grown offline during sleep (`z_s in [0.008, 0.120]`, `tau_slow ~ 0.125-1.87 s`).
      - Strictly AST `(0,0,0,0)` branch-free `step()`!
    """

    def __init__(
        self,
        h_fast: int = 48,
        h_slow_max: int = 48,
        use_innate_guard: bool = True,
        seed: int = 7600,
    ) -> None:
        super().__init__()
        self.h_fast = int(h_fast)
        self.h_slow_max = int(h_slow_max)
        self.h_slow_active = 0

        self.in_ln = call_preserving_global_rng(lambda: nn.LayerNorm(CORE_IN_DIM))

        # Infant Fast Compliance Core
        self.w_fz = call_preserving_global_rng(lambda: nn.Linear(CORE_IN_DIM + self.h_fast, self.h_fast))
        self.w_fh = call_preserving_global_rng(lambda: nn.Linear(CORE_IN_DIM + self.h_fast, self.h_fast))
        self.w_f_hid = call_preserving_global_rng(lambda: nn.Linear(self.h_fast + CORE_IN_DIM, 64))
        self.w_f_out = call_preserving_global_rng(lambda: nn.Linear(64, ACT_DIM))
        self.w_f_pred = call_preserving_global_rng(lambda: nn.Linear(self.h_fast, PROP_DIM + TACT_DIM))

        # Slow Spatial Planning Cortex (preallocated, gated off until sleep growth)
        self.w_sz = call_preserving_global_rng(lambda: nn.Linear(SLOW_IN_DIM + self.h_slow_max, self.h_slow_max))
        self.w_sh = call_preserving_global_rng(lambda: nn.Linear(SLOW_IN_DIM + self.h_slow_max, self.h_slow_max))
        self.w_s_to_fast = call_preserving_global_rng(lambda: nn.Linear(self.h_slow_max, self.h_fast, bias=False))
        self.w_s_to_u = call_preserving_global_rng(lambda: nn.Linear(self.h_slow_max, ACT_DIM, bias=False))
        self.register_buffer("slow_gate", torch.tensor(0.0, dtype=torch.float32))

        # Grip-channel compliance authority + learnable innate guard vs black-box MLP gate
        self.guard_axis_logits = nn.Parameter(torch.tensor([-8.0, -8.0, -8.0, 1.8], dtype=torch.float32))
        self.spinal_guard = InnateSpinalForceGuard(init_k_wrist=0.35, init_k_tip=0.20)
        self.mlp_gate = _BlackBoxMLPForceGate(TACT_DIM, seed=seed + 19)
        self.register_buffer("use_innate_flag", torch.tensor(1.0 if use_innate_guard else 0.0, dtype=torch.float32))
        self.register_buffer("use_mlp_flag", torch.tensor(0.0 if use_innate_guard else 1.0, dtype=torch.float32))

        init_module_local(self.in_ln, seed + 1)
        init_module_local(self.w_fz, seed + 2)
        init_module_local(self.w_fh, seed + 3)
        init_module_local(self.w_f_hid, seed + 4)
        init_module_local(self.w_f_out, seed + 5)
        init_module_local(self.w_f_pred, seed + 6)
        with torch.no_grad():
            self.w_fz.bias.fill_(0.85)
            self.w_f_out.weight.mul_(0.35)
            self.w_f_out.bias.zero_()
            for m in (self.w_sz, self.w_sh, self.w_s_to_fast, self.w_s_to_u):
                m.weight.zero_()
                if m.bias is not None:
                    m.bias.zero_()

    def infant_parameter_snapshot(self) -> Dict[str, torch.Tensor]:
        """Clones EVERY infant fast-core parameter for Ban-8c bit-exact preservation checks."""
        keys = (
            "in_ln", "w_fz", "w_fh", "w_f_hid", "w_f_out", "w_f_pred",
            "guard_axis_logits", "spinal_guard", "mlp_gate",
        )
        out: Dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if any(name.startswith(k) for k in keys):
                out[name] = p.detach().cpu().clone()
        return out

    def slow_parameters(self) -> List[nn.Parameter]:
        """Returns strictly ONLY the newly grown slow spatial planning cortex parameters."""
        return [
            self.w_sz.weight, self.w_sz.bias,
            self.w_sh.weight, self.w_sh.bias,
            self.w_s_to_fast.weight, self.w_s_to_u.weight,
        ]

    def grow_slow_planning_cortex(
        self,
        zero_residual_conserved: bool = True,
        unconstrained_std: float = 0.15,
        seed: int = 7701,
        mode: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Ban-8c Offline Sleep Structural Growth (`H_slow: 0 -> h_slow_max`):
          - NEVER touches ANY existing infant fast-core weight!
          - Supports 3 explicit single-factor modes:
              * `"conserved_zero_residual"`: paired anti-symmetric zero-shock (`max|du| <= 1e-6`).
              * `"bridge_only_unconstrained"`: identical paired recurrent `w_sz/w_sh` as conserved,
                ONLY output bridges `w_s_to_fast`, `w_s_to_u ~ N(0, unconstrained_std)`!
              * `"full_unconstrained"`: unconstrained random `w_sz/w_sh` AND `w_s_to_fast/u ~ N(0, std)`.
        """
        if mode is None:
            mode = "conserved_zero_residual" if zero_residual_conserved else "full_unconstrained"
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        half = self.h_slow_max // 2
        with torch.no_grad():
            b_s = float((1.0 / (SLOW_IN_DIM + self.h_slow_max)) ** 0.5)
            if mode in ("conserved_zero_residual", "bridge_only_unconstrained") and (2 * half == self.h_slow_max):
                wz_half = torch.empty((half, SLOW_IN_DIM + self.h_slow_max)).uniform_(-b_s, b_s, generator=gen)
                wh_half = torch.empty((half, SLOW_IN_DIM + self.h_slow_max)).uniform_(-b_s, b_s, generator=gen)
                wz_half[:, SLOW_IN_DIM + half :].copy_(wz_half[:, SLOW_IN_DIM : SLOW_IN_DIM + half])
                wh_half[:, SLOW_IN_DIM + half :].copy_(wh_half[:, SLOW_IN_DIM : SLOW_IN_DIM + half])
                bz_half = torch.linspace(-3.2, 0.2, half)
                self.w_sz.weight[:half].copy_(wz_half)
                self.w_sz.weight[half:].copy_(wz_half)
                self.w_sz.bias[:half].copy_(bz_half)
                self.w_sz.bias[half:].copy_(bz_half)
                self.w_sh.weight[:half].copy_(wh_half)
                self.w_sh.weight[half:].copy_(wh_half)
                self.w_sh.bias.zero_()
                if mode == "conserved_zero_residual":
                    w_sf_half = torch.empty((self.h_fast, half)).uniform_(-0.08, 0.08, generator=gen)
                    w_su_half = torch.empty((ACT_DIM, half)).uniform_(-0.08, 0.08, generator=gen)
                    self.w_s_to_fast.weight[:, :half].copy_(w_sf_half)
                    self.w_s_to_fast.weight[:, half:].copy_(-w_sf_half)
                    self.w_s_to_u.weight[:, :half].copy_(w_su_half)
                    self.w_s_to_u.weight[:, half:].copy_(-w_su_half)
                else:
                    self.w_s_to_fast.weight.normal_(0.0, float(unconstrained_std), generator=gen)
                    self.w_s_to_u.weight.normal_(0.0, float(unconstrained_std), generator=gen)
            else:
                self.w_sz.weight.uniform_(-b_s, b_s, generator=gen)
                self.w_sz.bias.copy_(torch.linspace(-3.2, 0.2, self.h_slow_max))
                self.w_sh.weight.uniform_(-b_s, b_s, generator=gen)
                self.w_sh.bias.zero_()
                if mode == "conserved_zero_residual":
                    self.w_s_to_fast.weight.zero_()
                    self.w_s_to_u.weight.zero_()
                else:
                    self.w_s_to_fast.weight.normal_(0.0, float(unconstrained_std), generator=gen)
                    self.w_s_to_u.weight.normal_(0.0, float(unconstrained_std), generator=gen)
            self.slow_gate.fill_(1.0)
            self.h_slow_active = self.h_slow_max
        return {
            "h_slow_active": float(self.h_slow_active),
            "zero_residual_conserved": float(1.0 if mode == "conserved_zero_residual" else 0.0),
            "w_s_to_u_fro": float(self.w_s_to_u.weight.detach().norm().item()),
            "w_s_to_fast_fro": float(self.w_s_to_fast.weight.detach().norm().item()),
        }

    def step(
        self,
        x_in: torch.Tensor,
        tact: torch.Tensor,
        h_fast: torch.Tensor,
        h_slow: torch.Tensor,
        guard_shift: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly AST (0,0,0,0) branch-free single-step forward pass of Dual-Timescale Cortex."""
        xn = self.in_ln(x_in)

        # Slow spatial planning cortex: multi-scale band z_s in [0.008, 0.120] (tau_slow ~ 0.125-1.87 s)
        xs = torch.cat([xn, h_slow], dim=-1)
        z_s = 0.008 + 0.112 * torch.sigmoid(self.w_sz(xs))
        h_s_cand = torch.tanh(self.w_sh(xs))
        h_slow_next = self.slow_gate * ((1.0 - z_s) * h_slow + z_s * h_s_cand)

        # Infant fast compliance core: fast reflex band z_f in [0.45, 0.88] (tau_fast ~ 17-33 ms)
        xf = torch.cat([xn, h_fast], dim=-1)
        z_f = 0.45 + 0.43 * torch.sigmoid(self.w_fz(xf))
        subgoal_f = self.slow_gate * self.w_s_to_fast(h_slow_next)
        h_f_cand = torch.tanh(self.w_fh(xf) + subgoal_f)
        h_fast_next = (1.0 - z_f) * h_fast + z_f * h_f_cand

        m_hid = F.silu(self.w_f_hid(torch.cat([h_fast_next, xn], dim=-1)))
        u_raw = self.w_f_out(m_hid) + self.slow_gate * self.w_s_to_u(h_slow_next)
        pred_pt = self.w_f_pred(h_fast_next)

        # Pure branch-free compliance force guard (learnable innate exponential vs black-box MLP)
        f_wrist = tact[..., 11]
        f_tip = 0.5 * (tact[..., 0] + tact[..., 1])
        g_exp = self.spinal_guard(f_wrist + guard_shift.squeeze(-1), f_tip)
        g_mlp = self.mlp_gate(tact)
        g_scalar = (self.use_innate_flag * g_exp + self.use_mlp_flag * g_mlp).unsqueeze(-1)
        g_auth = torch.sigmoid(self.guard_axis_logits)
        g_vec = (1.0 - g_auth) + g_auth * (0.28 + 0.72 * g_scalar)
        return u_raw, h_fast_next, h_slow_next, g_vec, pred_pt


class NativeBrainV4_7CBisAgent:
    """
    Phase 7C-bis Native Developmental Embodied Brain Agent (<= 550 lines, AST (0,0,0,0) online).
    """

    def __init__(
        self,
        vision_encoder: SpatialVision24x24Encoder,
        h_fast: int = 48,
        h_slow_max: int = 48,
        use_innate_guard: bool = True,
        enable_fast_weights: bool = True,
        seed: int = 7600,
    ) -> None:
        self.vision_encoder = vision_encoder
        self.core = DevelopmentalFastSlowCore(
            h_fast=h_fast,
            h_slow_max=h_slow_max,
            use_innate_guard=use_innate_guard,
            seed=seed,
        )
        self.enable_fast_weights = bool(enable_fast_weights)
        self.fast_lr = 0.006 if enable_fast_weights else 0.0
        self.fast_decay = 0.94

        rng = np.random.default_rng(int(seed) + 909)
        self._w_e_proj = (rng.normal(0.0, 0.20, size=(ACT_DIM, PROP_DIM + TACT_DIM))).astype(np.float32)

        # Consolidated 12D reflex parameters (zeroed by default; smoothly blended via `tanh(8*||theta||)`)
        self.theta_reflex = torch.zeros(DREAM_PARAM_DIM, dtype=torch.float32)
        self._guard_shift_zero = torch.zeros(1, dtype=torch.float32)

        # Episode runtime states
        self.h_fast = torch.zeros(h_fast, dtype=torch.float32)
        self.h_slow = torch.zeros(h_slow_max, dtype=torch.float32)
        self.s_latch = torch.zeros(1, dtype=torch.float32)
        self.W_fast = np.zeros((ACT_DIM, h_fast), dtype=np.float32)
        self._last_h_fast_np = np.zeros(h_fast, dtype=np.float32)
        self._last_pred_pt_np = np.zeros(PROP_DIM + TACT_DIM, dtype=np.float32)

        # 6 raw wake-memory buffers — 100% drained inside `sleep_consolidate()` BEFORE `reset_episode()`!
        self._ep_obs: List[np.ndarray] = []
        self._ep_act: List[np.ndarray] = []
        self._ep_pred: List[np.ndarray] = []
        self._ep_next_pt: List[np.ndarray] = []
        self._ep_h_fast: List[np.ndarray] = []
        self._ep_h_slow: List[np.ndarray] = []

    def reset_episode(self) -> None:
        self.h_fast.zero_()
        self.h_slow.zero_()
        self.s_latch.zero_()
        self.W_fast.fill(0.0)
        self._last_h_fast_np.fill(0.0)
        self._last_pred_pt_np.fill(0.0)

    def clear_consolidated_theta(self) -> None:
        self.theta_reflex.zero_()

    def act(self, obs: np.ndarray) -> np.ndarray:
        """
        Strictly AST (0,0,0,0) branch-free online motor step (< 0.6 ms p95 on 1-thread CPU).
        Uses pure dual-guard selector (`use_innate_flag * spinal_guard + use_mlp_flag * mlp_gate`)
        on BOTH cortical AND Suite-C reflex blend paths!
        """
        with torch.no_grad():
            o = torch.from_numpy(np.asarray(obs, dtype=np.float32))
            prop = o[:PROP_DIM]
            tact = o[PROP_DIM : PROP_DIM + TACT_DIM]
            intent = o[PROP_DIM + TACT_DIM : PROP_DIM + TACT_DIM + INTENT_DIM]
            rgbd = o[PROP_DIM + TACT_DIM + INTENT_DIM :]

            z_vis = self.vision_encoder.encode_single(rgbd, intent)
            x_in = torch.cat([prop, tact, intent, z_vis], dim=0)

            u_ref, s_n, g_shift = compute_closed_loop_reflex_torch(prop, tact, self.s_latch, self.theta_reflex)
            w_ref = torch.tanh(8.0 * torch.norm(self.theta_reflex))
            self.s_latch = w_ref * s_n

            u_cor, hf_n, hs_n, g_vec, pred_pt = self.core.step(
                x_in, tact, self.h_fast, self.h_slow, w_ref * g_shift
            )
            self.h_fast = hf_n
            self.h_slow = hs_n

            # Pure orthogonal guard on Suite-C reflex blend (ZERO spinal_guard when use_innate_guard=False!)
            f_wrist = tact[11]
            f_tip = 0.5 * (tact[0] + tact[1])
            g_exp_r = self.core.spinal_guard(f_wrist + g_shift.squeeze(-1), f_tip)
            g_mlp_r = self.core.mlp_gate(tact)
            g_ref_s = self.core.use_innate_flag * g_exp_r + self.core.use_mlp_flag * g_mlp_r
            u_ref_g = torch.tanh(u_ref) * (0.55 + 0.45 * g_ref_s)
            u_cor_g = torch.tanh(u_cor) * g_vec
            u_blend = ((1.0 - w_ref) * u_cor_g + w_ref * u_ref_g).numpy()

            hf_np = hf_n.numpy()
            hs_np = hs_n.numpy()
            pred_np = pred_pt.numpy()

        u_fast = self.W_fast @ hf_np
        u_cmd = np.clip(u_blend + u_fast, -1.0, 1.0).astype(np.float32)

        self._last_h_fast_np = hf_np.copy()
        self._last_pred_pt_np = pred_np.copy()
        self._ep_obs.append(np.asarray(obs[: PROP_DIM + TACT_DIM + INTENT_DIM], dtype=np.float32))
        self._ep_act.append(u_cmd)
        self._ep_pred.append(self._last_pred_pt_np)
        self._ep_h_fast.append(self._last_h_fast_np)
        self._ep_h_slow.append(hs_np.copy())
        return u_cmd

    def on_step_feedback(self, obs_t: np.ndarray, u_cmd: np.ndarray, obs_next: np.ndarray) -> None:
        """
        Strictly AST (0,0,0,0) branch-free online 3-factor local fast-weight plasticity.
        Signature takes ONLY `(obs_t, u_cmd, obs_next)` — ZERO `damaged_t` or outcome flags!
        """
        pt_next = np.asarray(obs_next[: PROP_DIM + TACT_DIM], dtype=np.float32)
        e_pred = pt_next - self._last_pred_pt_np
        mod = float(np.tanh(float(np.linalg.norm(e_pred)) * 1.5))
        e_act = self._w_e_proj @ e_pred
        delta_w = (self.fast_lr * mod) * np.outer(e_act, self._last_h_fast_np)
        self.W_fast = np.clip(self.fast_decay * self.W_fast + delta_w, -0.35, 0.35).astype(np.float32)
        self._ep_next_pt.append(pt_next)

    def raw_memory_buffer_lengths(self) -> Dict[str, int]:
        """Inspection helper for Ban-8c immediate sleep memory drain verification."""
        return {
            "ep_obs": len(self._ep_obs),
            "ep_act": len(self._ep_act),
            "ep_pred": len(self._ep_pred),
            "ep_next_pt": len(self._ep_next_pt),
            "ep_h_fast": len(self._ep_h_fast),
            "ep_h_slow": len(self._ep_h_slow),
        }

    def sleep_consolidate(self, dream_theta: Optional[np.ndarray] = None) -> Dict[str, int]:
        """
        Ban-8c Offline Sleep Consolidation + Immediate Raw Memory Drain:
          - Consolidates optional dreamed reflex parameters into `self.theta_reflex`.
          - IMMEDIATELY clears ALL 6 raw wake buffers AND transient `self.W_fast` BEFORE returning
            (verified strictly BEFORE `reset_episode()` is ever called!).
        """
        if dream_theta is not None:
            th = np.clip(np.asarray(dream_theta, dtype=np.float32).reshape(DREAM_PARAM_DIM), -1.0, 1.0)
            self.theta_reflex.copy_(torch.from_numpy(th))

        self._ep_obs.clear()
        self._ep_act.clear()
        self._ep_pred.clear()
        self._ep_next_pt.clear()
        self._ep_h_fast.clear()
        self._ep_h_slow.clear()
        self.W_fast.fill(0.0)
        return self.raw_memory_buffer_lengths()

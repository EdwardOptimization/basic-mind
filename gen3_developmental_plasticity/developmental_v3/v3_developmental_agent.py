"""
Phase 6A (V3): Zero-Crutch Developmental Plasticity Agent with Open Pluggable Sleep Morphogenesis
(`developmental_plasticity_v3/v3_developmental_agent.py`, <= 550 lines).

UPGRADED ANTI-CRUTCH CONTRACT (Bans 1-6):
  - Ban 1: ZERO privileged 3D coordinates (`y_next` / `y_err_next` absent), ZERO synthetic `vis_v`.
  - Ban 2: ZERO `step_idx` gates.
  - Ban 3: Pure closed-loop physical-outcome & survival credit assignment (ZERO `w_star`, ZERO regime labels).
  - Ban 4: ZERO cached raw visual or sensory vectors after Sleep (`active_wake_buffer_size() == 0`).
  - Ban 5: ZERO `ast.If`, ZERO `ast.IfExp`, ZERO comparisons, ZERO boolean ops inside `act()`,
           `on_step_feedback()`, and `DevelopmentalNeuromodCore.step()`.
  - Ban 6a/b/d: ZERO `task_cue`, ZERO `damaged_t` callback, ZERO direct carriage pose in `phi` (`36D`
           O(12)-invariant sensory-motor input), and exact function-preserving sleep growth (`<= 1e-6`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from developmental_v3.v3_growth_operators import (
    GrowthOperator,
    SlowHierarchyStackOperator,
    WidthMitosisOperator,
)
from developmental_v3.v3_latent_stack import (
    V3LatentJacobianNet,
    V3LatentNominalRefTwin,
    V3SensoryLatentJEPA,
    V3SlowBaseMLP,
    extract_geom_sensory,
)
from developmental_v3.cortical_memory import CorticalFamiliarityAE


class CorticalPhaseAdapter(nn.Module):
    """Parametric O(12)-invariant cortical skill adapter with fixed `(p_lat [4D], r_agg [H_f])` interface across growth."""

    def __init__(self, vis_dim: int = 16, lat_dim: int = 4, rec_dim: int = 7, act_dim: int = 4, ctx_dim: int = 24) -> None:
        super().__init__()
        self.vis_dim, self.lat_dim, self.rec_dim, self.act_dim = vis_dim, lat_dim, rec_dim, act_dim
        self.zr_dim = lat_dim + rec_dim
        self.ctx_trunk = nn.Sequential(
            nn.Linear(vis_dim, 48), nn.LayerNorm(48), nn.SiLU(),
            nn.Linear(48, ctx_dim), nn.LayerNorm(ctx_dim), nn.SiLU(),
        )
        self.head_zr_mu = nn.Linear(ctx_dim, self.zr_dim)
        self.head_zr_std = nn.Linear(ctx_dim, self.zr_dim)
        self.act_trunk = nn.Sequential(
            nn.Linear(ctx_dim + self.zr_dim, 48), nn.LayerNorm(48), nn.SiLU(),
            nn.Linear(48, 32), nn.LayerNorm(32), nn.SiLU(),
        )
        self.head_u = nn.Linear(32, act_dim)
        nn.init.normal_(self.ctx_trunk[0].weight, std=1.0)
        for h in (self.head_zr_mu, self.head_u):
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        nn.init.zeros_(self.head_zr_std.weight); self.head_zr_std.bias.data.fill_(-1.0)

    def encode_ctx(self, v: torch.Tensor) -> torch.Tensor:
        return self.ctx_trunk(F.normalize(v, dim=-1, eps=1e-8))

    def zr_prior(self, z_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.tanh(self.head_zr_mu(z_ctx)), 0.08 + 0.50 * torch.sigmoid(self.head_zr_std(z_ctx))

    def forward_u(self, z_ctx: torch.Tensor, zr: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head_u(self.act_trunk(torch.cat([z_ctx, zr], dim=-1))))


class DevelopmentalNeuromodCore(nn.Module):
    """
    Unified Branch-Free Developmental Multi-Timescale Neuromodulatory Core (ZERO `if-else` in `step()`!).
    Starts as an Infant Core (`n_branches=1, h_fast=7, h_slow=0` -> 440 params) and grows offline during Sleep
    via pluggable function-preserving operators (`WidthMitosisOperator`, `SlowHierarchyStackOperator`, or both).

    36D strictly O(12)-invariant, Pose-Free, Task-Cue-Free, Damage-Label-Free input `phi`:
      v_lat(4) + s_lat(4) + e_lat(4) + p_lat(4) + tact_hw(11: tL,tR,fL3,fR3,tw_x,tw_y,||fw||)
      + prop_vel(4) + u_prev(4) + epi(1) = 36D.
    """

    IN_DIM = 36
    OUT_DIM = 11

    def __init__(self, n_branches: int = 1, h_fast: int = 7, h_slow: int = 0) -> None:
        super().__init__()
        self.n_branches, self.h_fast, self.h_slow = int(n_branches), int(h_fast), int(h_slow)
        K, Hf, Hs, D, O = self.n_branches, self.h_fast, self.h_slow, self.IN_DIM, self.OUT_DIM
        self.router_w, self.router_b = nn.Parameter(torch.zeros(K, D)), nn.Parameter(torch.zeros(K))
        self.w_in_f, self.b_in_f = nn.Parameter(torch.empty(K, Hf, D)), nn.Parameter(torch.zeros(K, Hf))
        self.w_rec_f = nn.Parameter(torch.empty(K, Hf, Hf))
        self.tau_fast = nn.Parameter(torch.linspace(-2.0, -0.3, Hf).unsqueeze(0).repeat(K, 1))
        self.w_out_f, self.b_out_f = nn.Parameter(torch.empty(K, O, Hf)), nn.Parameter(torch.zeros(K, O))
        self.w_in_s, self.b_in_s = nn.Parameter(torch.empty(Hs, D + Hf)), nn.Parameter(torch.zeros(Hs))
        self.w_rec_s = nn.Parameter(torch.empty(Hs, Hs))
        self.tau_slow = nn.Parameter(torch.linspace(-3.8, -2.2, Hs) if Hs > 0 else torch.empty(0))
        self.w_out_s = nn.Parameter(torch.zeros(O, Hs))
        self.register_buffer("recomp_scale", torch.tensor([2.0, 2.0, 2.0, 1.35], dtype=torch.float32))
        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            if self.n_branches > 1: nn.init.normal_(self.router_w, std=0.06)
            nn.init.normal_(self.w_in_f, std=0.08); nn.init.normal_(self.w_rec_f, std=0.30); nn.init.normal_(self.w_out_f, std=0.05)
            init_b = torch.tensor([0.6, 0.6, 0.6, -1.2, 0.0, 0.0, 0.0, 0.0, -1.4, 2.0, -1.0], dtype=torch.float32)
            self.b_out_f.copy_(init_b.unsqueeze(0).repeat(self.n_branches, 1))
            if self.h_slow > 0:
                nn.init.normal_(self.w_in_s, std=0.08); nn.init.normal_(self.w_rec_s, std=0.25); nn.init.zeros_(self.w_out_s)

    def step(
        self, phi: torch.Tensor, r_f_prev: torch.Tensor, r_s_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly branch-free (0 If / 0 IfExp / 0 Compare / 0 BoolOp) developmental CTRNN step."""
        g_route = torch.softmax(F.linear(phi, self.router_w, self.router_b), dim=-1)
        lam_f = torch.sigmoid(self.tau_fast)
        pre_f = (
            torch.einsum("bi,khi->bkh", phi, self.w_in_f)
            + self.b_in_f.unsqueeze(0)
            + torch.einsum("bkh,kjh->bkj", r_f_prev, self.w_rec_f)
        )
        r_f_new = (1.0 - lam_f.unsqueeze(0)) * r_f_prev + lam_f.unsqueeze(0) * torch.tanh(pre_f)
        raw_f = torch.einsum("bkh,koh->bko", r_f_new, self.w_out_f) + self.b_out_f.unsqueeze(0)
        raw_fast = torch.einsum("bk,bko->bo", g_route, raw_f)
        r_f_agg = torch.einsum("bk,bkh->bh", g_route, r_f_new)

        s_in = torch.cat([phi, r_f_agg], dim=-1)
        lam_s = torch.sigmoid(self.tau_slow)
        pre_s = F.linear(s_in, self.w_in_s, self.b_in_s) + F.linear(r_s_prev, self.w_rec_s)
        r_s_new = (1.0 - lam_s.unsqueeze(0)) * r_s_prev + lam_s.unsqueeze(0) * torch.tanh(pre_s)
        raw = raw_fast + F.linear(r_s_new, self.w_out_s)

        alpha = 1.45 * torch.sigmoid(raw[..., 0:4])
        du_recomp = self.recomp_scale * torch.tanh(raw[..., 4:8])
        eta_fast = 0.50 * torch.sigmoid(raw[..., 8])
        gamma_w = 0.65 + 0.345 * torch.sigmoid(raw[..., 9])
        beta_damp = 0.65 * torch.sigmoid(raw[..., 10])
        return r_f_new, r_s_new, r_f_agg, g_route, alpha, du_recomp, eta_fast, gamma_w, beta_damp

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def active_flops_per_step(self) -> int:
        """Exact analytical MAC*2 FLOPs per control step for Iso-FLOPs reporting."""
        K, Hf, Hs, D, O = self.n_branches, self.h_fast, self.h_slow, self.IN_DIM, self.OUT_DIM
        macs = K * D + K * (Hf * D + Hf * Hf + O * Hf) + Hs * (D + Hf + Hs + O)
        return int(2 * macs)

    def topology_dict(self) -> Dict[str, int]:
        return {"n_branches": self.n_branches, "h_fast": self.h_fast, "h_slow": self.h_slow, "params": self.param_count()}

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([p.detach().cpu().numpy().ravel() for p in self.parameters()]).astype(np.float64)

    def set_flat_params(self, flat: np.ndarray) -> None:
        off = 0
        with torch.no_grad():
            for p in self.parameters():
                n = p.numel()
                p.copy_(torch.as_tensor(flat[off : off + n].reshape(p.shape), dtype=p.dtype))
                off += n


@dataclass
class V3Config:
    obs_dim: int = 166; prop_dim: int = 10; tact_dim: int = 12; vis_dim: int = 16
    lat_dim: int = 12; act_dim: int = 4; hid_dim: int = 64
    trace_gamma: float = 0.45; jac_damping: float = 0.35; fam_tau: float = 0.105; surp_decay: float = 3.0
    sleep_interval_eps: int = 10; max_wake_buf: int = 24; sleep_lead: int = 0; grip_touch_guard: float = 4.0
    use_wake_sleep: bool = True; use_rem_dreams: bool = True; use_phase_in_sleep: bool = False
    use_neuromod: bool = True; use_fast_weights: bool = True


class DevelopmentalPlasticityV3Agent(nn.Module):
    """
    Phase 6A (V3) Zero-Crutch Developmental Lifelong Agent (<= 550 lines, AST `(0, 0, 0, 0)` online loop).
    """

    def __init__(
        self,
        jepa: V3SensoryLatentJEPA,
        jnet: V3LatentJacobianNet,
        base_net: V3SlowBaseMLP,
        twin_net: V3LatentNominalRefTwin,
        neuromod: DevelopmentalNeuromodCore,
        cfg: Optional[V3Config] = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.jepa = copy.deepcopy(jepa).eval()
        self.jnet = copy.deepcopy(jnet).eval()
        self.base_net = copy.deepcopy(base_net).eval()
        self.twin_net = copy.deepcopy(twin_net).eval()
        self.neuromod = copy.deepcopy(neuromod).eval()
        for m in (self.jepa, self.jnet, self.base_net, self.twin_net, self.neuromod):
            for p in m.parameters():
                p.requires_grad_(False)

        self.cfg = cfg if cfg is not None else V3Config()
        torch.manual_seed(seed + 707)
        self.fam_ae = CorticalFamiliarityAE(vis_dim=self.cfg.vis_dim).eval()
        self.cortical_adapter = CorticalPhaseAdapter(
            vis_dim=self.cfg.vis_dim, lat_dim=self.cfg.act_dim,
            rec_dim=self.neuromod.h_fast, act_dim=self.cfg.act_dim,
        ).eval()

        prng = np.random.default_rng(seed + 31337)
        Qc, _ = np.linalg.qr(prng.normal(size=(108, 8)))
        Qd, _ = np.linalg.qr(prng.normal(size=(36, 4)))
        self.register_buffer("P_rgb_vis", torch.as_tensor(Qc.astype(np.float32)))
        self.register_buffer("P_dep_vis", torch.as_tensor(Qd.astype(np.float32)))

        self._slept_mask = 0.0
        self.sleep_cycles = 0
        self._wake_episodes = 0
        self.last_rem_dream_clusters = 0
        self.growth_log: List[Dict[str, object]] = []
        self._wake_buf: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._neuromod_mask = 1.0 if self.cfg.use_neuromod else 0.0
        self._fw_mask = 1.0 if self.cfg.use_fast_weights else 0.0
        self._ws_mask = 1.0 if self.cfg.use_wake_sleep else 0.0
        self._phase_mask = 1.0 if self.cfg.use_phase_in_sleep else 0.0
        self._eye_lat = np.eye(self.cfg.lat_dim, dtype=np.float64)
        self._ep_v_trace: List[np.ndarray] = []
        self._ep_zr_trace: List[np.ndarray] = []
        self._ep_u_trace: List[np.ndarray] = []
        self.reset_episode()

    def active_wake_buffer_size(self) -> int:
        return len(self._wake_buf)

    def _extract_vis_from_rgbd(self, obs_t: torch.Tensor) -> torch.Tensor:
        """Optical foreground-chroma + depth appearance from raw 6x6x4 RGB-D rays (ZERO `if`, ZERO vis_v)."""
        rgbd = obs_t[:, 22:166].view(-1, 36, 4)
        rgb, depth = rgbd[:, :, :3], rgbd[:, :, 3:4]
        chroma = torch.sqrt(rgb.var(dim=-1, keepdim=True, unbiased=False) + 1e-6)
        w_obj = torch.sigmoid((0.44 - depth) / 0.05) * (0.08 + 5.0 * chroma)
        w_sum = w_obj.sum(dim=1) + 1e-4
        obj_rgb = (w_obj * rgb).sum(dim=1) / w_sum
        obj_hue = obj_rgb - obj_rgb.mean(dim=-1, keepdim=True)
        obj_lum = obj_rgb.mean(dim=-1, keepdim=True) - 0.5
        sp_rgb = (w_obj * (rgb - 0.5)).reshape(-1, 108) @ self.P_rgb_vis
        d_flat = depth.squeeze(-1)
        sp_dep = (d_flat - d_flat.mean(dim=-1, keepdim=True)) @ self.P_dep_vis
        feat = torch.cat([sp_rgb, 4.0 * obj_hue, 2.5 * obj_lum, 3.5 * sp_dep], dim=-1)
        return F.normalize(feat, dim=-1, eps=1e-6)

    def reset_episode(self) -> None:
        c = self.cfg
        self.W_fast = np.zeros((c.act_dim, c.hid_dim), dtype=np.float64)
        self.e_pre = np.zeros(c.hid_dim, dtype=np.float64)
        self._r_fast = torch.zeros(1, self.neuromod.n_branches, self.neuromod.h_fast, dtype=torch.float32)
        self._r_slow = torch.zeros(1, self.neuromod.h_slow, dtype=torch.float32)
        self._v_mem = torch.zeros(1, c.vis_dim, dtype=torch.float32)
        self._g_mem = 0.0; self._g_filt = 0.0; self._surp_ema = 0.0
        self._last_z = np.zeros(c.lat_dim, dtype=np.float64); self._last_p = np.zeros(c.act_dim, dtype=np.float64)
        self._last_r = np.zeros(self.neuromod.h_fast, dtype=np.float64)
        self._last_v = np.zeros(c.vis_dim, dtype=np.float64); self._last_h = np.zeros(c.hid_dim, dtype=np.float64)
        self._last_u_prev = np.zeros(c.act_dim, dtype=np.float64); self._last_v_lat = np.zeros(c.act_dim, dtype=np.float64)
        self._last_s_lat = np.zeros(c.act_dim, dtype=np.float64); self._last_e_lat = np.zeros(c.act_dim, dtype=np.float64)
        self._last_dz_ref = np.zeros(c.lat_dim, dtype=np.float64); self._last_J_z = np.zeros((c.lat_dim, c.act_dim), dtype=np.float64)
        self._last_b_z = np.zeros(c.lat_dim, dtype=np.float64); self._last_route = np.ones(self.neuromod.n_branches, dtype=np.float64) / self.neuromod.n_branches
        self._last_eta = 0.08; self._last_gamma = 0.98; self._ep_fam_gate = 0.0; self._ep_fam_peak = 0.0; self._ep_recon_err = 1.0
        self._ep_v_trace.clear(); self._ep_zr_trace.clear(); self._ep_u_trace.clear()

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        """Strictly branch-free (0 If / 0 IfExp / 0 Compare / 0 BoolOp) Pose-Free & Task-Cue-Free control step."""
        c = self.cfg
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        prop_t = obs_t[:, : c.prop_dim]
        tact_t = obs_t[:, c.prop_dim : c.prop_dim + c.tact_dim]
        vis_t = self._extract_vis_from_rgbd(obs_t)

        z_t = self.jepa.encode(extract_geom_sensory(obs_t))
        h_t = self.base_net.encode_hidden(z_t, prop_t)
        u_base_t = torch.tanh(self.base_net.motor_head(h_t))
        J_t, b_t = self.jnet(z_t)
        dz_ref_t, epi_t = self.twin_net.forward_ensemble(z_t, u_base_t)
        p_lat_t = torch.tanh(torch.bmm(J_t.transpose(1, 2), z_t.unsqueeze(-1)).squeeze(-1))

        # Smooth multi-frame visual working memory & familiarity gate (ZERO `if`)
        r_err_t = self.fam_ae.recon_error(vis_t)
        g_now = self._ws_mask * self._slept_mask * float(torch.exp(-((r_err_t / c.fam_tau) ** 2)).item())
        self._g_filt = 0.65 * self._g_filt + 0.35 * g_now
        w_upd = float(g_now / (g_now + self._g_mem + 1e-6))
        self._v_mem = F.normalize((1.0 - w_upd) * self._v_mem + w_upd * vis_t, dim=-1, eps=1e-6)
        self._g_mem = float(np.maximum(0.992 * self._g_mem, self._g_filt))
        g_fam = self._g_mem
        z_ctx = self.cortical_adapter.encode_ctx(self._v_mem)
        self._ep_fam_gate = g_fam
        self._ep_fam_peak = float(np.maximum(self._ep_fam_peak, g_fam))
        self._ep_recon_err = float(r_err_t.item())

        # Pure 36D Pose-Free, Task-Cue-Free, Damage-Free, O(12)-invariant sensory-motor input `phi`
        tact_hw = torch.cat([tact_t[:, 0:10], tact_t[:, 11:12]], dim=-1)
        prop_vel4 = torch.cat([prop_t[:, 5:8], 0.5 * (prop_t[:, 8:9] + prop_t[:, 9:10])], dim=-1)
        phi = torch.cat([
            torch.as_tensor(self._last_v_lat, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(self._last_s_lat, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(self._last_e_lat, dtype=torch.float32).unsqueeze(0),
            p_lat_t,
            tact_hw,
            prop_vel4,
            torch.as_tensor(self._last_u_prev, dtype=torch.float32).unsqueeze(0),
            epi_t.unsqueeze(-1),
        ], dim=-1)
        r_f_new, r_s_new, r_agg, g_route, alpha_t, du_recomp_t, eta_t, gam_t, beta_t = self.neuromod.step(
            phi, self._r_fast, self._r_slow
        )
        self._r_fast, self._r_slow = r_f_new, r_s_new
        self._last_route = g_route.squeeze(0).numpy().astype(np.float64)
        zr_t = torch.cat([p_lat_t, r_agg * self._phase_mask], dim=-1)
        u_cortex = self.cortical_adapter.forward_u(z_ctx, zr_t).squeeze(0).numpy().astype(np.float64)
        self._last_z = z_t.squeeze(0).numpy().astype(np.float64); self._last_p = p_lat_t.squeeze(0).numpy().astype(np.float64)
        self._last_r = (r_agg * self._phase_mask).squeeze(0).numpy().astype(np.float64)
        self._last_v = vis_t.squeeze(0).numpy().astype(np.float64); self._last_h = h_t.squeeze(0).numpy().astype(np.float64)
        self._last_dz_ref = dz_ref_t.squeeze(0).numpy().astype(np.float64)
        self._last_J_z = J_t.squeeze(0).numpy().astype(np.float64); self._last_b_z = b_t.squeeze(0).numpy().astype(np.float64)

        u_base = u_base_t.squeeze(0).numpy().astype(np.float64)
        alpha = (1.0 - self._neuromod_mask) + self._neuromod_mask * alpha_t.squeeze(0).numpy().astype(np.float64)
        du_recomp = self._neuromod_mask * du_recomp_t.squeeze(0).numpy().astype(np.float64)
        beta_damp = self._neuromod_mask * float(beta_t.item())
        self._last_eta = self._neuromod_mask * float(eta_t.item())
        self._last_gamma = (1.0 - self._neuromod_mask) * 0.99 + self._neuromod_mask * float(gam_t.item())

        u_fast = self._fw_mask * np.tanh(self.W_fast @ self._last_h)
        v_prop = np.array([obs_np[5], obs_np[6], obs_np[7], 0.5 * (obs_np[8] + obs_np[9])], dtype=np.float64)
        u_wake = (1.0 - self._neuromod_mask) * u_base + self._neuromod_mask * np.tanh(
            alpha * u_base + du_recomp + u_fast - beta_damp * v_prop
        )
        # Surprise-gated + hardware wrist-force-guarded blend (`obs[21] == ||fw||`, `obs[10:12] == tL,tR`)
        surp_now = float(np.dot(self._last_s_lat, self._last_s_lat) + 0.5 * np.dot(self._last_e_lat, self._last_e_lat))
        self._surp_ema = 0.85 * self._surp_ema + 0.15 * surp_now
        f_guard = float(np.exp(-2.8 * float(obs_np[21])))
        b_xyz = 0.50 * g_fam * f_guard * float(np.exp(-c.surp_decay * self._surp_ema))
        b_grip = 0.25 * b_xyz * float(np.exp(-c.grip_touch_guard * float(obs_np[10] + obs_np[11])))
        b_vec = np.array([b_xyz, b_xyz, b_xyz, b_grip], dtype=np.float64)
        return (1.0 - b_vec) * u_wake + b_vec * u_cortex

    @torch.no_grad()
    def on_step_feedback(self, obs_t: np.ndarray, u_cmd: np.ndarray, obs_next: np.ndarray) -> None:
        """Strictly branch-free (0 If / 0 IfExp / 0 Compare / 0 BoolOp) latent-manifold plasticity (Ban 6b: NO `damaged_t`!)."""
        del obs_t
        c = self.cfg
        sn_t = torch.as_tensor(obs_next, dtype=torch.float32).unsqueeze(0)
        z_next = self.jepa.encode(extract_geom_sensory(sn_t)).squeeze(0).numpy().astype(np.float64)

        dz_obs = z_next - self._last_z
        dz_surp = dz_obs - (self._last_J_z @ u_cmd + self._last_b_z)
        e_z = self._last_dz_ref - dz_obs

        Jz = self._last_J_z
        m_post = np.tanh(Jz.T @ np.linalg.solve(Jz @ Jz.T + (c.jac_damping ** 2) * self._eye_lat, e_z))
        self.e_pre = c.trace_gamma * self.e_pre + (1.0 - c.trace_gamma) * self._last_h
        e_eff = self.e_pre / (float(np.dot(self.e_pre, self.e_pre)) + 1.0)
        W_next = self._last_gamma * self.W_fast + (self._fw_mask * self._last_eta) * np.outer(m_post, e_eff)
        w_n = float(np.linalg.norm(W_next))
        self.W_fast = W_next * (6.0 / max(w_n, 6.0))

        self._last_v_lat = np.tanh(Jz.T @ dz_obs); self._last_s_lat = np.tanh(Jz.T @ dz_surp); self._last_e_lat = np.tanh(Jz.T @ e_z)
        self._last_u_prev = u_cmd.copy(); self._ep_v_trace.append(self._last_v.copy())
        self._ep_zr_trace.append(np.concatenate([self._last_p, self._last_r], axis=0)); self._ep_u_trace.append(u_cmd.copy())

    @torch.no_grad()
    def sleep_morphogenesis(
        self,
        operator: GrowthOperator,
        probe_obs_seqs: List[np.ndarray],
        info: Optional[Dict[str, object]] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Offline Sleep-Window Morphogenesis with strict Ban 6d verification (`max |u_after - u_before| <= 1e-6`).
        Consolidates/clears all wake buffers and verifies mathematical function preservation BEFORE returning.
        """
        u_before = []
        for seq in probe_obs_seqs:
            self.reset_episode()
            for t in range(len(seq)):
                u = self.act(seq[t])
                u_before.append(u)
                if t + 1 < len(seq):
                    self.on_step_feedback(seq[t], u, seq[t + 1])

        p_before = self.neuromod.param_count()
        grown_core, plast_mask = operator.apply(self.neuromod, info)
        grown_core.eval()
        for p in grown_core.parameters():
            p.requires_grad_(False)
        self.neuromod = grown_core

        u_after = []
        for seq in probe_obs_seqs:
            self.reset_episode()
            for t in range(len(seq)):
                u = self.act(seq[t])
                u_after.append(u)
                if t + 1 < len(seq):
                    self.on_step_feedback(seq[t], u, seq[t + 1])

        max_delta = float(np.max(np.abs(np.asarray(u_after) - np.asarray(u_before)))) if u_before else 0.0
        assert max_delta <= 1e-6, f"Ban 6d violated by {operator.name}: max |u_after - u_before| = {max_delta:.3e}"
        self.sleep_consolidate()
        self.reset_episode()
        self.growth_log.append({
            "operator": operator.name,
            "params_before": p_before,
            "params_after": self.neuromod.param_count(),
            "topology": self.neuromod.topology_dict(),
            "max_zero_shock_delta": max_delta,
            "sleep_cycle": self.sleep_cycles,
        })
        return plast_mask, max_delta

    @torch.no_grad()
    def record_wake_episode(self, obs_seq: np.ndarray, success: bool, damaged: bool) -> None:
        """Buffers transient zero-damage successful Wake traces (STRICTLY wiped on every sleep_consolidate!)."""
        del obs_seq
        if not self.cfg.use_wake_sleep or not self._ep_zr_trace: return
        self._wake_episodes += 1
        if success and (not damaged):
            v_unit = self._ep_v_trace[0].copy()
            v_unit /= max(float(np.linalg.norm(v_unit)), 1e-12)
            T = len(self._ep_zr_trace)
            P = np.stack([x[: self.cfg.act_dim] for x in self._ep_zr_trace], axis=0)
            act_steps = np.where(np.linalg.norm(np.diff(P, axis=0), axis=1) > 0.025)[0]
            t_end = int(min(T - 1, max(8, int(act_steps[-1]) + 2 if len(act_steps) > 0 else T - 1)))
            idx = np.linspace(0, t_end, min(28, t_end + 1), dtype=int)
            lead = int(self.cfg.sleep_lead)
            ZR_anc = np.stack([self._ep_zr_trace[i] for i in idx], axis=0)
            U_anc = np.stack([self._ep_u_trace[min(i + lead, t_end)] for i in idx], axis=0)
            merged = False
            for i, (vk, zrk, uk) in enumerate(self._wake_buf):
                if float(np.dot(vk, v_unit)) >= 0.94:
                    vn = 0.6 * vk + 0.4 * v_unit; vn /= max(float(np.linalg.norm(vn)), 1e-12)
                    self._wake_buf[i] = (
                        vn, np.concatenate([zrk[-28:], ZR_anc], axis=0)[-56:],
                        np.concatenate([uk[-28:], U_anc], axis=0)[-56:],
                    )
                    merged = True; break
            if not merged:
                if len(self._wake_buf) >= self.cfg.max_wake_buf: self._wake_buf.pop(0)
                self._wake_buf.append((v_unit.copy(), ZR_anc, U_anc))
        if self._wake_episodes % self.cfg.sleep_interval_eps == 0:
            self.sleep_consolidate()

    def sleep_consolidate(self) -> None:
        """100% Parametric Zero-Cache Sleep: Voronoi AE + O(12)-Invariant REM Dreams + Unconditional Wipe."""
        self._ep_v_trace.clear(); self._ep_zr_trace.clear(); self._ep_u_trace.clear()
        self._v_mem.zero_(); self._last_v.fill(0.0); self._g_mem = 0.0; self._g_filt = 0.0; self._surp_ema = 0.0
        if (not self.cfg.use_wake_sleep) or (not self._wake_buf):
            self._wake_buf.clear()
            return
        rng = np.random.default_rng(77001 + self.sleep_cycles)
        protos: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if self._slept_mask > 0.5 and self.cfg.use_rem_dreams:
            with torch.no_grad():
                old_ae, old_ad = copy.deepcopy(self.fam_ae).eval(), copy.deepcopy(self.cortical_adapter).eval()
                v_d = F.normalize(torch.as_tensor(rng.normal(size=(2048, self.cfg.vis_dim)), dtype=torch.float32), dim=-1)
                for _ in range(6): v_d = old_ae(v_d)
                keep = old_ae.recon_error(v_d) < 0.12
                if torch.any(keep):
                    cand = v_d[keep]
                    wake_v = torch.as_tensor(np.stack([t[0] for t in self._wake_buf]), dtype=torch.float32)
                    cand = cand[torch.matmul(cand, wake_v.T).max(dim=-1).values < 0.94]
                    dreams: List[torch.Tensor] = []
                    for j in range(cand.shape[0]):
                        cj = cand[j]
                        if not dreams or max(float(torch.dot(cj, dc).item()) for dc in dreams) < 0.94:
                            dreams.append(cj)
                            if len(dreams) >= 24: break
                    self.last_rem_dream_clusters = len(dreams)
                    if dreams:
                        V_dc = torch.stack(dreams, dim=0)
                        z_dc = old_ad.encode_ctx(V_dc)
                        zr_mu_dc, zr_sd_dc = old_ad.zr_prior(z_dc)
                        for j in range(V_dc.shape[0]):
                            ZR_d = torch.tanh(zr_mu_dc[j] + zr_sd_dc[j] * torch.as_tensor(rng.normal(size=(32, old_ad.zr_dim)), dtype=torch.float32))
                            U_d = old_ad.forward_u(z_dc[j : j + 1].expand(32, -1), ZR_d)
                            protos.append((
                                V_dc[j].numpy().astype(np.float64), ZR_d.numpy().astype(np.float64),
                                U_d.numpy().astype(np.float64), zr_mu_dc[j].numpy().astype(np.float64),
                                zr_sd_dc[j].numpy().astype(np.float64),
                            ))

        for vk, zrk, uk in self._wake_buf:
            protos.append((vk.copy(), zrk.copy(), uk.copy(), zrk.mean(axis=0), np.maximum(zrk.std(axis=0), 0.08)))

        all_v = np.stack([p[0] for p in protos], axis=0)
        v_in, v_tg, zrm_tg, zrs_tg, sa_v, sa_zr, sa_u = [], [], [], [], [], [], []
        for idx_k, (vk, zrk, uk, zmk, zsk) in enumerate(protos):
            for _ in range(8):
                v_in.append(vk); v_tg.append(vk); zrm_tg.append(zmk); zrs_tg.append(zsk)
            for _ in range(40):
                vn = vk + rng.normal(0.0, 0.035, size=self.cfg.vis_dim); vn /= max(float(np.linalg.norm(vn)), 1e-12)
                if len(protos) > 1 and int(np.argmax(all_v @ vn)) != idx_k: continue
                v_in.append(vn); v_tg.append(vk); zrm_tg.append(zmk); zrs_tg.append(zsk)
            for m_i in range(len(zrk)):
                for _ in range(2):
                    vn = vk + rng.normal(0.0, 0.025, size=self.cfg.vis_dim); vn /= max(float(np.linalg.norm(vn)), 1e-12)
                    sa_v.append(vn); sa_zr.append(zrk[m_i]); sa_u.append(uk[m_i])

        V_in, V_tg = torch.as_tensor(np.stack(v_in), dtype=torch.float32), torch.as_tensor(np.stack(v_tg), dtype=torch.float32)
        ZRM_tg, ZRS_tg = torch.as_tensor(np.stack(zrm_tg), dtype=torch.float32), torch.as_tensor(np.stack(zrs_tg), dtype=torch.float32)
        SV, SZR, SU = torch.as_tensor(np.stack(sa_v), dtype=torch.float32), torch.as_tensor(np.stack(sa_zr), dtype=torch.float32), torch.as_tensor(np.stack(sa_u), dtype=torch.float32)
        V_proto = torch.as_tensor(all_v, dtype=torch.float32)
        v_vor = F.normalize(torch.as_tensor(rng.normal(size=(1024, self.cfg.vis_dim)), dtype=torch.float32), dim=-1)
        max_s, nn_idx = torch.matmul(v_vor, V_proto.T).max(dim=-1)
        v_vor, v_vor_tg = v_vor[max_s < 0.85], V_proto[nn_idx[max_s < 0.85]]

        self.fam_ae.train(); self.cortical_adapter.train()
        opt_ae = torch.optim.Adam(self.fam_ae.parameters(), lr=8.0e-3)
        opt_ad = torch.optim.Adam(self.cortical_adapter.parameters(), lr=8.0e-3)
        with torch.enable_grad():
            for _ in range(300):
                loss_ae = ((self.fam_ae(V_in) - V_tg) ** 2).sum(dim=-1).mean()
                loss_vor = ((self.fam_ae(v_vor) - v_vor_tg) ** 2).sum(dim=-1).mean() if v_vor.shape[0] > 0 else 0.0
                opt_ae.zero_grad(); (loss_ae + 0.06 * loss_vor).backward(); opt_ae.step()

                z_ctx_v = self.cortical_adapter.encode_ctx(V_in)
                zm_p, zs_p = self.cortical_adapter.zr_prior(z_ctx_v)
                z_sa = self.cortical_adapter.encode_ctx(SV)
                loss_ad = (
                    2.5 * F.mse_loss(self.cortical_adapter.forward_u(z_sa, SZR), SU)
                    + 1.0 * F.mse_loss(zm_p, ZRM_tg) + 1.0 * F.mse_loss(zs_p, ZRS_tg)
                )
                opt_ad.zero_grad(); loss_ad.backward()
                torch.nn.utils.clip_grad_norm_(self.cortical_adapter.parameters(), 4.0)
                opt_ad.step()

        self.fam_ae.eval(); self.cortical_adapter.eval()
        self._slept_mask = 1.0; self.sleep_cycles += 1
        self._wake_buf.clear()  # Ban 4: WIPE 100% of raw Wake vectors & traces!
        self.W_fast.fill(0.0)

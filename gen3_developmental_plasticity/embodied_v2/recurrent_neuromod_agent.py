"""
Phase 5C (V2.6): Pure Pose-Free Branch-Free Multi-Timescale Recurrent Neuromodulatory Agent
+ Contact-Force-Guarded O(12)-Invariant Zero-Cache Parametric Wake-Sleep (`embodied_plasticity_v2`).

STRICT PHASE 4C ANTI-CRUTCH CONTRACT (Bans 1-5):
  - Ban 1: ZERO privileged 3D task coordinates (`y_next` / `y_err_next` absent), ZERO synthetic `vis_v`
           (appearance embedding `v_t` extracted strictly from the raw 6x6x4 MuJoCo raycast RGB-D frame!).
  - Ban 2: ZERO `step_idx` gates (`step_idx` absent).
  - Ban 3: Pure physical-outcome + zero-damage survival meta-training (ZERO `w_star`, ZERO regime labels!).
  - Ban 4: ZERO cached raw visual or sensory vectors after Sleep (`active_wake_buffer_size() == 0`!).
  - Ban 5: ZERO `ast.If`, ZERO `ast.IfExp`, ZERO comparisons, ZERO boolean ops inside `act()`,
           `on_step_feedback()`, or `RecurrentNeuromodCell.step()` (<= 500 physical lines!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from embodied_v2.latent_predictive_coder import (
    DexterousSlowBaseMLP,
    LatentJacobianNet,
    LatentNominalRefTwin,
    SensoryLatentJEPA,
    extract_geom_sensory,
)
from embodied_v2.cortical_memory import CorticalFamiliarityAE


class CorticalPhaseAdapter(nn.Module):
    """
    100% parametric O(12)-invariant phase-conditioned cortical skill adapter:
      `(v_rgbd [16D], p_lat = tanh(J_z^T z_t) [4D], r_t [24D]) -> (u_cortex [4D], db_rec [24D])`
    plus context-conditioned joint `(p_lat, r)` Gaussian REM prior `(head_zr_mu, head_zr_std)`.
    """

    def __init__(self, vis_dim: int = 16, lat_dim: int = 4, rec_dim: int = 24, act_dim: int = 4, ctx_dim: int = 24) -> None:
        super().__init__()
        self.vis_dim, self.lat_dim, self.rec_dim, self.act_dim = vis_dim, lat_dim, rec_dim, act_dim
        self.zr_dim = lat_dim + rec_dim
        self.ctx_trunk = nn.Sequential(
            nn.Linear(vis_dim, 48), nn.LayerNorm(48), nn.SiLU(),
            nn.Linear(48, ctx_dim), nn.LayerNorm(ctx_dim), nn.SiLU(),
        )
        self.head_dbrec = nn.Linear(ctx_dim, rec_dim)
        self.head_zr_mu = nn.Linear(ctx_dim, self.zr_dim)
        self.head_zr_std = nn.Linear(ctx_dim, self.zr_dim)
        self.act_trunk = nn.Sequential(
            nn.Linear(ctx_dim + self.zr_dim, 48), nn.LayerNorm(48), nn.SiLU(),
            nn.Linear(48, 32), nn.LayerNorm(32), nn.SiLU(),
        )
        self.head_u = nn.Linear(32, act_dim)
        nn.init.normal_(self.ctx_trunk[0].weight, std=1.0)
        for h in (self.head_dbrec, self.head_zr_mu, self.head_u):
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        nn.init.zeros_(self.head_zr_std.weight); self.head_zr_std.bias.data.fill_(-1.0)

    def encode_ctx(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_ctx = self.ctx_trunk(F.normalize(v, dim=-1, eps=1e-8))
        return z_ctx, 0.5 * torch.tanh(self.head_dbrec(z_ctx))

    def zr_prior(self, z_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.tanh(self.head_zr_mu(z_ctx)), 0.08 + 0.50 * torch.sigmoid(self.head_zr_std(z_ctx))

    def forward_u(self, z_ctx: torch.Tensor, zr: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head_u(self.act_trunk(torch.cat([z_ctx, zr], dim=-1))))


class RecurrentNeuromodCell(nn.Module):
    """
    Pure Pose-Free Multi-Timescale Continuous-Time Recurrent Neuromodulatory Circuit (CTRNN, 1,763 params, ZERO `if-else`!).
    100% O(12) JEPA-basis-invariant inputs (all latent projections via Jz^T + Euclidean ensemble dispersion; ZERO carriage pose!):
      v_lat(4) + s_lat(4) + e_lat(4) + tact_hw(11: tL,tR,fL3,fR3,tw_x,tw_y,||fw||)
      + prop_vel(4) + task_cue(2) + u_prev(4) + epi(1) + dmg(1) + zero_slot(1) = 36D.
    """

    IN_DIM = 36
    HIDDEN = 24

    def __init__(self) -> None:
        super().__init__()
        self.w_in = nn.Linear(self.IN_DIM, self.HIDDEN)
        self.w_rec = nn.Linear(self.HIDDEN, self.HIDDEN, bias=False)
        self.tau_logit = nn.Parameter(torch.linspace(-2.4, -0.3, self.HIDDEN))
        self.out_head = nn.Linear(self.HIDDEN, 11)
        self.register_buffer("recomp_scale", torch.tensor([2.0, 2.0, 2.0, 1.35], dtype=torch.float32))
        with torch.no_grad():
            nn.init.normal_(self.w_in.weight, std=0.08); nn.init.zeros_(self.w_in.bias)
            nn.init.normal_(self.w_rec.weight, std=0.35)
            nn.init.normal_(self.out_head.weight, std=0.05)
            self.out_head.bias.copy_(torch.tensor(
                [0.6, 0.6, 0.6, -1.2, 0.0, 0.0, 0.0, 0.0, -1.4, 2.0, -1.0], dtype=torch.float32
            ))

    def step(
        self, phi: torch.Tensor, r_prev: torch.Tensor, db_rec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lam = torch.sigmoid(self.tau_logit)
        r_new = (1.0 - lam) * r_prev + lam * torch.tanh(self.w_in(phi) + self.w_rec(r_prev) + db_rec)
        raw = self.out_head(r_new)
        alpha = 1.45 * torch.sigmoid(raw[..., 0:4])
        du_recomp = self.recomp_scale * torch.tanh(raw[..., 4:8])
        eta_fast = 0.50 * torch.sigmoid(raw[..., 8])
        gamma_w = 0.65 + 0.345 * torch.sigmoid(raw[..., 9])
        beta_damp = 0.65 * torch.sigmoid(raw[..., 10])
        return r_new, alpha, du_recomp, eta_fast, gamma_w, beta_damp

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
class V2Config:
    obs_dim: int = 168; prop_dim: int = 12; tact_dim: int = 12; vis_dim: int = 16
    lat_dim: int = 12; act_dim: int = 4; hid_dim: int = 64
    trace_gamma: float = 0.45; jac_damping: float = 0.35; fam_tau: float = 0.105; surp_decay: float = 3.0
    sleep_interval_eps: int = 10; max_wake_buf: int = 24; sleep_lead: int = 0; grip_touch_guard: float = 4.0
    use_wake_sleep: bool = True; use_rem_dreams: bool = True; use_phase_in_sleep: bool = False
    use_neuromod: bool = True; use_fast_weights: bool = True


class EmbodiedPlasticityV2Agent(nn.Module):
    """
    Phase 5C (V2.6) Pure Pose-Free Branch-Free Multi-Timescale Recurrent Lifelong Agent (<= 500 lines).
    ZERO `ast.If`, ZERO `ast.IfExp`, ZERO comparisons, ZERO boolean ops inside `act()`, `on_step_feedback()`, and `step()`!
    """

    def __init__(
        self,
        jepa: SensoryLatentJEPA,
        jnet: LatentJacobianNet,
        base_net: DexterousSlowBaseMLP,
        twin_net: LatentNominalRefTwin,
        neuromod: RecurrentNeuromodCell,
        cfg: Optional[V2Config] = None,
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

        self.cfg = cfg if cfg is not None else V2Config()
        torch.manual_seed(seed + 707)
        self.fam_ae = CorticalFamiliarityAE(vis_dim=self.cfg.vis_dim).eval()
        self.cortical_adapter = CorticalPhaseAdapter(
            vis_dim=self.cfg.vis_dim, lat_dim=self.cfg.act_dim,
            rec_dim=RecurrentNeuromodCell.HIDDEN, act_dim=self.cfg.act_dim,
        ).eval()

        # Fixed deterministic orthonormal projections for raw 6x6x4 RGB-D -> 16D optical foreground-chroma+depth!
        prng = np.random.default_rng(seed + 31337)
        Qc, _ = np.linalg.qr(prng.normal(size=(108, 8)))
        Qd, _ = np.linalg.qr(prng.normal(size=(36, 4)))
        self.register_buffer("P_rgb_vis", torch.as_tensor(Qc.astype(np.float32)))
        self.register_buffer("P_dep_vis", torch.as_tensor(Qd.astype(np.float32)))

        self._slept_mask = 0.0
        self.sleep_cycles = 0
        self._wake_episodes = 0
        self.last_rem_dream_clusters = 0
        self._wake_buf: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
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
        """Optical foreground-chroma + depth appearance from raw 6x6x4 MuJoCo RGB-D rays (ZERO `if`, ZERO vis_v!)."""
        rgbd = obs_t[:, 24:168].view(-1, 36, 4)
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
        self._r_state = torch.zeros(1, RecurrentNeuromodCell.HIDDEN, dtype=torch.float32)
        self._v_mem = torch.zeros(1, c.vis_dim, dtype=torch.float32); self._g_mem = 0.0; self._g_filt = 0.0; self._surp_ema = 0.0
        self._last_z = np.zeros(c.lat_dim, dtype=np.float64); self._last_p = np.zeros(c.act_dim, dtype=np.float64)
        self._last_r = np.zeros(RecurrentNeuromodCell.HIDDEN, dtype=np.float64)
        self._last_v = np.zeros(c.vis_dim, dtype=np.float64); self._last_h = np.zeros(c.hid_dim, dtype=np.float64)
        self._last_u_prev = np.zeros(c.act_dim, dtype=np.float64); self._last_v_lat = np.zeros(c.act_dim, dtype=np.float64)
        self._last_s_lat = np.zeros(c.act_dim, dtype=np.float64); self._last_e_lat = np.zeros(c.act_dim, dtype=np.float64)
        self._last_dz_ref = np.zeros(c.lat_dim, dtype=np.float64); self._last_J_z = np.zeros((c.lat_dim, c.act_dim), dtype=np.float64)
        self._last_b_z = np.zeros(c.lat_dim, dtype=np.float64); self._last_dmg = 0.0
        self._last_eta = 0.08; self._last_gamma = 0.98; self._ep_fam_gate = 0.0; self._ep_fam_peak = 0.0; self._ep_recon_err = 1.0
        self._ep_v_trace.clear(); self._ep_zr_trace.clear(); self._ep_u_trace.clear()

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        """Strictly branch-free (0 If / 0 IfExp / 0 comparisons / 0 boolops) continuous control step."""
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

        # Smooth multi-frame consistency visual working memory & familiarity gate (ZERO `if`, suppresses 1-frame OOD spikes!)
        r_err_t = self.fam_ae.recon_error(vis_t)
        g_now = self._ws_mask * self._slept_mask * float(torch.exp(-((r_err_t / c.fam_tau) ** 2)).item())
        self._g_filt = 0.65 * self._g_filt + 0.35 * g_now
        w_upd = float(g_now / (g_now + self._g_mem + 1e-6))
        self._v_mem = F.normalize((1.0 - w_upd) * self._v_mem + w_upd * vis_t, dim=-1, eps=1e-6)
        self._g_mem = float(np.maximum(0.992 * self._g_mem, self._g_filt))
        g_fam = self._g_mem
        z_ctx, db_rec_t = self.cortical_adapter.encode_ctx(self._v_mem)
        self._ep_fam_gate = g_fam
        self._ep_fam_peak = float(np.maximum(self._ep_fam_peak, g_fam))
        self._ep_recon_err = float(r_err_t.item())

        # Pure Pose-Free hardware tactile + proprioceptive velocity channels (11D tact + 4D vel, ZERO pose, 100% O(12)-invariant!)
        tact_hw = torch.cat([tact_t[:, 0:10], tact_t[:, 11:12]], dim=-1)
        prop_vel4 = torch.cat([prop_t[:, 5:8], 0.5 * (prop_t[:, 8:9] + prop_t[:, 9:10])], dim=-1)
        phi = torch.cat([
            torch.as_tensor(self._last_v_lat, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(self._last_s_lat, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(self._last_e_lat, dtype=torch.float32).unsqueeze(0),
            tact_hw,
            prop_vel4,
            prop_t[:, 10:12],
            torch.as_tensor(self._last_u_prev, dtype=torch.float32).unsqueeze(0),
            epi_t.unsqueeze(-1),
            torch.tensor([[self._last_dmg]], dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.float32),  # Zero untrained slot to prevent random-walk r_new injection!
        ], dim=-1)
        r_new, alpha_t, du_recomp_t, eta_t, gam_t, beta_t = self.neuromod.step(phi, self._r_state, db_rec_t * 0.0)
        self._r_state = r_new

        # Strictly O(12)-invariant cortical action query: p_lat = tanh(J_z^T z_t) [4D] + optional r_new [24D]!
        p_lat_t = torch.tanh(torch.bmm(J_t.transpose(1, 2), z_t.unsqueeze(-1)).squeeze(-1))
        zr_t = torch.cat([p_lat_t, r_new * self._phase_mask], dim=-1)
        u_cortex = self.cortical_adapter.forward_u(z_ctx, zr_t).squeeze(0).numpy().astype(np.float64)

        self._last_z = z_t.squeeze(0).numpy().astype(np.float64)
        self._last_p = p_lat_t.squeeze(0).numpy().astype(np.float64)
        self._last_r = (r_new * self._phase_mask).squeeze(0).numpy().astype(np.float64)
        self._last_v = vis_t.squeeze(0).numpy().astype(np.float64)
        self._last_h = h_t.squeeze(0).numpy().astype(np.float64)
        self._last_dz_ref = dz_ref_t.squeeze(0).numpy().astype(np.float64)
        self._last_J_z = J_t.squeeze(0).numpy().astype(np.float64)
        self._last_b_z = b_t.squeeze(0).numpy().astype(np.float64)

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
        # Surprise-gated + hardware contact-force-guarded blend: yields smoothly to tactile CTRNN under contact!
        surp_now = float(np.dot(self._last_s_lat, self._last_s_lat) + 0.5 * np.dot(self._last_e_lat, self._last_e_lat))
        self._surp_ema = 0.85 * self._surp_ema + 0.15 * surp_now
        f_guard = float(np.exp(-2.8 * float(obs_np[23])))
        b_xyz = 0.50 * g_fam * f_guard * float(np.exp(-c.surp_decay * self._surp_ema))
        b_grip = 0.25 * b_xyz * float(np.exp(-c.grip_touch_guard * float(obs_np[12] + obs_np[13])))
        b_vec = np.array([b_xyz, b_xyz, b_xyz, b_grip], dtype=np.float64)
        return (1.0 - b_vec) * u_wake + b_vec * u_cortex

    @torch.no_grad()
    def on_step_feedback(
        self, obs_t: np.ndarray, u_cmd: np.ndarray, obs_next: np.ndarray, damaged_t: bool
    ) -> None:
        """Strictly branch-free (0 If / 0 IfExp / 0 comparisons / 0 boolops) latent-manifold plasticity."""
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

        self._last_v_lat = np.tanh(Jz.T @ dz_obs)
        self._last_s_lat = np.tanh(Jz.T @ dz_surp)
        self._last_e_lat = np.tanh(Jz.T @ e_z)
        self._last_u_prev = u_cmd.copy()
        self._last_dmg = float(damaged_t)
        self._ep_v_trace.append(self._last_v.copy())
        self._ep_zr_trace.append(np.concatenate([self._last_p, self._last_r], axis=0))
        self._ep_u_trace.append(u_cmd.copy())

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
            db_tg = np.tanh(np.mean(ZR_anc[:6, self.cfg.act_dim :], axis=0))
            merged = False
            for i, (vk, zrk, uk, dbk) in enumerate(self._wake_buf):
                if float(np.dot(vk, v_unit)) >= 0.94:
                    vn = 0.6 * vk + 0.4 * v_unit; vn /= max(float(np.linalg.norm(vn)), 1e-12)
                    self._wake_buf[i] = (
                        vn, np.concatenate([zrk[-28:], ZR_anc], axis=0)[-56:],
                        np.concatenate([uk[-28:], U_anc], axis=0)[-56:], 0.5 * dbk + 0.5 * db_tg,
                    )
                    merged = True; break
            if not merged:
                if len(self._wake_buf) >= self.cfg.max_wake_buf: self._wake_buf.pop(0)
                self._wake_buf.append((v_unit.copy(), ZR_anc, U_anc, db_tg.copy()))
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
        protos: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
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
                        z_dc, db_dc = old_ad.encode_ctx(V_dc)
                        zr_mu_dc, zr_sd_dc = old_ad.zr_prior(z_dc)
                        for j in range(V_dc.shape[0]):
                            ZR_d = torch.tanh(zr_mu_dc[j] + zr_sd_dc[j] * torch.as_tensor(rng.normal(size=(32, old_ad.zr_dim)), dtype=torch.float32))
                            U_d = old_ad.forward_u(z_dc[j : j + 1].expand(32, -1), ZR_d)
                            protos.append((
                                V_dc[j].numpy().astype(np.float64), ZR_d.numpy().astype(np.float64),
                                U_d.numpy().astype(np.float64), db_dc[j].numpy().astype(np.float64),
                                zr_mu_dc[j].numpy().astype(np.float64), zr_sd_dc[j].numpy().astype(np.float64),
                            ))

        for vk, zrk, uk, dbk in self._wake_buf:
            protos.append((vk.copy(), zrk.copy(), uk.copy(), dbk.copy(), zrk.mean(axis=0), np.maximum(zrk.std(axis=0), 0.08)))

        all_v = np.stack([p[0] for p in protos], axis=0)
        v_in, v_tg, db_tg_l, zrm_tg, zrs_tg, sa_v, sa_zr, sa_u = [], [], [], [], [], [], [], []
        for idx_k, (vk, zrk, uk, dbk, zmk, zsk) in enumerate(protos):
            for _ in range(8):
                v_in.append(vk); v_tg.append(vk); db_tg_l.append(dbk); zrm_tg.append(zmk); zrs_tg.append(zsk)
            for _ in range(40):
                vn = vk + rng.normal(0.0, 0.035, size=self.cfg.vis_dim); vn /= max(float(np.linalg.norm(vn)), 1e-12)
                if len(protos) > 1 and int(np.argmax(all_v @ vn)) != idx_k: continue
                v_in.append(vn); v_tg.append(vk); db_tg_l.append(dbk); zrm_tg.append(zmk); zrs_tg.append(zsk)
            for m_i in range(len(zrk)):
                for _ in range(2):
                    vn = vk + rng.normal(0.0, 0.025, size=self.cfg.vis_dim); vn /= max(float(np.linalg.norm(vn)), 1e-12)
                    sa_v.append(vn); sa_zr.append(zrk[m_i]); sa_u.append(uk[m_i])

        V_in, V_tg = torch.as_tensor(np.stack(v_in), dtype=torch.float32), torch.as_tensor(np.stack(v_tg), dtype=torch.float32)
        DB_tg = torch.as_tensor(np.stack(db_tg_l), dtype=torch.float32)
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

                z_ctx_v, db_p = self.cortical_adapter.encode_ctx(V_in)
                zm_p, zs_p = self.cortical_adapter.zr_prior(z_ctx_v)
                z_sa, _ = self.cortical_adapter.encode_ctx(SV)
                loss_ad = (
                    2.5 * F.mse_loss(self.cortical_adapter.forward_u(z_sa, SZR), SU)
                    + 0.3 * F.mse_loss(db_p, DB_tg)
                    + 1.0 * F.mse_loss(zm_p, ZRM_tg) + 1.0 * F.mse_loss(zs_p, ZRS_tg)
                )
                opt_ad.zero_grad(); loss_ad.backward()
                torch.nn.utils.clip_grad_norm_(self.cortical_adapter.parameters(), 4.0)
                opt_ad.step()

        self.fam_ae.eval(); self.cortical_adapter.eval()
        self._slept_mask = 1.0; self.sleep_cycles += 1
        self._wake_buf.clear()  # Ban 4: WIPE 100% of raw Wake vectors & traces!
        self.W_fast.fill(0.0)


class OnlineAdamDexterousBaseline:
    """Standard online last-layer SGD/Adam baseline in latent space."""

    def __init__(self, jepa: SensoryLatentJEPA, jnet: LatentJacobianNet, base_net: DexterousSlowBaseMLP, twin_net: LatentNominalRefTwin) -> None:
        self.jepa, self.jnet, self.twin_net = copy.deepcopy(jepa).eval(), copy.deepcopy(jnet).eval(), copy.deepcopy(twin_net).eval()
        self._base_init = copy.deepcopy(base_net.state_dict())
        self.base_net = copy.deepcopy(base_net).eval()
        self.reset_episode()

    def reset_episode(self) -> None:
        self.base_net.load_state_dict(copy.deepcopy(self._base_init))
        for p in self.base_net.parameters(): p.requires_grad_(False)
        for p in self.base_net.motor_head.parameters(): p.requires_grad_(True)
        self.opt = torch.optim.Adam(self.base_net.motor_head.parameters(), lr=2.5e-2)
        self._last_z = self._last_p = self._last_dz_ref = self._last_J = None

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        z_t = self.jepa.encode(extract_geom_sensory(obs_t)); p_t = obs_t[:, :12]
        u_t = self.base_net(z_t, p_t); J_t, _ = self.jnet(z_t)
        dz_ref, _ = self.twin_net.forward_ensemble(z_t, u_t)
        self._last_z, self._last_p, self._last_dz_ref, self._last_J = z_t.detach(), p_t.detach(), dz_ref.detach(), J_t.detach()
        return u_t.squeeze(0).numpy().astype(np.float64)

    def on_step_feedback(self, obs_t: np.ndarray, u_cmd: np.ndarray, obs_next: np.ndarray, damaged_t: bool) -> None:
        del obs_t, u_cmd, damaged_t
        if self._last_z is None: return
        with torch.no_grad():
            zn = self.jepa.encode(extract_geom_sensory(torch.as_tensor(obs_next, dtype=torch.float32).unsqueeze(0)))
            du_tg = torch.tanh(torch.bmm(self._last_J.transpose(1, 2), (self._last_dz_ref - (zn - self._last_z)).unsqueeze(-1)).squeeze(-1))
        with torch.enable_grad():
            u_cur = self.base_net(self._last_z, self._last_p)
            loss = F.mse_loss(u_cur, torch.clamp(u_cur.detach() + du_tg, -1.0, 1.0))
            self.opt.zero_grad(); loss.backward(); self.opt.step()

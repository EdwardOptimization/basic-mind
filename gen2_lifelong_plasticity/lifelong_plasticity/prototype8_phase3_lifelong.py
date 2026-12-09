"""
Phase 3 (Prototype 8): Self-Supervised Gravity-Compensated Velocity-Governed Endogenous Plasticity
+ O(d)-Equivariant IsoAdam Zero-Cache Parametric Wake-Sleep Consolidation.
Anti-Crutch Bans 1-4: zero channel indexing / `y_err_next`; zero `step_idx` gates; zero `w_star` /
class labels; zero cached raw visual vectors at inference (`self._wake_hipp_buf.clear()` after Sleep).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lifelong_plasticity.prototype5_tensor_plasticity import NominalJacobianNet, SpatialSlowBaseMLP
from lifelong_plasticity.prototype6_endogenous_meta import EpistemicNoveltyHead, TwinSensoryPredictor
from lifelong_plasticity.prototype7_parametric_wakesleep import CorticalFamiliarityAE, CorticalPriorNet
from lifelong_plasticity.train_prototype8_outcome_es import IsoAdam


class Phase3EndogenousModulator(nn.Module):
    """314-param O(3)-invariant modulator: 15 scalars -> (a_touch, a_push, beta, eta, rls, v_cap_touch)."""

    IN_DIM = 15
    HIDDEN = 14

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(self.IN_DIM, self.HIDDEN)
        self.fc2 = nn.Linear(self.HIDDEN, 6)
        with torch.no_grad():
            nn.init.normal_(self.fc1.weight, std=0.14)
            nn.init.zeros_(self.fc1.bias)
            nn.init.normal_(self.fc2.weight, std=0.04)
            # Active, rotation-stable cautious-touch init (a_t~0.32, a_p~0.92, beta~18, eta~1.0, rls~1.0, vt~0.07)
            self.fc2.bias.copy_(torch.tensor([-0.80, 0.90, -0.35, 0.18, 0.55, -1.10], dtype=torch.float32))

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        out = self.fc2(torch.tanh(self.fc1(s)))
        a_touch = 0.18 + 0.37 * torch.sigmoid(out[..., 0])
        a_push = 0.92 + 0.13 * torch.sigmoid(out[..., 1])
        beta_damp = 12.0 + 16.0 * torch.sigmoid(out[..., 2])
        eta_scale = 0.50 + 0.85 * torch.sigmoid(out[..., 3])
        rls_scale = 0.40 + 0.80 * torch.sigmoid(out[..., 4])
        v_cap_touch = 0.05 + 0.09 * torch.sigmoid(out[..., 5])
        return a_touch, a_push, beta_damp, eta_scale, rls_scale, v_cap_touch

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
class P8Config:
    trace_gamma: float = 0.40
    eta_base: float = 0.80
    w_leak: float = 0.008
    err_deadzone: float = 0.032
    pinv_damping: float = 0.45
    a_inv_damping: float = 0.05
    rls_forgetting: float = 0.90
    rls_init_cov: float = 0.25
    rls_prior_pull: float = 0.006
    gov_gain: float = 28.0
    u_grav_scale: float = 0.65
    u_grav_cap: float = 8.0
    u_damp_cap: float = 10.0
    w_norm_cap: float = 34.0
    m_norm_cap: float = 8.5
    fam_recon_thresh: float = 0.28
    sleep_interval_eps: int = 16
    max_wake_hipp_buf: int = 24
    use_wake_sleep: bool = True
    use_rem_dreams: bool = True
    use_online_rls: bool = True
    use_meta_modulator: bool = True


class Proto8Phase3LifelongNet(nn.Module):
    """Phase 3 Lifelong Controller: gravity-compensated velocity governor + IsoAdam zero-cache Sleep."""

    def __init__(self, base_net: SpatialSlowBaseMLP, j_nom_net: NominalJacobianNet, twin_pred: TwinSensoryPredictor,
                 novelty_head: EpistemicNoveltyHead, meta_mod: Phase3EndogenousModulator, prop_dim: int = 21,
                 vis_dim: int = 16, cfg: Optional[P8Config] = None, dt_ctrl: float = 0.015, seed: int = 0) -> None:
        super().__init__()
        self.base_net = copy.deepcopy(base_net).eval()
        self.j_nom_net = copy.deepcopy(j_nom_net).eval()
        self.twin_pred = copy.deepcopy(twin_pred).eval()
        self.novelty_head = copy.deepcopy(novelty_head).eval()
        self.meta_mod = copy.deepcopy(meta_mod).eval()
        for m in (self.base_net, self.j_nom_net, self.twin_pred, self.novelty_head, self.meta_mod):
            for p in m.parameters(): p.requires_grad_(False)
        self.prop_dim, self.vis_dim = int(prop_dim), int(vis_dim)
        self.cfg, self.dt_ctrl = (cfg if cfg is not None else P8Config()), float(dt_ctrl)
        self.act_dim, self.hid_dim = self.base_net.motor_head.out_features, self.base_net.motor_head.in_features
        self._W_slow = self.base_net.motor_head.weight.detach().numpy().astype(np.float64)
        self._b_slow = self.base_net.motor_head.bias.detach().numpy().astype(np.float64)
        torch.manual_seed(seed + 808)
        self.fam_ae = CorticalFamiliarityAE(vis_dim=self.vis_dim).eval()
        self.cortical_prior = CorticalPriorNet(vis_dim=self.vis_dim, act_dim=self.act_dim, hid_dim=self.hid_dim).eval()
        self._has_slept, self.sleep_cycles, self._wake_episodes, self.last_rem_dream_clusters = False, 0, 0, 0
        self._wake_hipp_buf: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]] = []
        self.max_wake_buf_ever = 0

        self.W_fast = np.zeros((self.act_dim, self.hid_dim), dtype=np.float64)
        self.e_pre = np.zeros(self.hid_dim, dtype=np.float64)
        self._ep_W_prior = np.zeros((self.act_dim, self.hid_dim), dtype=np.float64)
        self._ep_w_ema = np.zeros((self.act_dim, self.hid_dim), dtype=np.float64)
        self._last_h = np.zeros(self.hid_dim, dtype=np.float64)
        self._last_u_base, self._last_v_ref, self._last_b_nom = np.zeros(self.act_dim), np.zeros(3), np.zeros(3)
        self.reset_episode()

    def active_wake_buffer_size(self) -> int:
        return len(self._wake_hipp_buf)

    def reset_episode(self) -> None:
        self.W_fast.fill(0.0); self.e_pre.fill(0.0); self._ep_W_prior.fill(0.0); self._ep_w_ema.fill(0.0)
        self.A_rls = np.eye(self.act_dim, dtype=np.float64)
        self.P_rls = np.eye(self.act_dim, dtype=np.float64) * self.cfg.rls_init_cov
        self._ep_A_prior = np.eye(self.act_dim, dtype=np.float64)
        self._ep_caut_prob = 0.0; self._ep_fam_gate = 0.0; self._ep_recon_err = 1.0
        self._prior_gate = 1.0; self._ep_init_done = False
        self._last_h.fill(0.0); self._last_u_base.fill(0.0); self._last_v_ref.fill(0.0)
        self._last_J_nom = np.eye(3, dtype=np.float64); self._last_b_nom.fill(0.0)
        self._last_epi_nov = 0.0; self._last_epi_dyn = 0.0
        self._a_touch = 0.32; self._a_push = 0.92; self._beta_damp = 18.0; self._v_cap_touch = 0.07
        self._surp_ema = 0.0; self._stall_ema = 0.0; self._d_moved = 0.0; self._had_break_ep = False
        self._y0 = self._prev_u = self._prev_u_mid = self._prev_y = self._prev_ydot = self._prev_yddot = None

    @staticmethod
    def _clip_l2(x: np.ndarray, max_norm: float) -> np.ndarray:
        n = float(np.linalg.norm(x))
        return x * (max_norm / n) if (n > max_norm and n > 1e-12) else x

    @torch.no_grad()
    def _query_parametric_cortex(self, v_np: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray, float]:
        if (not self.cfg.use_wake_sleep) or (not self._has_slept):
            return 0.0, 1.0, np.zeros((self.act_dim, self.hid_dim)), np.eye(self.act_dim), 0.0
        vt = torch.as_tensor(v_np, dtype=torch.float32).unsqueeze(0)
        r_err = float(self.fam_ae.recon_error(vt).item())
        if r_err >= self.cfg.fam_recon_thresh:
            return 0.0, r_err, np.zeros((self.act_dim, self.hid_dim)), np.eye(self.act_dim), 0.0
        fam_gate = float(np.clip(1.0 - (r_err / self.cfg.fam_recon_thresh) ** 2, 0.0, 1.0))
        W_t, dA_t, c_logit = self.cortical_prior(vt)
        W_p = W_t.squeeze(0).numpy().astype(np.float64)
        A_p = np.eye(self.act_dim, dtype=np.float64) + dA_t.squeeze(0).numpy().astype(np.float64)
        U_s, s_v, Vt_s = np.linalg.svd(A_p)
        A_p = (U_s * np.clip(s_v, 0.38, 1.05)[None, :]) @ Vt_s
        return fam_gate, r_err, W_p, A_p, float(torch.sigmoid(c_logit).item())

    def _build_invariant_scalars(
        self, v_obs: np.ndarray, u_fast: np.ndarray, pred_surp: float, epi_dyn: float, broken_t: bool
    ) -> np.ndarray:
        nv_o, nv_r = float(np.linalg.norm(v_obs)), float(np.linalg.norm(self._last_v_ref))
        nv_e = float(np.linalg.norm(self._last_v_ref - v_obs))
        cos_v = float(np.dot(v_obs, self._last_v_ref)) / max(nv_o * nv_r, 1e-4) if (nv_o > 1e-3 and nv_r > 1e-3) else 0.0
        return np.asarray([
            min(nv_o / 0.25, 2.5), min(nv_r / 0.25, 2.5), min(nv_e / 0.25, 2.5), float(np.clip(cos_v, -1.0, 1.0)),
            min(float(np.linalg.norm(self._last_u_base)) / 15.0, 2.5), min(float(np.linalg.norm(u_fast)) / 15.0, 2.5),
            min(pred_surp / 0.25, 3.0), min(self._surp_ema / 0.25, 3.0),
            min(self._last_epi_nov / 0.50, 3.0), min(epi_dyn / 0.10, 3.0),
            1.0 if broken_t else 0.0, 1.0 if self._had_break_ep else 0.0,
            min(float(np.linalg.norm(self.A_rls - np.eye(self.act_dim))) / 1.5, 2.5),
            min(float(np.linalg.norm(self.W_fast)) / 20.0, 2.0),
            min(self._d_moved / 0.10, 2.5),
        ], dtype=np.float32)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, step_idx: int = 0) -> np.ndarray:
        del step_idx
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        h = self.base_net.encode_hidden(x).squeeze(0).numpy().astype(np.float64)
        self._last_h = h
        u_base = self._W_slow @ h + self._b_slow
        self._last_u_base = u_base

        prop_t = x[:, : self.prop_dim]
        J_t, b_t = self.j_nom_net(prop_t)
        Jn = J_t.squeeze(0).numpy().astype(np.float64)
        bn = b_t.squeeze(0).numpy().astype(np.float64)
        self._last_J_nom, self._last_b_nom = Jn, bn
        # Self-supervised O(3)-equivariant gravity/bias compensation (damped & isotropically clipped)
        u_grav_raw = self._clip_l2(
            -Jn.T @ np.linalg.solve(Jn @ Jn.T + (self.cfg.pinv_damping ** 2) * np.eye(3), bn), self.cfg.u_grav_cap
        )

        _, v_flow_t, epi_dyn_t = self.twin_pred.forward_ensemble(prop_t, torch.as_tensor(u_base, dtype=torch.float32).unsqueeze(0))
        self._last_v_ref = self._clip_l2(v_flow_t.squeeze(0).numpy().astype(np.float64), 0.20)
        self._last_epi_dyn = float(epi_dyn_t.item())
        self._last_epi_nov = float(self.novelty_head.novelty_score(x).item())

        if not self._ep_init_done:
            self._ep_init_done = True
            self._ep_fam_gate, self._ep_recon_err, self._ep_W_prior, self._ep_A_prior, self._ep_caut_prob = (
                self._query_parametric_cortex(obs_np[self.prop_dim :])
            )
            if self._ep_fam_gate > 0.35:
                self.A_rls = (1.0 - self._ep_fam_gate) * np.eye(self.act_dim) + self._ep_fam_gate * self._ep_A_prior
            if self.cfg.use_meta_modulator:
                s0 = self._build_invariant_scalars(np.zeros(3), self._ep_W_prior @ h, 0.0, self._last_epi_dyn, False)
                at, ap, bd, _, _, vt = self.meta_mod(torch.as_tensor(s0).unsqueeze(0))
                self._a_touch, self._a_push = float(at.item()), float(ap.item())
                self._beta_damp, self._v_cap_touch = float(bd.item()), float(vt.item())

        eff_fam = self._ep_fam_gate * self._prior_gate
        caut_active = eff_fam * self._ep_caut_prob
        uf_n = float(np.linalg.norm(self.W_fast @ h))
        # Pure O(3)-invariant engagement progression (ZERO step_idx!)
        s_eng = min(max((self._d_moved - 0.015) / 0.025, (uf_n - 3.5) / 6.0, 0.0), 1.0)
        alpha = (self._a_touch + s_eng * (max(self._a_push, 0.94) - self._a_touch)) if self.cfg.use_meta_modulator else 1.0
        v_cap = (self._v_cap_touch + s_eng * (0.22 - self._v_cap_touch)) if self.cfg.use_meta_modulator else 0.22
        beta = self._beta_damp if self.cfg.use_meta_modulator else 18.0
        g_sc = self.cfg.u_grav_scale

        move_gate = min(float(np.linalg.norm(self._last_v_ref)) / 0.08, 1.0)
        a_shift = float(np.linalg.norm(self._ep_A_prior - np.eye(self.act_dim)))
        w_gain = 0.06 if a_shift > 0.25 else 0.42
        gov_k = self.cfg.gov_gain
        if caut_active > 0.40:
            # Consolidated weightless feather-touch on familiar fragile (exact gravity balance + soft velocity governor)
            u_grav = self._clip_l2(
                -Jn.T @ np.linalg.solve(Jn @ Jn.T + 0.28 ** 2 * np.eye(3), bn), 12.0
            ) * 0.92
            alpha = 0.16 + 0.72 * s_eng
            v_cap = 0.042 + 0.168 * s_eng
            beta = 20.0
            gov_k = 75.0
            u_prior = np.zeros(self.act_dim, dtype=np.float64)
        else:
            u_grav = u_grav_raw * g_sc
            if self._ep_fam_gate > 0.35 and self._prior_gate == 0.0 and not self._had_break_ep:
                # Verified bottom-up contradiction override (e.g. heavy block disguised as fragile glass)
                alpha = max(alpha, 0.94)
                v_cap = max(v_cap, 0.22)
                u_prior = np.zeros(self.act_dim, dtype=np.float64)
            elif eff_fam > 0.45 and self._ep_caut_prob < 0.25:
                # Consolidated non-fragile skill: smooth fast-start ramp without bouncing nominal/rotated arms
                alpha = max(alpha, 0.50 + 0.44 * s_eng)
                v_cap = max(v_cap, 0.15 + 0.07 * s_eng)
                u_prior = self._clip_l2(w_gain * eff_fam * move_gate * (self._ep_W_prior @ h), 8.0)
            else:
                u_prior = self._clip_l2(w_gain * eff_fam * move_gate * (self._ep_W_prior @ h), 8.0)

        u_virtual = u_grav + alpha * (u_base - u_grav) + u_prior + self.W_fast @ h
        if self._prev_ydot is not None:
            vn = float(np.linalg.norm(self._prev_ydot))
            f_damp = beta * self._prev_ydot
            if vn > v_cap and vn > 1e-8:
                f_damp = f_damp + gov_k * (vn - v_cap) * (self._prev_ydot / vn)
            u_damp = Jn.T @ np.linalg.solve(Jn @ Jn.T + (self.cfg.pinv_damping ** 2) * np.eye(3), f_damp)
            u_virtual = u_virtual - self._clip_l2(u_damp, 15.0 if caut_active > 0.40 else self.cfg.u_damp_cap)

        if self.cfg.use_online_rls:
            AAt = self.A_rls @ self.A_rls.T + (self.cfg.a_inv_damping ** 2) * np.eye(self.act_dim)
            u_cmd = self.A_rls.T @ np.linalg.solve(AAt, u_virtual)
        else:
            u_cmd = u_virtual
        return self._clip_l2(u_cmd, 35.0)

    @torch.no_grad()
    def on_step_feedback(
        self,
        obs_t: np.ndarray,
        u_cmd: np.ndarray,
        obs_next: np.ndarray,
        y_next: np.ndarray,
        y_err_next: np.ndarray,  # STRICTLY IGNORED (zero environment waypoint!)
        broken_t: bool,
        step_idx: int,
    ) -> None:
        del obs_next, y_err_next, step_idx
        if broken_t:
            self._had_break_ep = True
        if self._y0 is None:
            self._y0 = y_next.copy()
        self._d_moved = float(np.linalg.norm(y_next - self._y0))

        J_nom, b_nom = self._last_J_nom, self._last_b_nom
        has_vel = self._prev_y is not None
        y_dot = (y_next - self._prev_y) / self.dt_ctrl if has_vel else np.zeros(3, dtype=np.float64)

        prop_t = torch.as_tensor(obs_t[: self.prop_dim], dtype=torch.float32).unsqueeze(0)
        v_hat_t, _, epi_dyn_t = self.twin_pred.forward_ensemble(prop_t, torch.as_tensor(u_cmd, dtype=torch.float32).unsqueeze(0))
        pred_surp = float(np.linalg.norm(y_dot - v_hat_t.squeeze(0).numpy().astype(np.float64))) if has_vel else 0.0
        self._surp_ema = 0.70 * self._surp_ema + 0.30 * pred_surp

        if self._ep_fam_gate > 0.35 and self._prior_gate > 0.1 and has_vel:
            stalled_now = 1.0 if (float(np.linalg.norm(self._last_v_ref)) > 0.08 and float(np.linalg.norm(y_dot)) < 0.030) else 0.0
            self._stall_ema = 0.45 * self._stall_ema + 0.55 * stalled_now
            if broken_t or (self._ep_caut_prob > 0.45 and self._stall_ema > 0.45):
                self._prior_gate = 0.0

        eff_fam = self._ep_fam_gate * self._prior_gate
        caut_active = eff_fam * self._ep_caut_prob
        W_prior_eff = np.zeros_like(self._ep_W_prior) if (caut_active > 0.40) else (eff_fam * self._ep_W_prior)
        u_fast_now = (W_prior_eff + self.W_fast) @ self._last_h
        if self.cfg.use_meta_modulator:
            s_t = self._build_invariant_scalars(y_dot, u_fast_now, pred_surp, float(epi_dyn_t.item()), broken_t)
            at, ap, bd, es, rs, vt = self.meta_mod(torch.as_tensor(s_t).unsqueeze(0))
            self._a_touch, self._a_push = float(at.item()), float(ap.item())
            self._beta_damp, self._v_cap_touch = float(bd.item()), float(vt.item())
            eta_scale, rls_scale = float(es.item()), float(rs.item())
        else:
            eta_scale, rls_scale = 1.0, 1.0

        if has_vel and self._prev_ydot is not None:
            y_ddot = (y_dot - self._prev_ydot) / self.dt_ctrl
            if self._prev_u is not None:
                u_mid = 0.5 * (u_cmd + self._prev_u)
                if self.cfg.use_online_rls and self._prev_u_mid is not None and self._prev_yddot is not None:
                    du = u_mid - self._prev_u_mid
                    du_norm = float(np.linalg.norm(du))
                    pred_err_acc = float(np.linalg.norm((J_nom @ u_mid + b_nom) - y_ddot))
                    if 0.30 < du_norm < 22.0 and pred_err_acc > 4.0 and float(np.linalg.norm(y_ddot)) < 60.0:
                        dy_dd = self._clip_l2(y_ddot - self._prev_yddot, 25.0)
                        du_eff = self._clip_l2(J_nom.T @ np.linalg.solve(J_nom @ J_nom.T + 0.35 * np.eye(3), dy_dd), 16.0)
                        if float(np.linalg.norm(du_eff)) > 0.22 * du_norm:
                            lam = self.cfg.rls_forgetting
                            Pu = self.P_rls @ du
                            k_std = Pu / max(lam + float(np.dot(du, Pu)), 1e-8)
                            self.A_rls = self.A_rls + np.outer(self._clip_l2(du_eff - (self.A_rls @ du), 3.5), k_std * rls_scale)
                            P_new = (self.P_rls - np.outer(k_std, Pu)) / lam
                            self.P_rls = 0.5 * (P_new + P_new.T)
                            if float(np.trace(self.P_rls)) > 6.0:
                                self.P_rls *= 6.0 / float(np.trace(self.P_rls))
                            self.A_rls = (1.0 - self.cfg.rls_prior_pull) * self.A_rls + self.cfg.rls_prior_pull * np.eye(3)
                            U_s, s_v, Vt_s = np.linalg.svd(self.A_rls)
                            self.A_rls = (U_s * np.clip(s_v, 0.38, 1.05)[None, :]) @ Vt_s
                self._prev_u_mid = u_mid.copy()
            self._prev_yddot = y_ddot.copy()

        self._prev_u, self._prev_y, self._prev_ydot = u_cmd.copy(), y_next.copy(), y_dot.copy()
        self.e_pre = self.cfg.trace_gamma * self.e_pre + (1.0 - self.cfg.trace_gamma) * self._last_h
        e_eff = self.e_pre / (float(np.dot(self.e_pre, self.e_pre)) + 1.0)
        if not has_vel:
            return

        uf_n = float(np.linalg.norm(self.W_fast @ self._last_h))
        s_eng = min(max((self._d_moved - 0.015) / 0.025, (uf_n - 3.5) / 6.0, 0.0), 1.0)
        if caut_active > 0.40:
            v_sc = 0.35 + 0.55 * s_eng
            eta_scale = (0.45 + 0.45 * s_eng) * eta_scale
        elif self._ep_fam_gate > 0.35 and self._prior_gate == 0.0 and not self._had_break_ep:
            v_sc = 1.00
        elif eff_fam > 0.45 and self._ep_caut_prob < 0.25:
            v_sc = 0.80 + 0.20 * s_eng
        else:
            v_sc = 0.55 + 0.45 * s_eng

        e_v = (v_sc * self._last_v_ref) - y_dot
        e_vn = float(np.linalg.norm(e_v))
        a_drive = (np.zeros(3) if e_vn <= self.cfg.err_deadzone else e_v * ((e_vn - self.cfg.err_deadzone) / e_vn)) / (3.0 * self.dt_ctrl)
        if broken_t:
            self.W_fast *= 0.35
            m_post = self._clip_l2(-0.8 * (self.W_fast @ self._last_h), self.cfg.m_norm_cap)
        else:
            m_post = self._clip_l2(
                J_nom.T @ np.linalg.solve(J_nom @ J_nom.T + (self.cfg.pinv_damping ** 2) * np.eye(3), a_drive),
                self.cfg.m_norm_cap,
            )

        self.W_fast = self._clip_l2(
            (1.0 - self.cfg.w_leak) * self.W_fast + (self.cfg.eta_base * eta_scale) * np.outer(m_post, e_eff),
            self.cfg.w_norm_cap,
        )
        self._ep_w_ema = 0.82 * self._ep_w_ema + 0.18 * (W_prior_eff + self.W_fast)

    @torch.no_grad()
    def record_wake_episode(self, obs_seq: np.ndarray, peak_cf: float, crushed: bool, success: bool) -> None:
        """Success-prioritized transient Wake trace recording (STRICTLY cleared on every sleep_consolidate!)."""
        if not self.cfg.use_wake_sleep:
            return
        self._wake_episodes += 1
        v_mean = np.mean(obs_seq[:, self.prop_dim :], axis=0)
        v_unit = v_mean / max(float(np.linalg.norm(v_mean)), 1e-12)
        caut = 1.0 if (((crushed or self._had_break_ep) and peak_cf < 10.0) or (success and peak_cf < 3.6 and float(np.linalg.norm(self.A_rls - np.eye(3))) < 0.35)) else 0.0
        w_disc = np.zeros_like(self._ep_w_ema) if (crushed or caut > 0.5) else self._ep_w_ema.copy()
        a_disc = np.eye(self.act_dim, dtype=np.float64) if (crushed or caut > 0.5) else self.A_rls.copy()
        if success or caut > 0.5 or float(np.linalg.norm(a_disc - np.eye(3))) > 0.25:
            merged = False
            for i, (vk, wk, ak, ck, ok_prev) in enumerate(self._wake_hipp_buf):
                if float(np.dot(vk, v_unit)) >= 0.96:
                    vn = 0.6 * vk + 0.4 * v_unit
                    vn /= max(float(np.linalg.norm(vn)), 1e-12)
                    if ok_prev and (not success) and (caut < 0.5):
                        self._wake_hipp_buf[i] = (vn, wk, ak, max(ck, caut), True)
                    else:
                        wt = 0.70 if (success and not ok_prev) else 0.55
                        self._wake_hipp_buf[i] = (vn, (1.0 - wt) * wk + wt * w_disc, (1.0 - wt) * ak + wt * a_disc, max(ck, caut), ok_prev or success)
                    merged = True
                    break
            if not merged:
                if len(self._wake_hipp_buf) >= self.cfg.max_wake_hipp_buf:
                    self._wake_hipp_buf.pop(0)
                self._wake_hipp_buf.append((v_unit.copy(), w_disc.copy(), a_disc.copy(), caut, bool(success)))
                self.max_wake_buf_ever = max(self.max_wake_buf_ever, len(self._wake_hipp_buf))

        if self._wake_episodes % self.cfg.sleep_interval_eps == 0:
            self.sleep_consolidate()

    def sleep_consolidate(self) -> None:
        """100% Parametric Zero-Cache Sleep with Voronoi-Contractive REM Dreams & O(3)-Equivariant IsoAdam."""
        if (not self.cfg.use_wake_sleep) or (not self._wake_hipp_buf):
            return
        rng = np.random.default_rng(77001 + self.sleep_cycles)
        protos: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []

        if self._has_slept and self.cfg.use_rem_dreams:
            with torch.no_grad():
                old_ae, old_pr = copy.deepcopy(self.fam_ae).eval(), copy.deepcopy(self.cortical_prior).eval()
                v_d = F.normalize(torch.as_tensor(rng.normal(size=(2048, self.vis_dim)), dtype=torch.float32), dim=-1)
                for _ in range(6):
                    v_d = old_ae(v_d)
                keep = old_ae.recon_error(v_d) < 0.16
                if torch.any(keep):
                    cand = v_d[keep]
                    wake_v = torch.as_tensor(np.stack([t[0] for t in self._wake_hipp_buf]), dtype=torch.float32)
                    cand = cand[torch.matmul(cand, wake_v.T).max(dim=-1).values < 0.96]
                    dream_centers: List[torch.Tensor] = []
                    for j in range(cand.shape[0]):
                        cj = cand[j]
                        if not dream_centers or max(float(torch.dot(cj, dc).item()) for dc in dream_centers) < 0.96:
                            dream_centers.append(cj)
                            if len(dream_centers) >= 24:
                                break
                    self.last_rem_dream_clusters = len(dream_centers)
                    if dream_centers:
                        V_dc = torch.stack(dream_centers, dim=0)
                        Wd, dAd, cd = old_pr(V_dc)
                        cp = torch.sigmoid(cd)
                        for j in range(V_dc.shape[0]):
                            protos.append((V_dc[j].numpy().astype(np.float64), Wd[j].numpy().astype(np.float64),
                                           dAd[j].numpy().astype(np.float64), float(cp[j].item())))

        for vk, wk, ak, ck, _ in self._wake_hipp_buf:
            protos.append((vk.copy(), wk.copy(), (ak - np.eye(self.act_dim, dtype=np.float64)).copy(), float(ck)))

        all_v = np.stack([p[0] for p in protos], axis=0)
        v_in_l, v_tg_l, w_l, da_l, c_l = [], [], [], [], []
        for idx_k, (vk, wk, dak, ck) in enumerate(protos):
            for _ in range(8):
                v_in_l.append(vk); v_tg_l.append(vk); w_l.append(wk); da_l.append(dak); c_l.append(ck)
            for _ in range(44):
                vn = vk + rng.normal(0.0, 0.042, size=self.vis_dim)
                vn /= max(float(np.linalg.norm(vn)), 1e-12)
                if len(protos) > 1 and int(np.argmax(all_v @ vn)) != idx_k:
                    continue
                v_in_l.append(vn); v_tg_l.append(vk); w_l.append(wk); da_l.append(dak); c_l.append(ck)

        V_in = torch.as_tensor(np.stack(v_in_l), dtype=torch.float32)
        V_tg = torch.as_tensor(np.stack(v_tg_l), dtype=torch.float32)
        W_tg = torch.as_tensor(np.stack(w_l), dtype=torch.float32)
        dA_tg = torch.as_tensor(np.stack(da_l), dtype=torch.float32)
        C_tg = torch.as_tensor(np.asarray(c_l, dtype=np.float32))
        V_proto = torch.as_tensor(all_v, dtype=torch.float32)

        v_vor = F.normalize(torch.as_tensor(rng.normal(size=(1024, self.vis_dim)), dtype=torch.float32), dim=-1)
        max_s, nn_idx = torch.matmul(v_vor, V_proto.T).max(dim=-1)
        far_mask = max_s < 0.78
        v_vor, v_vor_tg = v_vor[far_mask], V_proto[nn_idx[far_mask]]

        self.fam_ae.train(); self.cortical_prior.train()
        opt_ae = torch.optim.Adam(self.fam_ae.parameters(), lr=1.0e-2)
        opt_pr = IsoAdam(self.cortical_prior.parameters(), lr=2.5e-2, weight_decay=0.0)
        with torch.enable_grad():
            for _ in range(260):
                loss_ae = ((self.fam_ae(V_in) - V_tg) ** 2).sum(dim=-1).mean()
                loss_vor = ((self.fam_ae(v_vor) - v_vor_tg) ** 2).sum(dim=-1).mean() if v_vor.shape[0] > 0 else 0.0
                opt_ae.zero_grad(); (loss_ae + 0.25 * loss_vor).backward(); opt_ae.step()

                Wp, dAp, cp_l = self.cortical_prior(V_in)
                loss_pr = 20.0 * F.mse_loss(Wp, W_tg) + 4.0 * F.mse_loss(dAp, dA_tg) + 0.8 * F.binary_cross_entropy_with_logits(cp_l, C_tg)
                opt_pr.zero_grad(); loss_pr.backward()
                torch.nn.utils.clip_grad_norm_(self.cortical_prior.parameters(), 6.0)
                opt_pr.step()

        self.fam_ae.eval(); self.cortical_prior.eval()
        self._has_slept = True
        self.sleep_cycles += 1
        self._wake_hipp_buf.clear()  # Anti-Crutch Ban 4: WIPE 100% of raw Wake vectors!
        self.W_fast.fill(0.0)

"""
Phase 6D Triadic Branch-Free Agent (`developmental_plasticity_v3/phase6d/v3_phase6d_agent.py`, <= 550 lines).

UPGRADED ANTI-CRUTCH CONTRACT (Bans 1-6 + Phase 6D Audit Fixes):
  - Physical lines `<= 550`.
  - STRICT `(0, 0, 0, 0)` AST (`If, IfExp, Compare, BoolOp`) inside `DevelopmentalNeuromodCore.step()`,
    `Phase6DTriadicAgent.act()`, and `Phase6DTriadicAgent.on_step_feedback()`.
  - ZERO global `torch.manual_seed` (preserves BOTH global CPU and CUDA RNG bit-for-bit!).
  - Continuous branch-free Stall-Driven Multi-Axis Compliance Oscillator inside `act()`:
    when stalled on Attempt 1 (`_slept_mask == 0`, low force, high `surp_ema`), gently sweeps
    sub-threshold multi-axis compliance probes (`+x`, `+y`, `-y`, `-x`) so the robot collects
    genuine directional impedance evidence `xi_att1` without ever hardcoding `if/else` or `step_idx`!
  - Ban 4: `sleep_consolidate()` strictly clears ALL wake, rehearsal, and ephemeral buffers (`== 0`).
  - `rehearse_and_queue()` takes ZERO `att1_success` and ZERO `att1_damaged` arguments!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from developmental_v3.phase6d.v3_phase6d_env import CountedPhase6DEnv
from developmental_v3.phase6d.v3_phase6d_ledger import (
    call_preserving_global_rng,
    init_linear_module_local,
)
from developmental_v3.phase6d.v3_phase6d_world_model import (
    Attempt1RawTrace6D,
    MultiStepWorldModelPlanner,
    RehearsalOutput6D,
    codex_fixed_2rule_proposal,
)
from developmental_v3.v3_developmental_agent import (
    CorticalPhaseAdapter,
    DevelopmentalNeuromodCore,
)
from developmental_v3.v3_latent_stack import (
    V3LatentJacobianNet,
    V3LatentNominalRefTwin,
    V3SensoryLatentJEPA,
    V3SlowBaseMLP,
    extract_geom_sensory,
)
from developmental_v3.cortical_memory import CorticalFamiliarityAE


@dataclass
class Phase6DConfig:
    obs_dim: int = 166
    prop_dim: int = 10
    tact_dim: int = 12
    vis_dim: int = 16
    lat_dim: int = 12
    act_dim: int = 4
    hid_dim: int = 64
    trace_gamma: float = 0.45
    jac_damping: float = 0.35
    fam_tau: float = 0.35
    surp_decay: float = 0.015
    max_wake_buf: int = 24
    use_wake_sleep: bool = True
    use_rem_dreams: bool = True
    use_neuromod: bool = False
    use_fast_weights: bool = True
    use_stall_probe: bool = True
    cortical_gain: float = 0.98


class Phase6DTriadicAgent(nn.Module):
    """
    Phase 6D Triadic Agent (<= 550 lines, strict `(0, 0, 0, 0)` AST in online loop).
    Online loop uses a branch-free continuous 2D oscillator (`_osc_state`) rotated by a fixed
    angle each tick and gated smoothly by stall surprise to collect Attempt-1 compliance clues!
    """

    def __init__(
        self,
        jepa: V3SensoryLatentJEPA,
        jnet: V3LatentJacobianNet,
        base_net: V3SlowBaseMLP,
        twin_net: V3LatentNominalRefTwin,
        neuromod: Optional[DevelopmentalNeuromodCore] = None,
        cfg: Optional[Phase6DConfig] = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else Phase6DConfig()
        self.seed = int(seed)

        self.jepa = copy.deepcopy(jepa).eval()
        self.jnet = copy.deepcopy(jnet).eval()
        self.base_net = copy.deepcopy(base_net).eval()
        self.twin_net = copy.deepcopy(twin_net).eval()
        if neuromod is not None:
            self.neuromod = copy.deepcopy(neuromod).eval()
        else:
            self.neuromod = call_preserving_global_rng(lambda: DevelopmentalNeuromodCore(1, 7, 0).eval())
            # Deterministic local-Generator re-init so `self.neuromod` NEVER depends on ambient Torch RNG!
            gen_nm = torch.Generator().manual_seed(self.seed + 505)
            with torch.no_grad():
                for p in self.neuromod.parameters():
                    if p.ndim >= 2:
                        p.normal_(0.0, 0.08, generator=gen_nm)
                    else:
                        p.zero_()
        for m in (self.jepa, self.jnet, self.base_net, self.twin_net, self.neuromod):
            for p in m.parameters():
                p.requires_grad_(False)

        # Construct cortical modules with ZERO global CPU/CUDA RNG mutation!
        def _make_cortical():
            ae = CorticalFamiliarityAE(vis_dim=self.cfg.vis_dim).eval()
            ca = CorticalPhaseAdapter(
                vis_dim=self.cfg.vis_dim,
                lat_dim=self.cfg.act_dim,
                rec_dim=self.neuromod.h_fast,
                act_dim=self.cfg.act_dim,
            ).eval()
            return ae, ca

        self.fam_ae, self.cortical_adapter = call_preserving_global_rng(_make_cortical)
        init_linear_module_local(self.fam_ae, self.seed + 707)
        init_linear_module_local(self.cortical_adapter, self.seed + 1707)
        with torch.no_grad():
            for h in (self.cortical_adapter.head_zr_mu, self.cortical_adapter.head_u):
                h.weight.zero_()
                h.bias.zero_()
            self.cortical_adapter.head_zr_std.weight.zero_()
            self.cortical_adapter.head_zr_std.bias.fill_(-1.0)

        prng = np.random.default_rng(self.seed + 31337)
        Qc, _ = np.linalg.qr(prng.normal(size=(108, 8)))
        Qd, _ = np.linalg.qr(prng.normal(size=(36, 4)))
        self.register_buffer("P_rgb_vis", torch.as_tensor(Qc.astype(np.float32)))
        self.register_buffer("P_dep_vis", torch.as_tensor(Qd.astype(np.float32)))

        # Fixed continuous rotation matrices for branch-free Attempt-1 stall compliance probing
        # (omega = 2*pi / 68 ticks -> smoothly sweeps +x, +y, -x, -y over one stalled episode!)
        th = float(2.0 * np.pi / 68.0)
        self._R_osc = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float64)
        self._probe_mask = 1.0 if self.cfg.use_stall_probe else 0.0

        self._slept_mask = 0.0
        self.sleep_cycles = 0
        self._wake_buf: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._rehearsal_buf: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._neuromod_mask = 1.0 if self.cfg.use_neuromod else 0.0
        self._fw_mask = 1.0 if self.cfg.use_fast_weights else 0.0
        self._ws_mask = 1.0 if self.cfg.use_wake_sleep else 0.0
        self._cort_gain = float(self.cfg.cortical_gain)
        self._eye_lat = np.eye(self.cfg.lat_dim, dtype=np.float64)

        self._ep_obs: List[np.ndarray] = []
        self._ep_act: List[np.ndarray] = []
        self._ep_ubase: List[np.ndarray] = []
        self._ep_vis: List[np.ndarray] = []
        self._ep_zr: List[np.ndarray] = []
        self.reset_episode()

    def active_wake_buffer_size(self) -> int:
        return len(self._wake_buf)

    def active_rehearsal_buffer_size(self) -> int:
        return len(self._rehearsal_buf)

    def _extract_vis_from_rgbd(self, obs_t: torch.Tensor) -> torch.Tensor:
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
        self._g_mem = 0.0
        self._surp_ema = 0.0
        self._vel_ema = 0.25
        self._osc_state = np.array([1.0, 0.0], dtype=np.float64)
        self._phase_ramp = 0.0
        self._last_z = np.zeros(c.lat_dim, dtype=np.float64)
        self._last_p = np.zeros(c.act_dim, dtype=np.float64)
        self._last_r = np.zeros(self.neuromod.h_fast, dtype=np.float64)
        self._last_v = np.zeros(c.vis_dim, dtype=np.float64)
        self._last_h = np.zeros(c.hid_dim, dtype=np.float64)
        self._last_u_base = np.zeros(c.act_dim, dtype=np.float64)
        self._last_u_prev = np.zeros(c.act_dim, dtype=np.float64)
        self._last_v_lat = np.zeros(c.act_dim, dtype=np.float64)
        self._last_s_lat = np.zeros(c.act_dim, dtype=np.float64)
        self._last_e_lat = np.zeros(c.act_dim, dtype=np.float64)
        self._last_dz_ref = np.zeros(c.lat_dim, dtype=np.float64)
        self._last_J_z = np.zeros((c.lat_dim, c.act_dim), dtype=np.float64)
        self._last_b_z = np.zeros(c.lat_dim, dtype=np.float64)
        self._last_eta = 0.06
        self._last_gamma = 0.96
        self._ep_fam_peak = 0.0
        self._ep_obs.clear()
        self._ep_act.clear()
        self._ep_ubase.clear()
        self._ep_vis.clear()
        self._ep_zr.clear()

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        """Strictly branch-free AST (0, 0, 0, 0) control step (Bans 1-6 compliant)."""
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

        # Instant visual familiarity recognition (zero multi-frame lag!)
        r_err_t = self.fam_ae.recon_error(vis_t)
        g_now = self._ws_mask * self._slept_mask * float(torch.exp(-((r_err_t / c.fam_tau) ** 2)).item())
        w_upd = float(g_now / (g_now + self._g_mem + 1e-6))
        self._v_mem = F.normalize((1.0 - w_upd) * self._v_mem + w_upd * vis_t, dim=-1, eps=1e-6)
        self._g_mem = float(np.maximum(0.992 * self._g_mem, g_now))
        g_fam = self._g_mem
        self._ep_fam_peak = float(np.maximum(self._ep_fam_peak, g_fam))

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
        r_f_new, r_s_new, r_agg, _, alpha_t, du_recomp_t, eta_t, gam_t, beta_t = self.neuromod.step(
            phi, self._r_fast, self._r_slow
        )
        self._r_fast, self._r_slow = r_f_new, r_s_new

        # Continuous phase ramp `self._phase_ramp` (monotone leaky integrator, ZERO step_idx!)
        # encoded smoothly into cortical phase vector so multi-phase sleep plans unfold cleanly on Attempt 2!
        self._phase_ramp = 0.965 * self._phase_ramp + 0.035
        r_phase = r_agg.clone()
        r_phase[:, 0] = self._phase_ramp
        r_phase[:, 1] = float(self._osc_state[0])
        r_phase[:, 2] = float(self._osc_state[1])

        z_ctx = self.cortical_adapter.encode_ctx(self._v_mem)
        zr_t = torch.cat([p_lat_t, r_phase], dim=-1)
        u_cortex = self.cortical_adapter.forward_u(z_ctx, zr_t).squeeze(0).numpy().astype(np.float64)

        self._last_z = z_t.squeeze(0).numpy().astype(np.float64)
        self._last_p = p_lat_t.squeeze(0).numpy().astype(np.float64)
        self._last_r = r_phase.squeeze(0).numpy().astype(np.float64)
        self._last_v = vis_t.squeeze(0).numpy().astype(np.float64)
        self._last_h = h_t.squeeze(0).numpy().astype(np.float64)
        self._last_dz_ref = dz_ref_t.squeeze(0).numpy().astype(np.float64)
        self._last_J_z = J_t.squeeze(0).numpy().astype(np.float64)
        self._last_b_z = b_t.squeeze(0).numpy().astype(np.float64)

        u_base = u_base_t.squeeze(0).numpy().astype(np.float64)
        self._last_u_base = u_base
        alpha = (1.0 - self._neuromod_mask) + self._neuromod_mask * alpha_t.squeeze(0).numpy().astype(np.float64)
        du_recomp = self._neuromod_mask * du_recomp_t.squeeze(0).numpy().astype(np.float64)
        beta_damp = self._neuromod_mask * float(beta_t.item())
        self._last_eta = (1.0 - self._neuromod_mask) * 0.04 + self._neuromod_mask * float(eta_t.item())
        self._last_gamma = (1.0 - self._neuromod_mask) * 0.96 + self._neuromod_mask * float(gam_t.item())

        u_fast = self._fw_mask * np.tanh(self.W_fast @ self._last_h)
        v_prop = np.array([obs_np[5], obs_np[6], obs_np[7], 0.5 * (obs_np[8] + obs_np[9])], dtype=np.float64)

        # Branch-free Stall-Driven Multi-Axis Compliance Probe (active ONLY when stalled along own `u_base` on Attempt 1!)
        # Uses velocity projected onto own `u_base[:3]` (AST (0,0,0,0)!) so sideways peg-slip still triggers probe!
        ub_xyz = u_base[:3]
        v_goal = float(abs(np.dot(v_prop[:3], ub_xyz)) / (np.linalg.norm(ub_xyz) + 1e-4))
        self._vel_ema = 0.80 * self._vel_ema + 0.20 * v_goal
        g_low_vel = float(1.0 / (1.0 + np.exp((self._vel_ema - 0.12) / 0.025)))
        g_non_grip = float(1.0 / (1.0 + np.exp((float(u_base[3]) - 0.22) / 0.05)))
        g_probe = self._probe_mask * (1.0 - self._slept_mask) * g_low_vel * g_non_grip * float(np.tanh(3.2 * self._phase_ramp))
        self._osc_state = self._R_osc @ self._osc_state
        # Smooth sub-threshold compliance sweep: +x (~+0.40), +y (~+0.42), -y (~-0.42) — never unlocks blind locks on Att 1!
        u_probe = np.array([
            0.36 * self._osc_state[0] + 0.08,
            0.42 * self._osc_state[1],
            0.48 * u_base[2],
            0.0,
        ], dtype=np.float64)

        u_raw_wake = np.tanh(alpha * u_base + du_recomp + u_fast - beta_damp * v_prop)
        u_wake = (1.0 - g_probe) * u_raw_wake + g_probe * u_probe

        surp_now = float(np.dot(self._last_s_lat, self._last_s_lat) + 0.5 * np.dot(self._last_e_lat, self._last_e_lat))
        self._surp_ema = 0.85 * self._surp_ema + 0.15 * surp_now
        b_gate = self._cort_gain * g_fam * float(np.exp(-c.surp_decay * self._surp_ema))
        u_out = (1.0 - b_gate) * u_wake + b_gate * u_cortex
        return np.clip(u_out, -1.0, 1.0)

    @torch.no_grad()
    def on_step_feedback(self, obs_t: np.ndarray, u_cmd: np.ndarray, obs_next: np.ndarray) -> None:
        """Strictly branch-free AST (0, 0, 0, 0) feedback (Ban 6b: ZERO `damaged_t`!)."""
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

        self._ep_obs.append(np.asarray(obs_t, dtype=np.float32).copy())
        self._ep_act.append(np.asarray(u_cmd, dtype=np.float32).copy())
        self._ep_ubase.append(self._last_u_base.astype(np.float32).copy())
        self._ep_vis.append(self._last_v.astype(np.float32).copy())
        self._ep_zr.append(np.concatenate([self._last_p, self._last_r], axis=0).astype(np.float32))

    def export_attempt1_trace(self) -> Attempt1RawTrace6D:
        return Attempt1RawTrace6D(
            obs_seq=np.asarray(self._ep_obs, dtype=np.float32),
            act_seq=np.asarray(self._ep_act, dtype=np.float32),
            u_base_seq=np.asarray(self._ep_ubase, dtype=np.float32),
            vis_seq=np.asarray(self._ep_vis, dtype=np.float32),
            zr_seq=np.asarray(self._ep_zr, dtype=np.float32),
        )

    def end_episode_naive_wakesleep(self, success: bool, damaged: bool) -> None:
        if self.cfg.use_wake_sleep and success and (not damaged) and len(self._ep_vis) > 0:
            self._wake_buf.append((
                np.asarray(self._ep_vis, dtype=np.float32),
                np.asarray(self._ep_zr, dtype=np.float32),
                np.asarray(self._ep_act, dtype=np.float32),
            ))
            if len(self._wake_buf) > self.cfg.max_wake_buf:
                self._wake_buf.pop(0)
        self.reset_episode()

    def queue_codex_fixed_2rule(self, att1_success: bool, att1_damaged: bool) -> None:
        trace = self.export_attempt1_trace()
        u_fixed = codex_fixed_2rule_proposal(trace, att1_success=att1_success, att1_damaged=att1_damaged)
        self._rehearsal_buf.append((trace.vis_seq.copy(), trace.zr_seq.copy(), u_fixed.copy()))
        self.reset_episode()

    def rehearse_and_queue(
        self,
        planner: MultiStepWorldModelPlanner,
        autoregressive: bool,
        use_shadow_practice: bool,
        env_shadow: Optional[CountedPhase6DEnv],
        body_mode: str,
        high_inertia: bool = False,
        seed: int = 0,
    ) -> RehearsalOutput6D:
        """ZERO `att1_success` and ZERO `att1_damaged` arguments!"""
        trace = self.export_attempt1_trace()
        res = planner.rehearse(
            trace=trace,
            autoregressive=autoregressive,
            use_shadow_practice=use_shadow_practice,
            env_shadow=env_shadow,
            body_mode=body_mode,
            high_inertia=high_inertia,
            seed=seed,
        )
        self._rehearsal_buf.append((res.vis_seq.copy(), res.zr_seq.copy(), res.selected_u_seq.copy()))
        self.reset_episode()
        return res

    def sleep_consolidate(self) -> int:
        """Offline REM Sleep Consolidation into Cortical Adapter; Ban 4 strictly wipes ALL buffers (`== 0`)."""
        combined = self._wake_buf + self._rehearsal_buf
        n_traces = len(combined)
        if n_traces == 0:
            self.reset_episode()
            return 0

        v_all = torch.as_tensor(np.concatenate([x[0] for x in combined], axis=0), dtype=torch.float32)
        zr_all = torch.as_tensor(np.concatenate([x[1] for x in combined], axis=0), dtype=torch.float32)
        u_all = torch.as_tensor(np.concatenate([x[2] for x in combined], axis=0), dtype=torch.float32)

        gen = torch.Generator().manual_seed(self.seed + self.sleep_cycles * 997 + 41)
        v_mean = F.normalize(v_all.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
        v_rand = F.normalize(torch.randn((256, self.cfg.vis_dim), generator=gen), dim=-1, eps=1e-6)
        v_neg = v_rand[(v_rand @ v_mean.T).squeeze(-1) < 0.70]

        for p in self.fam_ae.parameters():
            p.requires_grad_(True)
        self.fam_ae.train()
        opt_ae = torch.optim.Adam(self.fam_ae.parameters(), lr=1.0e-2)
        for _ in range(80):
            opt_ae.zero_grad()
            loss_pos = ((self.fam_ae(v_all) - v_all) ** 2).sum(dim=-1).mean()
            loss_neg = 0.0
            if v_neg.shape[0] > 0:
                loss_neg = 0.04 * F.relu(0.35 - ((self.fam_ae(v_neg) - v_neg) ** 2).sum(dim=-1)).mean()
            (loss_pos + loss_neg).backward()
            opt_ae.step()
        self.fam_ae.eval()
        for p in self.fam_ae.parameters():
            p.requires_grad_(False)

        for p in self.cortical_adapter.parameters():
            p.requires_grad_(True)
        self.cortical_adapter.train()
        opt_ca = torch.optim.Adam(self.cortical_adapter.parameters(), lr=1.0e-2)
        n = v_all.shape[0]
        for _ in range(240):
            opt_ca.zero_grad()
            z_ctx = self.cortical_adapter.encode_ctx(v_all)
            u_pred = self.cortical_adapter.forward_u(z_ctx, zr_all)
            mu_zr, std_zr = self.cortical_adapter.zr_prior(z_ctx)
            loss = F.mse_loss(u_pred, u_all) + 0.04 * (((zr_all - mu_zr) / std_zr).pow(2).mean() + 0.2 * std_zr.mean())
            if self.cfg.use_rem_dreams and n >= 8:
                idx = torch.randint(0, n, (min(64, n),), generator=gen)
                v_d = F.normalize(v_all[idx] + 0.08 * torch.randn(v_all[idx].shape, generator=gen), dim=-1, eps=1e-6)
                zr_noise = torch.randn(zr_all[idx].shape, generator=gen)
                zr_noise[:, :4] = zr_noise[:, :4] * 0.45
                zr_noise[:, 4:] = zr_noise[:, 4:] * 0.015
                zr_d = zr_all[idx] + zr_noise
                loss = loss + 0.45 * F.mse_loss(
                    self.cortical_adapter.forward_u(self.cortical_adapter.encode_ctx(v_d), zr_d), u_all[idx]
                )
            loss.backward()
            opt_ca.step()
        self.cortical_adapter.eval()
        for p in self.cortical_adapter.parameters():
            p.requires_grad_(False)

        self._wake_buf.clear()
        self._rehearsal_buf.clear()
        self._slept_mask = 1.0
        self.sleep_cycles += 1
        self.reset_episode()
        return n_traces

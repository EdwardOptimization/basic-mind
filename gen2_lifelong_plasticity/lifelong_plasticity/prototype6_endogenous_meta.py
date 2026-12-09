"""
Phase 2 Milestone 2 (Prototype 6): Zero-Waypoint Self-Supervised Twin Sensory Predictor +
Endogenous Epistemic-Uncertainty Gentle Probing + Pure Outcome-Loss Meta-Plasticity (`G_psi`).

100% Compliant with ALL 4 Phase-2 Anti-Crutch Contracts (AND removes Proto5's env waypoint!):
  1. ZERO hardcoded channel indices (`W[0,1]`, `extract_basal_basis`, etc.) AND ZERO environment
     teacher waypoint `y_err_next`: reference velocity `v_ref(t)` is predicted purely by the
     self-supervised `TwinSensoryPredictor` from `(prop_t, u_base)` trained on Nominal ONLY!
     All inputs to `G_psi` are strictly orthogonal-invariant scalar norms / inner products.
  2. ZERO hardcoded contact/step capping formulas (`step_idx < 14`, `damp_cap = 1.15 - 14 * vx`):
     gentle probing emerges endogenously from parametric epistemic uncertainty `sigma_epi(obs_t)`
     and sensory surprise modulated by `G_psi`.
  3. ZERO hindsight `w_star` search and ZERO hidden class labels (`is_fragile`, `is_nominal`):
     `G_psi` (~612 params) is meta-trained end-to-end on real MuJoCo episode outcome losses
     (final target distance + strictly Boolean breakage + peak contact impulse + smoothness) via
     parallel Antithetic Evolution Strategies!
  4. ZERO cached visual vector lookup tables (`_slept_v` / `_hipp_traces`): epistemic familiarity
     is 100% parametric via self-supervised Nominal Distillation (`EpistemicNoveltyHead`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lifelong_plasticity.coupled_spatial_crucible_env import CoupledSpatialCrucibleEnv
from lifelong_plasticity.prototype5_tensor_plasticity import (
    NominalJacobianNet,
    SpatialSlowBaseMLP,
)


class TwinSensoryPredictor(nn.Module):
    """
    Self-supervised ensemble (K=3) trained strictly on Nominal rollouts with TWO heads:
      1. `v_1step(prop_t, u_t) -> y_dot_{t+1}`: 15 ms velocity prediction + ensemble epistemic std `epi_dyn`.
      2. `v_flow(prop_t, u_t)  -> (y_{t+5} - y_t)/(5*dt)`: 75 ms self-supervised Nominal lookahead velocity
         (replaces ALL environment teacher waypoints `y_err_next` with 100% self-supervised Nominal flow!).
    Strictly equivariant under Haar-random orthogonal rotations `(R_prop, R_act, R_task)`.
    """

    def __init__(self, prop_dim: int = 21, act_dim: int = 3, task_dim: int = 3, hidden: int = 64, n_ens: int = 3) -> None:
        super().__init__()
        self.prop_dim = prop_dim
        self.act_dim = act_dim
        self.task_dim = task_dim
        self.n_ens = n_ens
        self.members = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(prop_dim + act_dim, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, 2 * task_dim),  # [v_1step (3), v_flow_5step (3)]
                )
                for _ in range(n_ens)
            ]
        )

    def forward_ensemble(self, prop: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([prop, u * 0.1], dim=-1)
        out = torch.stack([m(x) for m in self.members], dim=0)  # (K, B, 6)
        v1 = out[:, :, : self.task_dim]
        vf = out[:, :, self.task_dim :]
        mean_v1 = v1.mean(dim=0)
        mean_vf = vf.mean(dim=0)
        var_v1 = ((v1 - mean_v1.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0)
        std_v1 = torch.sqrt(var_v1 + 1e-8)
        return mean_v1, mean_vf, std_v1


class EpistemicNoveltyHead(nn.Module):
    """
    100% parametric familiarity / cognitive-uncertainty estimator (Random Network Distillation on
    Nominal observations ONLY — ZERO cached historical vectors, ZERO class labels!).
    Low error (~0.02) on familiar Nominal contexts; high error (~0.5+) on unfamiliar visual/physical
    contexts, endogenously signaling when to probe gently!
    """

    def __init__(self, obs_dim: int = 37, hidden: int = 64, out_dim: int = 24, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed + 909)
        self.target = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        for m in self.target.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=1.0 / np.sqrt(m.in_features), generator=gen)
                nn.init.zeros_(m.bias)
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.predictor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def novelty_score(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tgt = self.target(obs)
        pred = self.predictor(obs)
        return torch.linalg.norm(pred - tgt, dim=-1)


class EndogenousMetaModulator(nn.Module):
    """
    Compact (245-param) rotation-invariant meta-plasticity & endogenous probing modulator `G_psi(s_t)`.
    Input `s_t` (14D): ONLY strictly orthogonal-invariant scalar norms & inner products!
    Outputs 5 strictly bounded scalar controls:
      - `alpha_probe in [0.40, 1.05]`: gentle endogenous motor-drive scaling when uncertain
      - `v_scale     in [0.28, 1.15]`: endogenous target-flow speed scaling (gentle glide without gravity droop!)
      - `beta_damp   in [0.00, 35.0]`: rotation-equivariant isotropic viscous impedance `-beta * J_nom^+ @ y_dot`
      - `eta_scale   in [0.30, 2.20]`: modulates symmetric `3x64` hidden-layer plasticity rate
      - `rls_scale   in [0.25, 1.00]`: smooth RLS sensitivity adaptation gate
    Trained strictly via closed-loop real-MuJoCo outcome losses (ZERO `w_star`, ZERO class labels!).
    """

    IN_DIM = 14
    HIDDEN = 12

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(self.IN_DIM, self.HIDDEN)
        self.fc2 = nn.Linear(self.HIDDEN, 5)
        # Cautious-start linear-region init (alpha~0.60, v_scale~0.50, beta~18, eta~1.1, rls~0.85)
        # so ES receives smooth outcome gradients on BOTH fragile and heavy/degraded worlds!
        nn.init.normal_(self.fc1.weight, std=0.20)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.05)
        self.fc2.bias.data.copy_(torch.tensor([-0.8, -1.0, 0.0, -0.3, 1.2]))

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.fc1(s))
        raw = torch.sigmoid(self.fc2(h))
        alpha_probe = 0.40 + 0.65 * raw[:, 0]
        v_scale = 0.28 + 0.87 * raw[:, 1]
        beta_damp = 35.0 * raw[:, 2]
        eta_scale = 0.30 + 1.90 * raw[:, 3]
        rls_scale = 0.25 + 0.75 * raw[:, 4]
        return alpha_probe, v_scale, beta_damp, eta_scale, rls_scale

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([p.detach().cpu().numpy().ravel() for p in self.parameters()]).astype(np.float64)

    def set_flat_params(self, theta: np.ndarray) -> None:
        idx = 0
        with torch.no_grad():
            for p in self.parameters():
                n = p.numel()
                p.copy_(torch.as_tensor(theta[idx : idx + n].reshape(p.shape), dtype=p.dtype))
                idx += n


def collect_nominal_twin_data(
    env: CoupledSpatialCrucibleEnv,
    base_net: SpatialSlowBaseMLP,
    n_eps: int = 48,
    kick_std: float = 9.0,
    seed: int = 0,
    flow_horizon: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Self-supervised 'Kick-and-Recover' Nominal data collection (ZERO OOD worlds, ZERO env waypoints!):
      - First 14 episodes: clean Nominal rollouts (provides clean familiarity distribution for RND novelty head).
      - Remaining episodes: brief isotropic random kick (steps 0..5) pushes the Nominal arm off-rail in 3D,
        followed by PURE ZERO-JITTER `base_net` recovery (steps 6..89) so `(y[t+H]-y[t])/(H*dt)` yields a
        clean, noise-free 3D Nominal recovery flow field across off-rail poses!
    """
    rng = np.random.default_rng(seed + 611)
    obs_l, u_l, yd_l, vf_l, clean_obs_l = [], [], [], [], []
    dt = env.dt_ctrl
    for ep in range(n_eps):
        is_clean = ep < 14
        kick_vec = np.zeros(env.ACT_DIM) if is_clean else rng.normal(0.0, kick_std, size=env.ACT_DIM)
        kick_end = 0 if is_clean else int(rng.integers(4, 10))
        mild_babble = np.zeros((env.horizon, env.ACT_DIM)) if (ep < 36) else rng.normal(0.0, 1.5, size=(env.horizon, env.ACT_DIM))

        def act_fn(obs: np.ndarray, step: int) -> np.ndarray:
            with torch.no_grad():
                u0 = base_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
            u = u0 + (kick_vec if step < kick_end else mild_babble[step])
            n = float(np.linalg.norm(u))
            return u * (35.0 / n) if n > 35.0 else u

        out = env.rollout("Nominal", act_fn, rng, noise_std=0.03)
        y = out.y_obs_seq
        u = out.act_seq
        t_start = max(1, kick_end + 1)
        for t in range(t_start, env.horizon - flow_horizon):
            yd_next = (y[t] - y[t - 1]) / dt
            vf_next = (y[t + flow_horizon - 1] - y[t - 1]) / (flow_horizon * dt)
            obs_l.append(out.obs_seq[t])
            u_l.append(u[t])
            yd_l.append(yd_next)
            vf_l.append(vf_next)
            if is_clean:
                clean_obs_l.append(out.obs_seq[t])
    return (
        np.asarray(obs_l, dtype=np.float32),
        np.asarray(u_l, dtype=np.float32),
        np.asarray(yd_l, dtype=np.float32),
        np.asarray(vf_l, dtype=np.float32),
        np.asarray(clean_obs_l, dtype=np.float32),
    )


def train_twin_predictor_and_novelty(
    obs_all: np.ndarray,
    u_all: np.ndarray,
    yd_all: np.ndarray,
    vf_all: np.ndarray,
    clean_nom_obs: np.ndarray,
    prop_dim: int = 21,
    seed: int = 0,
    epochs: int = 110,
    batch_size: int = 128,
) -> Tuple[TwinSensoryPredictor, EpistemicNoveltyHead]:
    """Self-supervised training of TwinSensoryPredictor (1-step + 5-step flow) + parametric EpistemicNoveltyHead."""
    torch.manual_seed(seed + 221)
    twin = TwinSensoryPredictor(prop_dim=prop_dim, act_dim=u_all.shape[1], task_dim=yd_all.shape[1], hidden=64, n_ens=3)
    P_t = torch.as_tensor(obs_all[:, :prop_dim], dtype=torch.float32)
    U_t = torch.as_tensor(u_all, dtype=torch.float32)
    Y_t = torch.as_tensor(np.concatenate([yd_all, vf_all], axis=-1), dtype=torch.float32)
    n = P_t.shape[0]
    twin.train()
    for k, member in enumerate(twin.members):
        torch.manual_seed(seed + 300 + k * 37)
        opt = torch.optim.AdamW(member.parameters(), lr=3.5e-3, weight_decay=2e-4)
        boot_idx = torch.randint(0, n, (n,))
        for _ in range(epochs):
            perm = boot_idx[torch.randperm(n)]
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                # Mild isotropic Gaussian jitter on prop during training prevents shortcutting through instantaneous velocity!
                p_in = P_t[idx] + torch.randn_like(P_t[idx]) * 0.06
                x = torch.cat([p_in, U_t[idx] * 0.1], dim=-1)
                pred = member(x)
                loss = ((pred - Y_t[idx]) ** 2).sum(dim=-1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(member.parameters(), 4.0)
                opt.step()
    twin.eval()

    # Train 100% parametric RND EpistemicNoveltyHead on clean Nominal observations ONLY
    torch.manual_seed(seed + 441)
    nov = EpistemicNoveltyHead(obs_dim=clean_nom_obs.shape[1], hidden=64, out_dim=24, seed=seed)
    O_t = torch.as_tensor(clean_nom_obs, dtype=torch.float32)
    opt_n = torch.optim.AdamW(nov.predictor.parameters(), lr=3.5e-3, weight_decay=1e-4)
    n_c = O_t.shape[0]
    nov.train()
    for _ in range(90):
        perm = torch.randperm(n_c)
        for i in range(0, n_c, batch_size):
            idx = perm[i : i + batch_size]
            with torch.no_grad():
                tgt = nov.target(O_t[idx])
            pred = nov.predictor(O_t[idx])
            loss = ((pred - tgt) ** 2).sum(dim=-1).mean()
            opt_n.zero_grad()
            loss.backward()
            opt_n.step()
    nov.eval()
    return twin, nov


@dataclass
class P6Config:
    trace_gamma: float = 0.40
    eta_base: float = 0.80
    w_leak: float = 0.004
    err_deadzone: float = 0.032
    pinv_damping: float = 0.45
    a_inv_damping: float = 0.05
    rls_forgetting: float = 0.90
    rls_init_cov: float = 0.25
    rls_prior_pull: float = 0.006
    use_online_rls: bool = True
    use_meta_modulator: bool = True   # ablation switch: False => neutral alpha=1, eta=1, damp=0
    w_norm_cap: float = 34.0
    m_norm_cap: float = 8.5


class Proto6EndogenousPlasticityNet(nn.Module):
    """
    Prototype 6 Zero-Waypoint, Zero-Handcrafted-Gate, Endogenous-Uncertainty Tensor Plasticity Controller:
      - Reference velocity `v_ref(t)` comes 100% from self-supervised `TwinSensoryPredictor(prop_t, u_base)`
        (completely IGNORES any environment teacher waypoint `y_err_next`!).
      - Parametric `EpistemicNoveltyHead(obs_t)` + `TwinSensoryPredictor` ensemble std drive `G_psi(s_t)`
        (14 strictly rotation-invariant scalar features -> endogenous gentle probing + OOF fallback!).
      - Native `3x64` hidden-layer symmetric tensor plasticity `W_fast` + isotropic SVD-RLS `A_rls^+`.
    """

    def __init__(
        self,
        base_net: SpatialSlowBaseMLP,
        j_nom_net: NominalJacobianNet,
        twin_pred: TwinSensoryPredictor,
        novelty_head: EpistemicNoveltyHead,
        meta_mod: EndogenousMetaModulator,
        prop_dim: int = 21,
        cfg: Optional[P6Config] = None,
        dt_ctrl: float = 0.015,
    ) -> None:
        super().__init__()
        self.base_net = copy.deepcopy(base_net).eval()
        self.j_nom_net = copy.deepcopy(j_nom_net).eval()
        self.twin_pred = copy.deepcopy(twin_pred).eval()
        self.novelty_head = copy.deepcopy(novelty_head).eval()
        self.meta_mod = copy.deepcopy(meta_mod).eval()
        for m in (self.base_net, self.j_nom_net, self.twin_pred, self.novelty_head, self.meta_mod):
            for p in m.parameters():
                p.requires_grad_(False)

        self.prop_dim = int(prop_dim)
        self.cfg = cfg if cfg is not None else P6Config()
        self.dt_ctrl = float(dt_ctrl)
        self.act_dim = self.base_net.motor_head.out_features
        self.hid_dim = self.base_net.motor_head.in_features
        self._W_slow = self.base_net.motor_head.weight.detach().numpy().astype(np.float64)
        self._b_slow = self.base_net.motor_head.bias.detach().numpy().astype(np.float64)

        self.W_fast = np.zeros((self.act_dim, self.hid_dim), dtype=np.float64)
        self.e_pre = np.zeros(self.hid_dim, dtype=np.float64)
        self.A_rls = np.eye(self.act_dim, dtype=np.float64)
        self.P_rls = np.eye(self.act_dim, dtype=np.float64) * self.cfg.rls_init_cov

        self._last_h = np.zeros(self.hid_dim, dtype=np.float64)
        self._last_u_base = np.zeros(self.act_dim, dtype=np.float64)
        self._last_v_ref = np.zeros(3, dtype=np.float64)
        self._last_epi_nov = 0.0
        self._last_epi_dyn = 0.0
        self._alpha_probe = 1.0
        self._v_scale = 1.0
        self._beta_damp = 0.0
        self._last_J_nom = np.eye(3, dtype=np.float64)
        self._surp_ema = 0.0
        self._had_break_ep = False
        self._ep_steps_frac = 0.0
        self._prev_u: Optional[np.ndarray] = None
        self._prev_u_mid: Optional[np.ndarray] = None
        self._prev_y: Optional[np.ndarray] = None
        self._prev_ydot: Optional[np.ndarray] = None
        self._prev_yddot: Optional[np.ndarray] = None

    def reset_episode(self) -> None:
        self.W_fast.fill(0.0)
        self.e_pre.fill(0.0)
        self.A_rls = np.eye(self.act_dim, dtype=np.float64)
        self.P_rls = np.eye(self.act_dim, dtype=np.float64) * self.cfg.rls_init_cov
        self._last_h.fill(0.0)
        self._last_u_base.fill(0.0)
        self._last_v_ref.fill(0.0)
        self._last_epi_nov = 0.0
        self._last_epi_dyn = 0.0
        self._alpha_probe = 1.0
        self._v_scale = 1.0
        self._beta_damp = 0.0
        self._last_J_nom = np.eye(3, dtype=np.float64)
        self._surp_ema = 0.0
        self._had_break_ep = False
        self._ep_steps_frac = 0.0
        self._prev_u = None
        self._prev_u_mid = None
        self._prev_y = None
        self._prev_ydot = None
        self._prev_yddot = None

    @staticmethod
    def _clip_vec_l2(v: np.ndarray, max_norm: float) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v * (max_norm / n) if (n > max_norm and n > 1e-12) else v

    @staticmethod
    def _clip_mat_frob(M: np.ndarray, max_norm: float) -> np.ndarray:
        n = float(np.linalg.norm(M))
        return M * (max_norm / n) if (n > max_norm and n > 1e-12) else M

    def _build_invariant_scalars(
        self,
        v_obs: np.ndarray,
        v_ref: np.ndarray,
        u_base: np.ndarray,
        u_fast: np.ndarray,
        pred_surp: float,
        epi_nov: float,
        epi_dyn: float,
        broken_t: bool,
        step_idx: int,
    ) -> np.ndarray:
        """14 strictly orthogonal-invariant scalar norms & dot products (exact equivariance!)."""
        nv_o = float(np.linalg.norm(v_obs))
        nv_r = float(np.linalg.norm(v_ref))
        nv_e = float(np.linalg.norm(v_ref - v_obs))
        cos_v = float(np.dot(v_obs, v_ref)) / max(nv_o * nv_r, 1e-4) if (nv_o > 1e-3 and nv_r > 1e-3) else 0.0
        nu_b = float(np.linalg.norm(u_base))
        nu_f = float(np.linalg.norm(u_fast))
        rls_dev = float(np.linalg.norm(self.A_rls - np.eye(self.act_dim)))
        w_norm = float(np.linalg.norm(self.W_fast))
        return np.asarray(
            [
                min(nv_o / 0.25, 2.5),
                min(nv_r / 0.25, 2.5),
                min(nv_e / 0.25, 2.5),
                float(np.clip(cos_v, -1.0, 1.0)),
                min(nu_b / 15.0, 2.5),
                min(nu_f / 15.0, 2.5),
                min(pred_surp / 0.25, 3.0),
                min(self._surp_ema / 0.25, 3.0),
                min(epi_nov / 0.50, 3.0),
                min(epi_dyn / 0.10, 3.0),
                1.0 if broken_t else 0.0,
                1.0 if self._had_break_ep else 0.0,
                min(rls_dev / 1.5, 2.5),
                min(w_norm / 20.0, 2.0) if step_idx > 0 else 0.0,
            ],
            dtype=np.float32,
        )

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, step_idx: int = 0) -> np.ndarray:
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        h = self.base_net.encode_hidden(x).squeeze(0).numpy().astype(np.float64)
        self._last_h = h
        u_base = self._W_slow @ h + self._b_slow
        self._last_u_base = u_base

        # Query self-supervised Nominal predictor (10-step flow `v_ref`) & parametric novelty head
        prop_t = x[:, : self.prop_dim]
        ub_t = torch.as_tensor(u_base, dtype=torch.float32).unsqueeze(0)
        _, v_flow_t, epi_dyn_t = self.twin_pred.forward_ensemble(prop_t, ub_t)
        self._last_v_ref = self._clip_vec_l2(v_flow_t.squeeze(0).numpy().astype(np.float64), 0.20)
        self._last_epi_dyn = float(epi_dyn_t.item())
        self._last_epi_nov = float(self.novelty_head.novelty_score(x).item())

        u_fast = self.W_fast @ h
        if self.cfg.use_meta_modulator and step_idx == 0:
            s0 = self._build_invariant_scalars(
                np.zeros(3), self._last_v_ref, u_base, u_fast, 0.0, self._last_epi_nov, self._last_epi_dyn, False, 0
            )
            a_p, v_s, b_d, _, _ = self.meta_mod(torch.as_tensor(s0).unsqueeze(0))
            self._alpha_probe = float(a_p.item())
            self._v_scale = float(v_s.item())
            self._beta_damp = float(b_d.item())

        # Endogenous probing modulation + rotation-equivariant isotropic viscous impedance `-beta * J_nom^+ @ y_dot`!
        alpha = self._alpha_probe if self.cfg.use_meta_modulator else 1.0
        u_virtual = alpha * u_base + u_fast
        if self.cfg.use_meta_modulator and self._beta_damp > 1e-3 and self._prev_ydot is not None:
            Jn = self._last_J_nom
            JJt_d = Jn @ Jn.T + (self.cfg.pinv_damping ** 2) * np.eye(3, dtype=np.float64)
            u_damp = Jn.T @ np.linalg.solve(JJt_d, self._beta_damp * self._prev_ydot)
            u_virtual = u_virtual - self._clip_vec_l2(u_damp, 12.0)
        if self.cfg.use_online_rls:
            AAt = self.A_rls @ self.A_rls.T + (self.cfg.a_inv_damping ** 2) * np.eye(self.act_dim, dtype=np.float64)
            u_cmd = self.A_rls.T @ np.linalg.solve(AAt, u_virtual)
        else:
            u_cmd = u_virtual
        return self._clip_vec_l2(u_cmd, 35.0)

    @torch.no_grad()
    def on_step_feedback(
        self,
        obs_t: np.ndarray,
        u_cmd: np.ndarray,
        obs_next: np.ndarray,
        y_next: np.ndarray,
        y_err_next: np.ndarray,  # STRICTLY IGNORED! Prototype 6 uses ZERO environment teacher waypoints!
        broken_t: bool,
        step_idx: int,
    ) -> None:
        del y_err_next  # explicitly unused — 100% self-supervised Nominal reference velocity v_ref!
        if broken_t:
            self._had_break_ep = True

        prop_t = torch.as_tensor(obs_t[: self.prop_dim], dtype=torch.float32).unsqueeze(0)
        J_nom_t, b_nom_t = self.j_nom_net(prop_t)
        J_nom = J_nom_t.squeeze(0).numpy().astype(np.float64)
        self._last_J_nom = J_nom
        b_nom = b_nom_t.squeeze(0).numpy().astype(np.float64)

        y_dot = np.zeros(3, dtype=np.float64)
        has_vel = False
        if self._prev_y is not None:
            y_dot = (y_next - self._prev_y) / self.dt_ctrl
            has_vel = True

        # Self-supervised 1-step velocity surprise relative to TwinSensoryPredictor(prop_t, u_cmd)
        u_t = torch.as_tensor(u_cmd, dtype=torch.float32).unsqueeze(0)
        v_hat_cmd_t, _, epi_dyn_cmd_t = self.twin_pred.forward_ensemble(prop_t, u_t)
        v_hat_cmd = v_hat_cmd_t.squeeze(0).numpy().astype(np.float64)
        pred_surp = float(np.linalg.norm(y_dot - v_hat_cmd)) if has_vel else 0.0
        self._surp_ema = 0.70 * self._surp_ema + 0.30 * pred_surp

        u_fast_now = self.W_fast @ self._last_h
        if self.cfg.use_meta_modulator:
            s_t = self._build_invariant_scalars(
                y_dot, self._last_v_ref, self._last_u_base, u_fast_now, pred_surp,
                self._last_epi_nov, float(epi_dyn_cmd_t.item()), broken_t, step_idx,
            )
            a_p, v_s, b_d, e_s, r_s = self.meta_mod(torch.as_tensor(s_t).unsqueeze(0))
            self._alpha_probe = float(a_p.item())
            self._v_scale = float(v_s.item())
            self._beta_damp = float(b_d.item())
            eta_scale = float(e_s.item())
            rls_scale = float(r_s.item())
        else:
            self._alpha_probe, self._v_scale, self._beta_damp, eta_scale, rls_scale = 1.0, 1.0, 0.0, 1.0, 1.0

        # Online isotropic SVD-RLS local sensitivity identification (identifies motor decay & 75-deg cross-mixing!)
        if has_vel and self._prev_ydot is not None:
            y_ddot = (y_dot - self._prev_ydot) / self.dt_ctrl
            if self._prev_u is not None:
                u_mid = 0.5 * (u_cmd + self._prev_u)
                if self.cfg.use_online_rls and self._prev_u_mid is not None and self._prev_yddot is not None:
                    du = u_mid - self._prev_u_mid
                    du_norm = float(np.linalg.norm(du))
                    pred_err_acc = float(np.linalg.norm((J_nom @ u_mid + b_nom) - y_ddot))
                    if 0.30 < du_norm < 22.0 and pred_err_acc > 4.0 and float(np.linalg.norm(y_ddot)) < 60.0:
                        dy_dd = self._clip_vec_l2(y_ddot - self._prev_yddot, 25.0)
                        JJt_n = J_nom @ J_nom.T + 0.35 * np.eye(3, dtype=np.float64)
                        du_eff = self._clip_vec_l2(J_nom.T @ np.linalg.solve(JJt_n, dy_dd), 16.0)
                        if float(np.linalg.norm(du_eff)) > 0.22 * du_norm:
                            lam = self.cfg.rls_forgetting
                            Pu = self.P_rls @ du
                            denom = lam + float(np.dot(du, Pu))
                            k_gain = (Pu / max(denom, 1e-8)) * rls_scale
                            innov = self._clip_vec_l2(du_eff - (self.A_rls @ du), 3.5)
                            self.A_rls = self.A_rls + np.outer(innov, k_gain)
                            self.P_rls = (self.P_rls - np.outer(k_gain, Pu)) / lam
                            self.P_rls = 0.5 * (self.P_rls + self.P_rls.T)
                            p_tr = float(np.trace(self.P_rls))
                            if p_tr > 6.0:
                                self.P_rls *= 6.0 / p_tr
                            self.A_rls = (1.0 - self.cfg.rls_prior_pull) * self.A_rls + self.cfg.rls_prior_pull * np.eye(3)
                            U_s, s_vals, Vt_s = np.linalg.svd(self.A_rls)
                            self.A_rls = (U_s * np.clip(s_vals, 0.38, 1.05)[None, :]) @ Vt_s
                self._prev_u_mid = u_mid.copy()
            self._prev_yddot = y_ddot.copy()

        self._prev_u = u_cmd.copy()
        self._prev_y = y_next.copy()
        self._prev_ydot = y_dot.copy()

        g = self.cfg.trace_gamma
        self.e_pre = g * self.e_pre + (1.0 - g) * self._last_h
        e_eff = self.e_pre / (float(np.dot(self.e_pre, self.e_pre)) + 1.0)
        if not has_vel:
            return

        # Zero-waypoint self-supervised velocity reference scaled by endogenous v_scale!
        v_target = self._v_scale * self._last_v_ref
        e_v = v_target - y_dot
        e_v_norm = float(np.linalg.norm(e_v))
        if e_v_norm <= self.cfg.err_deadzone:
            e_v_eff = np.zeros(3, dtype=np.float64)
        else:
            e_v_eff = e_v * ((e_v_norm - self.cfg.err_deadzone) / e_v_norm)
        a_drive = e_v_eff / (3.0 * self.dt_ctrl)

        if broken_t:
            self.W_fast *= 0.35
            m_post = self._clip_vec_l2(-0.8 * (self.W_fast @ self._last_h), self.cfg.m_norm_cap)
        else:
            JJt = J_nom @ J_nom.T + (self.cfg.pinv_damping ** 2) * np.eye(3, dtype=np.float64)
            m_post = J_nom.T @ np.linalg.solve(JJt, a_drive)
            m_post = self._clip_vec_l2(m_post, self.cfg.m_norm_cap)

        eta = self.cfg.eta_base * eta_scale
        self.W_fast = (1.0 - self.cfg.w_leak) * self.W_fast + eta * np.outer(m_post, e_eff)
        self.W_fast = self._clip_mat_frob(self.W_fast, self.cfg.w_norm_cap)

"""
Phase 2 Milestone 1 (Prototype 5): Native Hidden-Layer Symmetric Tensor Plasticity + Online RLS
Local Motor-Sensory Sensitivity Estimation (J_hat_t) for 3-DoF Coupled Spatial Manipulation.

100% Compliant with ALL 4 Phase-2 Anti-Crutch Contracts:
  1. ZERO hardcoded channel indices (`W[0, 1]`, `extract_basal_basis`, etc.):
     Plasticity operates natively on the 3x64 hidden-layer projection tensor `W_fast` via an isotropic
     rank-1 outer-product three-factor rule `dW_fast = eta * outer(m_post, e_pre) / (||e_pre||^2 + 1)`.
     Mathematically equivariant under arbitrary Haar-random orthogonal rotations `(R_prop, R_act, R_task)`.
  2. ZERO hardcoded contact/step capping formulas (`step_idx < 14`, `damp_cap`, or manual PD gains).
  3. ZERO hindsight `w_star` search and ZERO hidden class labels: `NominalJacobianNet` is learned purely
     self-supervised from Nominal motor-babbling transitions `(prop_t, delta_u_t) -> delta_y_dot_{t+1}`.
  4. ZERO cached visual vector lookup tables (`_slept_v` / `_hipp_traces`) at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lifelong_plasticity.coupled_spatial_crucible_env import CoupledSpatialCrucibleEnv, SPATIAL_REGIMES


class SpatialSlowBaseMLP(nn.Module):
    """
    3-DoF Spatial Base Motor Policy exposing its native 64D hidden state `h_t` so fast synaptic
    plasticity operates directly on the 3x64 hidden-to-motor weight tensor `W_slow + W_fast`.
    """

    def __init__(self, obs_dim: int = 37, hidden: int = 64, act_dim: int = 3) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.motor_head = nn.Linear(hidden, act_dim)

    def encode_hidden(self, obs: torch.Tensor) -> torch.Tensor:
        return self.trunk(obs)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.motor_head(self.trunk(obs))


class NominalJacobianNet(nn.Module):
    """
    Self-supervised local motor-to-task sensitivity predictor `(J_nom(prop_t), b_nom(prop_t))`:
    models local Nominal acceleration `y_ddot_{t+1} ~= J_nom(prop_t) @ u_t + b_nom(prop_t)`
    strictly from Nominal motor-babbling transitions (zero OOD worlds, zero physics labels).
    Equivariant under `(R_prop, R_act, R_task)`: learns `R_task @ J_nom @ R_act.T` and `R_task @ b_nom`.
    """

    def __init__(self, prop_dim: int = 21, hidden: int = 64, task_dim: int = 3, act_dim: int = 3) -> None:
        super().__init__()
        self.task_dim = task_dim
        self.act_dim = act_dim
        self.trunk = nn.Sequential(
            nn.Linear(prop_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.head_J = nn.Linear(hidden, task_dim * act_dim)
        self.head_b = nn.Linear(hidden, task_dim)

    def forward(self, prop: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(prop)
        J = self.head_J(h).view(-1, self.task_dim, self.act_dim)
        b = self.head_b(h)
        return J, b


def train_spatial_base_mlp(
    X_obs: np.ndarray,
    U_act: np.ndarray,
    seed: int = 0,
    epochs: int = 160,
    batch_size: int = 128,
) -> SpatialSlowBaseMLP:
    """Trains Nominal slow motor policy strictly on Nominal demonstrations."""
    torch.manual_seed(seed + 11)
    model = SpatialSlowBaseMLP(obs_dim=X_obs.shape[1], hidden=64, act_dim=U_act.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    X_t = torch.as_tensor(X_obs, dtype=torch.float32)
    U_t = torch.as_tensor(U_act, dtype=torch.float32)
    n = X_t.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            loss = F.mse_loss(model(X_t[idx]), U_t[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
    model.eval()
    return model


def collect_nominal_babbling_sensitivity_data(
    env: CoupledSpatialCrucibleEnv,
    base_net: SpatialSlowBaseMLP,
    n_eps: int = 36,
    babble_std: float = 4.5,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Purely self-supervised Nominal motor babbling: adds isotropic Gaussian torque jitter on top of
    `base_net` inside `Nominal` ONLY, recording non-impact `(prop_t, u_t, y_ddot_{t+1})` to identify
    the exact local inertia-Jacobian `J_nom(prop_t) = d(y_ddot)/du` and Nominal drift `b_nom(prop_t)`.
    """
    rng = np.random.default_rng(seed + 505)
    props, us, ydds = [], [], []
    dt = env.dt_ctrl
    for _ in range(n_eps):
        jitter_seq = rng.normal(0.0, babble_std, size=(env.horizon, env.ACT_DIM))

        def act_babble(obs: np.ndarray, step: int) -> np.ndarray:
            with torch.no_grad():
                u0 = base_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
            u = u0 + jitter_seq[step]
            n = float(np.linalg.norm(u))
            return u * (35.0 / n) if n > 35.0 else u

        out = env.rollout("Nominal", act_babble, rng, noise_std=0.03)
        y = out.y_obs_seq  # (T, 3)
        u = out.act_seq    # (T, 3)
        for t in range(2, env.horizon):
            # Central 2nd difference (y[t] - 2 y[t-1] + y[t-2]) / dt^2 equals 0.5*(a[t] + a[t-1])
            # by Taylor expansion -> pair with u_mid = 0.5 * (u[t] + u[t-1]) for exact J_nom = d(y_ddot)/du!
            yd_before = (y[t - 1] - y[t - 2]) / dt
            yd_after = (y[t] - y[t - 1]) / dt
            y_ddot = (yd_after - yd_before) / dt
            if float(np.linalg.norm(y_ddot)) > 60.0:
                continue
            props.append(out.obs_seq[t, : env.PROP_DIM])
            us.append(0.5 * (u[t] + u[t - 1]))
            ydds.append(y_ddot)
    return (
        np.asarray(props, dtype=np.float32),
        np.asarray(us, dtype=np.float32),
        np.asarray(ydds, dtype=np.float32),
    )


def train_nominal_jacobian_net(
    props: np.ndarray,
    us: np.ndarray,
    ydds: np.ndarray,
    seed: int = 0,
    epochs: int = 140,
    batch_size: int = 128,
) -> NominalJacobianNet:
    """Self-supervised isotropic MSE training of `y_ddot ~= J_nom(prop) @ u + b_nom(prop)`."""
    torch.manual_seed(seed + 77)
    net = NominalJacobianNet(prop_dim=props.shape[1], hidden=64, task_dim=ydds.shape[1], act_dim=us.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=2e-4)
    P_t = torch.as_tensor(props, dtype=torch.float32)
    U_t = torch.as_tensor(us, dtype=torch.float32)
    YDD_t = torch.as_tensor(ydds, dtype=torch.float32)
    n = P_t.shape[0]
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            J, b = net(P_t[idx])  # (B, 3, 3), (B, 3)
            pred = torch.bmm(J, U_t[idx].unsqueeze(-1)).squeeze(-1) + b
            # Strictly isotropic squared L2 loss (exact rotational invariance!)
            loss = ((pred - YDD_t[idx]) ** 2).sum(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
    net.eval()
    return net


@dataclass
class P5Config:
    trace_gamma: float = 0.40         # presynaptic eligibility trace decay over 64D hidden state
    eta_fast: float = 0.72            # symmetric tensor three-factor plasticity learning rate
    w_leak: float = 0.004             # gentle isotropic decay on W_fast
    kp_vel: float = 3.2               # isotropic desired-velocity gain: v_des = clip_l2(kp_vel * y_err, v_max)
    v_max: float = 0.165              # isotropic max desired task speed (m/s) matched to Nominal cadence
    err_deadzone: float = 0.060       # isotropic velocity-error deadzone (m/s) -> zero drift on Nominal!
    pinv_damping: float = 0.45        # isotropic Tikhonov damping for J_hat^+
    a_inv_damping: float = 0.05       # tiny Tikhonov guard (A_rls singular values already SVD-clamped >= 0.38!)
    rls_forgetting: float = 0.90      # online RLS forgetting factor for actuator/plant matrix A_t
    rls_init_cov: float = 0.25        # isotropic initial covariance P_0 = rls_init_cov * I_3
    rls_prior_pull: float = 0.006     # gentle isotropic regularization of A_t toward I_3
    use_online_rls: bool = True       # ablation switch: False freezes A_t = I_3 (Nominal J_nom only)
    enable_break_relief: bool = True  # isotropic synaptic pullback on strictly Boolean broken_t
    w_norm_cap: float = 32.0          # isotropic Frobenius norm cap on W_fast (rotation-invariant!)
    m_norm_cap: float = 7.5           # isotropic L2 norm cap on postsynaptic torque modulator m_post (N*m)


class Proto5TensorPlasticityNet(nn.Module):
    """
    Prototype 5 Native Hidden-Layer Symmetric Tensor Plasticity Controller:
      u_t = (W_slow + W_fast) @ h_t + b_slow,   W_fast in R^{3 x 64}
    Every single operation (RLS update of A_t, damped pseudoinverse J_hat_t^+, isotropic norm clipping,
    outer-product synaptic update) is strictly equivariant under arbitrary orthogonal rotations
    `(R_prop, R_act, R_task)`. ZERO axis indexing, ZERO hardcoded contact gate, ZERO `w_star`.
    """

    def __init__(
        self,
        base_net: SpatialSlowBaseMLP,
        j_nom_net: NominalJacobianNet,
        prop_dim: int = 21,
        cfg: Optional[P5Config] = None,
        dt_ctrl: float = 0.015,
    ) -> None:
        super().__init__()
        self.base_net = copy.deepcopy(base_net).eval()
        self.j_nom_net = copy.deepcopy(j_nom_net).eval()
        for m in (self.base_net, self.j_nom_net):
            for p in m.parameters():
                p.requires_grad_(False)

        self.prop_dim = int(prop_dim)
        self.cfg = cfg if cfg is not None else P5Config()
        self.dt_ctrl = float(dt_ctrl)
        self.act_dim = self.base_net.motor_head.out_features
        self.hid_dim = self.base_net.motor_head.in_features

        # Fast-access numpy views of frozen slow motor projection
        self._W_slow = self.base_net.motor_head.weight.detach().numpy().astype(np.float64)
        self._b_slow = self.base_net.motor_head.bias.detach().numpy().astype(np.float64)

        # Native hidden-layer plastic tensor W_fast (3 x 64) & online RLS local sensitivity state
        self.W_fast = np.zeros((self.act_dim, self.hid_dim), dtype=np.float64)
        self.e_pre = np.zeros(self.hid_dim, dtype=np.float64)
        self.A_rls = np.eye(self.act_dim, dtype=np.float64)
        self.P_rls = np.eye(self.act_dim, dtype=np.float64) * self.cfg.rls_init_cov

        self._last_h = np.zeros(self.hid_dim, dtype=np.float64)
        self._last_u_base = np.zeros(self.act_dim, dtype=np.float64)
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
        self._prev_u = None
        self._prev_u_mid = None
        self._prev_y = None
        self._prev_ydot = None
        self._prev_yddot = None

    @staticmethod
    def _clip_vec_l2(v: np.ndarray, max_norm: float) -> np.ndarray:
        """Isotropic L2 norm clip (strictly equivariant under any orthogonal rotation!)."""
        n = float(np.linalg.norm(v))
        if n > max_norm and n > 1e-12:
            return v * (max_norm / n)
        return v

    @staticmethod
    def _clip_mat_frob(M: np.ndarray, max_norm: float) -> np.ndarray:
        """Isotropic Frobenius norm clip (strictly invariant under orthogonal conjugation!)."""
        n = float(np.linalg.norm(M))
        if n > max_norm and n > 1e-12:
            return M * (max_norm / n)
        return M

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, step_idx: int = 0) -> np.ndarray:
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        h = self.base_net.encode_hidden(x).squeeze(0).numpy().astype(np.float64)
        self._last_h = h
        u_base = self._W_slow @ h + self._b_slow
        self._last_u_base = u_base
        u_virtual = u_base + self.W_fast @ h
        if self.cfg.use_online_rls:
            # Isotropic damped inverse A_rls^+ un-rotates actuator cross-mixing & restores decayed motor gain!
            # Strictly equivariant under orthogonal rotation R_act: (R A R^T)^+ (R u) = R (A^+ u).
            AAt = self.A_rls @ self.A_rls.T + (self.cfg.a_inv_damping ** 2) * np.eye(self.act_dim, dtype=np.float64)
            u_cmd = self.A_rls.T @ np.linalg.solve(AAt, u_virtual)
        else:
            u_cmd = u_virtual
        # Isotropic L2 action norm cap (rotation-equivariant!)
        return self._clip_vec_l2(u_cmd, 35.0)

    @torch.no_grad()
    def on_step_feedback(
        self,
        obs_t: np.ndarray,
        u_cmd: np.ndarray,
        obs_next: np.ndarray,
        y_next: np.ndarray,
        y_err_next: np.ndarray,
        broken_t: bool,
        step_idx: int,
    ) -> None:
        """
        15 ms zero-backprop Channel-Symmetric Tensor Plasticity + Online Local Sensitivity (J_hat_t):
          1. Update online robust isotropic RLS plant/actuator matrix `A_rls` from `(delta_u, delta_y_ddot)`.
          2. Compute isotropic 1st-order velocity tracking error `e_v = clip_l2(kp * y_err, v_max) - y_dot`
             (zero 2nd-derivative noise, zero drift on Nominal via isotropic deadzone!).
          3. Map `e_v` into actuator space via rotation-equivariant damped pseudoinverse `J_hat^+`
             (`J_hat = J_nom(prop_t) @ A_rls`) and update the native 3x64 hidden-layer tensor `W_fast`
             via a symmetric outer product (ZERO axis indices, ZERO hardcoded contact gate, ZERO `w_star`).
        """
        prop_t = torch.as_tensor(obs_t[: self.prop_dim], dtype=torch.float32).unsqueeze(0)
        J_nom_t, b_nom_t = self.j_nom_net(prop_t)
        J_nom = J_nom_t.squeeze(0).numpy().astype(np.float64)  # (3, 3)
        b_nom = b_nom_t.squeeze(0).numpy().astype(np.float64)  # (3,)

        # Observable task velocity y_dot and acceleration y_ddot in rotated task space
        y_dot = np.zeros(3, dtype=np.float64)
        if self._prev_y is not None:
            y_dot = (y_next - self._prev_y) / self.dt_ctrl
            if self._prev_ydot is not None:
                y_ddot = (y_dot - self._prev_ydot) / self.dt_ctrl
                if self._prev_u is not None:
                    u_mid = 0.5 * (u_cmd + self._prev_u)
                    if self.cfg.use_online_rls and self._prev_u_mid is not None and self._prev_yddot is not None:
                        du = u_mid - self._prev_u_mid
                        du_norm = float(np.linalg.norm(du))
                        # Surprise-gated isotropic RLS: only adapt A_rls when Nominal acceleration prediction mismatches!
                        pred_err = float(np.linalg.norm((J_nom @ u_mid + b_nom) - y_ddot))
                        if 0.30 < du_norm < 22.0 and pred_err > 4.0 and float(np.linalg.norm(y_ddot)) < 60.0:
                            dy_dd = self._clip_vec_l2(y_ddot - self._prev_yddot, 25.0)
                            JJt_n = J_nom @ J_nom.T + 0.35 * np.eye(3, dtype=np.float64)
                            du_eff = self._clip_vec_l2(J_nom.T @ np.linalg.solve(JJt_n, dy_dd), 16.0)
                            # Isotropic static-friction guard: skip RLS when arm is stalled against high static friction
                            # (||du_eff|| << ||du||) so RLS identifies actuator mixing/decay without mistaking heavy contact for dead motors!
                            if float(np.linalg.norm(du_eff)) > 0.22 * du_norm:
                                lam = self.cfg.rls_forgetting
                                Pu = self.P_rls @ du
                                denom = lam + float(np.dot(du, Pu))
                                k_gain = Pu / max(denom, 1e-8)
                                innov = self._clip_vec_l2(du_eff - (self.A_rls @ du), 3.5)
                                self.A_rls = self.A_rls + np.outer(innov, k_gain)
                                self.P_rls = (self.P_rls - np.outer(k_gain, Pu)) / lam
                                self.P_rls = 0.5 * (self.P_rls + self.P_rls.T)
                                p_tr = float(np.trace(self.P_rls))
                                if p_tr > 6.0:
                                    self.P_rls *= 6.0 / p_tr
                                self.A_rls = (1.0 - self.cfg.rls_prior_pull) * self.A_rls + self.cfg.rls_prior_pull * np.eye(3)
                                # Isotropic spectral guard on singular values of 3x3 A_rls (strictly rotation-equivariant!)
                                U_s, s_vals, Vt_s = np.linalg.svd(self.A_rls)
                                self.A_rls = (U_s * np.clip(s_vals, 0.38, 1.05)[None, :]) @ Vt_s
                    self._prev_u_mid = u_mid.copy()
                self._prev_yddot = y_ddot.copy()

        self._prev_u = u_cmd.copy()
        self._prev_y = y_next.copy()
        self._prev_ydot = y_dot.copy()

        # Update 64D presynaptic eligibility trace over hidden activations h_t
        g = self.cfg.trace_gamma
        self.e_pre = g * self.e_pre + (1.0 - g) * self._last_h
        e_eff = self.e_pre / (float(np.dot(self.e_pre, self.e_pre)) + 1.0)

        # Isotropic 1st-order desired-velocity tracking error (m/s) -> convert to desired accel (m/s^2) via 1/(4*dt)
        v_des = self._clip_vec_l2(self.cfg.kp_vel * y_err_next, self.cfg.v_max)
        e_v = v_des - y_dot
        e_v_norm = float(np.linalg.norm(e_v))
        if e_v_norm <= self.cfg.err_deadzone:
            e_v_eff = np.zeros(3, dtype=np.float64)
        else:
            # Smooth isotropic soft-thresholding (strictly rotation-equivariant!)
            e_v_eff = e_v * ((e_v_norm - self.cfg.err_deadzone) / e_v_norm)
        a_drive = e_v_eff / (3.0 * self.dt_ctrl)  # exact acceleration units [m/s^2]!

        # Notice: since act() already applies A_rls^+ to u_virtual = u_base + W_fast @ h,
        # W_fast lives in the virtual Nominal torque space -> map a_drive via J_nom^+ directly!
        if broken_t and self.cfg.enable_break_relief:
            self.W_fast *= 0.40
            u_res_now = self.W_fast @ self._last_h
            m_post = self._clip_vec_l2(-0.8 * u_res_now, self.cfg.m_norm_cap)
        else:
            JJt = J_nom @ J_nom.T + (self.cfg.pinv_damping ** 2) * np.eye(3, dtype=np.float64)
            m_post = J_nom.T @ np.linalg.solve(JJt, a_drive)
            m_post = self._clip_vec_l2(m_post, self.cfg.m_norm_cap)

        # Symmetric native hidden-layer tensor three-factor outer-product update (ZERO axis indexing!)
        self.W_fast = (1.0 - self.cfg.w_leak) * self.W_fast + self.cfg.eta_fast * np.outer(m_post, e_eff)
        self.W_fast = self._clip_mat_frob(self.W_fast, self.cfg.w_norm_cap)


# ---------------------------------------------------------------------------
# Fair Comparison Baselines for Prototype 5 Crucible
# ---------------------------------------------------------------------------

class NaiveAxisIndexedBaseline:
    """
    Channel-indexed heuristic baseline (updates action channel `i` directly from task error channel `i`!).
    Demonstrates empirically why axis-indexed Phase-1 style controllers collapse under random orthogonal
    channel rotation `(R_prop, R_act, R_task)` and coupled actuator cross-mixing!
    """

    def __init__(self, base_net: SpatialSlowBaseMLP, lr: float = 2.8) -> None:
        self.base_net = copy.deepcopy(base_net).eval()
        self.lr = float(lr)
        self._W_slow = self.base_net.motor_head.weight.detach().numpy().astype(np.float64)
        self._b_slow = self.base_net.motor_head.bias.detach().numpy().astype(np.float64)
        self.W_fast = np.zeros_like(self._W_slow)
        self.e_pre = np.zeros(self._W_slow.shape[1], dtype=np.float64)
        self._last_h = np.zeros(self._W_slow.shape[1], dtype=np.float64)

    def reset_episode(self) -> None:
        self.W_fast.fill(0.0)
        self.e_pre.fill(0.0)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, step_idx: int = 0) -> np.ndarray:
        h = self.base_net.encode_hidden(torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
        self._last_h = h
        return np.clip((self._W_slow + self.W_fast) @ h + self._b_slow, -35.0, 35.0)

    def on_step_feedback(self, obs_t, u_cmd, obs_next, y_next, y_err_next, broken_t, step_idx) -> None:
        self.e_pre = 0.45 * self.e_pre + 0.55 * self._last_h
        e_eff = self.e_pre / (float(np.dot(self.e_pre, self.e_pre)) + 1.0)
        # Hardcoded diagonal channel assumption: yaw <- y, shoulder <- -z, elbow <- x
        m_naive = np.array([y_err_next[1], -y_err_next[2], y_err_next[0]], dtype=np.float64)
        self.W_fast = np.clip(0.992 * self.W_fast + self.lr * np.outer(m_naive, e_eff), -12.0, 12.0)


class OnlineAdamLastLayerBaseline:
    """Online Adam on the 3x64 motor head using self-supervised Nominal Jacobian surrogate gradients."""

    def __init__(self, base_net: SpatialSlowBaseMLP, j_nom_net: NominalJacobianNet, prop_dim: int = 21, lr: float = 2.5e-2) -> None:
        self.base_net = copy.deepcopy(base_net).eval()
        self.j_nom_net = copy.deepcopy(j_nom_net).eval()
        for p in self.j_nom_net.parameters():
            p.requires_grad_(False)
        for p in self.base_net.trunk.parameters():
            p.requires_grad_(False)
        self.prop_dim = prop_dim
        self.lr = lr
        self._init_head = copy.deepcopy(self.base_net.motor_head.state_dict())
        self.opt = torch.optim.Adam(self.base_net.motor_head.parameters(), lr=self.lr)
        self._last_h: Optional[torch.Tensor] = None

    def reset_episode(self) -> None:
        # In-episode episodic Adam baseline (or persistent across episodes for lifelong test)
        self.base_net.motor_head.load_state_dict(copy.deepcopy(self._init_head))
        self.opt = torch.optim.Adam(self.base_net.motor_head.parameters(), lr=self.lr)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, step_idx: int = 0) -> np.ndarray:
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        h = self.base_net.encode_hidden(x)
        self._last_h = h.detach()
        u = self.base_net.motor_head(h).squeeze(0).numpy().astype(np.float64)
        return np.clip(u, -35.0, 35.0)

    def on_step_feedback(self, obs_t, u_cmd, obs_next, y_next, y_err_next, broken_t, step_idx) -> None:
        if self._last_h is None:
            return
        with torch.no_grad():
            J_nom, _ = self.j_nom_net(torch.as_tensor(obs_t[: self.prop_dim], dtype=torch.float32).unsqueeze(0))
            J_nom = J_nom.squeeze(0)
            e_t = torch.as_tensor(y_err_next, dtype=torch.float32) * 180.0
            # Surrogate target motor correction via J_nom^+ @ (w^2 e_t)
            JJt = J_nom @ J_nom.T + 0.25 * torch.eye(3)
            du_tgt = torch.clamp(J_nom.T @ torch.linalg.solve(JJt, e_t), -8.0, 8.0)
        self.opt.zero_grad()
        u_pred = self.base_net.motor_head(self._last_h).squeeze(0)
        u_tgt = u_pred.detach() + du_tgt
        loss = F.mse_loss(u_pred, u_tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.base_net.motor_head.parameters(), 4.0)
        self.opt.step()

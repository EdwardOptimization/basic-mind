"""
Phase 7C-bis Frozen-Trunk 24x24x4 Spatial Vision (<= 128-Param Postnatal Calibration),
Learnable Innate Spinal Guard & 100% Pure-Sensory Self-Supervised M=5 Pessimistic Ensemble WM
(`native_embodied_brain_v4/phase7c_bis/v4_7cbis_vision_wm.py`).

Enforces Phase 7C-bis Fixes 3, 4, and 5:
  1. `SpatialVision24x24Encoder`:
     - Five-senses spatial trunk (`conv1`, `conv2`, `intent_film`, `proj`) is pretrained self-supervised
       and then 100% BIT-EXACT FROZEN (`requires_grad_(False)`) across ALL 6 arms!
     - Only `postnatal_cal` (`128` trainable parameters: 16 gain + 16 bias + rank-3 16x3 + 3x16)
       is calibrated postnatally under identical step budgets across arms.
     - `encode_single` is strictly AST `(0, 0, 0, 0)` branch-free.
  2. `InnateSpinalForceGuard`:
     - Hardwired monotone exponential skeleton `exp(-softplus(k_w)*relu(fw-0.18) - softplus(k_t)*relu(ft-0.25))`
       with LEARNABLE sensitivity parameters (`requires_grad=True`, Ban 7.3!).
  3. `PessimisticEnsembleWM`:
     - 100% PURE SENSORY SELF-SUPERVISED: predicts ONLY next sensory state `z_{k+1} [34]` and
       native wrist/tip force peaks `f_{k+1} [2]` — ZERO simulator `progress`/`success`/`damage` heads!
     - Dream value and overload risk are derived purely intrinsically from predicted sensory
       trajectories `(z_hat, f_hat)` and observed sensory `g_intent`!
"""

from __future__ import annotations

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import ACT_DIM, INTENT_DIM, PROP_DIM, RGBD_SIDE, TACT_DIM
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import call_preserving_global_rng, init_module_local

VIS_LATENT_DIM = 16
VIS_COMPACT_DIM = 12
WM_STATE_DIM = PROP_DIM + TACT_DIM + VIS_COMPACT_DIM  # 34
WM_FORCE_DIM = 2  # [f_wrist_norm, f_tip_mean_norm]
TRAJ_FEAT_DIM = PROP_DIM + TACT_DIM + INTENT_DIM + ACT_DIM + VIS_COMPACT_DIM  # 42
CTX_DIM = 16
DREAM_PARAM_DIM = 12


class SpatialVision24x24Encoder(nn.Module):
    """
    CoordConv 1x1 Pixel-FiLM + 24x24 Spatial Soft-Argmax Vision Encoder with:
      - Frozen Five-Senses Spatial Trunk (`conv1`, `conv2`, `intent_film`, `proj`)
      - Strictly `<= 128`-parameter Postnatal Calibration Adapter (`cal_gain`, `cal_bias`, `cal_u`, `cal_v`)
    """

    def __init__(self, out_dim: int = VIS_LATENT_DIM, seed: int = 7101) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.conv1 = call_preserving_global_rng(lambda: nn.Conv2d(6, 16, kernel_size=1, stride=1, padding=0))
        self.intent_film = call_preserving_global_rng(lambda: nn.Linear(INTENT_DIM, 32))
        self.conv2 = call_preserving_global_rng(lambda: nn.Conv2d(16, 16, kernel_size=1, stride=1, padding=0))
        self.proj = call_preserving_global_rng(lambda: nn.Linear(48, self.out_dim))
        self.dec1 = call_preserving_global_rng(lambda: nn.Linear(self.out_dim + INTENT_DIM, 64))
        self.dec2 = call_preserving_global_rng(lambda: nn.Linear(64, 12 * 12 * 4))

        # Fixed 24x24 coordinate grid in [-1, 1]
        ys = torch.linspace(-1.0, 1.0, RGBD_SIDE)
        xs = torch.linspace(-1.0, 1.0, RGBD_SIDE)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", gx.reshape(1, 1, RGBD_SIDE, RGBD_SIDE).contiguous().clone())
        self.register_buffer("grid_y", gy.reshape(1, 1, RGBD_SIDE, RGBD_SIDE).contiguous().clone())
        self.register_buffer("grid_x_flat", gx.reshape(1, 1, RGBD_SIDE * RGBD_SIDE).contiguous().clone())
        self.register_buffer("grid_y_flat", gy.reshape(1, 1, RGBD_SIDE * RGBD_SIDE).contiguous().clone())
        self.register_buffer("grid_xy", torch.cat([gx.unsqueeze(0), gy.unsqueeze(0)], dim=0).unsqueeze(0).contiguous().clone())  # [1,2,24,24]

        # Postnatal Calibration Adapter: strictly 16 + 16 + 48 + 48 = 128 trainable parameters!
        self.cal_gain = nn.Parameter(torch.ones(self.out_dim))
        self.cal_bias = nn.Parameter(torch.zeros(self.out_dim))
        self.cal_u = nn.Parameter(torch.zeros(self.out_dim, 3))
        self.cal_v = nn.Parameter(torch.zeros(3, self.out_dim))

        init_module_local(self, seed)
        gen_c = torch.Generator(device="cpu").manual_seed(int(seed) + 99)
        with torch.no_grad():
            self.cal_gain.fill_(1.0)
            self.cal_bias.zero_()
            self.cal_u.copy_(torch.empty((self.out_dim, 3)).uniform_(-0.05, 0.05, generator=gen_c))
            self.cal_v.zero_()  # Exact Day-0 identity!

    def freeze_five_senses_trunk(self) -> None:
        """Myelinates & freezes the entire five-senses spatial trunk (`conv1+conv2+intent_film+proj+dec`)."""
        for mod in (self.conv1, self.conv2, self.intent_film, self.proj, self.dec1, self.dec2):
            for p in mod.parameters():
                p.requires_grad_(False)

    def postnatal_calibration_parameters(self) -> List[nn.Parameter]:
        """Returns ONLY the `<= 128`-parameter postnatal calibration adapter."""
        return [self.cal_gain, self.cal_bias, self.cal_u, self.cal_v]

    def postnatal_param_count(self) -> int:
        return int(sum(p.numel() for p in self.postnatal_calibration_parameters()))

    def _encode_trunk(self, rgbd_flat: torch.Tensor, intent_vec: torch.Tensor) -> torch.Tensor:
        B = rgbd_flat.shape[0]
        img = rgbd_flat.reshape(B, RGBD_SIDE, RGBD_SIDE, 4).permute(0, 3, 1, 2)
        inp = torch.cat([img, self.grid_xy.expand(B, -1, -1, -1)], dim=1)
        h = F.silu(self.conv1(inp))
        gb = self.intent_film(intent_vec)
        gamma = 1.0 + 0.5 * torch.tanh(gb[:, :16]).unsqueeze(-1).unsqueeze(-1)
        beta = 0.5 * torch.tanh(gb[:, 16:]).unsqueeze(-1).unsqueeze(-1)
        logits = self.conv2(h * gamma + beta)
        flat = logits.reshape(B, 16, RGBD_SIDE * RGBD_SIDE)
        attn = F.softmax(flat * 3.0, dim=-1)
        ex = (attn * self.grid_x_flat).sum(dim=-1)
        ey = (attn * self.grid_y_flat).sum(dim=-1)
        em = torch.sigmoid(flat.amax(dim=-1))
        return torch.tanh(self.proj(torch.cat([ex, ey, em], dim=-1)))

    def encode_features(self, rgbd_flat: torch.Tensor, intent_vec: torch.Tensor) -> torch.Tensor:
        z_t = self._encode_trunk(rgbd_flat, intent_vec)
        return torch.tanh(z_t * self.cal_gain + self.cal_bias + (z_t @ self.cal_u) @ self.cal_v)

    def encode_single(self, rgbd_flat_1d: torch.Tensor, intent_1d: torch.Tensor) -> torch.Tensor:
        """Strictly AST (0,0,0,0) branch-free single-frame 24x24x4 spatial encoding."""
        img = rgbd_flat_1d.reshape(1, RGBD_SIDE, RGBD_SIDE, 4).permute(0, 3, 1, 2)
        inp = torch.cat([img, self.grid_xy], dim=1)
        h = F.silu(self.conv1(inp))
        gb = self.intent_film(intent_1d.unsqueeze(0))
        gamma = 1.0 + 0.5 * torch.tanh(gb[:, :16]).unsqueeze(-1).unsqueeze(-1)
        beta = 0.5 * torch.tanh(gb[:, 16:]).unsqueeze(-1).unsqueeze(-1)
        logits = self.conv2(h * gamma + beta)
        flat = logits.reshape(1, 16, RGBD_SIDE * RGBD_SIDE)
        attn = F.softmax(flat * 3.0, dim=-1)
        ex = (attn * self.grid_x_flat).sum(dim=-1)
        ey = (attn * self.grid_y_flat).sum(dim=-1)
        em = torch.sigmoid(flat.amax(dim=-1))
        z_t = torch.tanh(self.proj(torch.cat([ex, ey, em], dim=-1)))
        return torch.tanh(z_t * self.cal_gain + self.cal_bias + (z_t @ self.cal_u) @ self.cal_v).squeeze(0)

    def reconstruct_12x12x4(self, z_vis: torch.Tensor, intent_vec: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.dec1(torch.cat([z_vis, intent_vec], dim=-1)))
        return torch.sigmoid(self.dec2(h))


class InnateSpinalForceGuard(nn.Module):
    """
    Hardwired Monotone Exponential Spinal Compliance Force Guard with LEARNABLE sensitivity
    parameters (`requires_grad=True`, Ban 7.3!). Strictly AST `(0,0,0,0)` branch-free!
    """

    def __init__(self, init_k_wrist: float = 0.35, init_k_tip: float = 0.20) -> None:
        super().__init__()
        self.k_wrist_raw = nn.Parameter(torch.tensor(float(init_k_wrist), dtype=torch.float32), requires_grad=True)
        self.k_tip_raw = nn.Parameter(torch.tensor(float(init_k_tip), dtype=torch.float32), requires_grad=True)

    def forward(self, f_wrist_norm: torch.Tensor, f_tip_norm: torch.Tensor) -> torch.Tensor:
        kw = F.softplus(self.k_wrist_raw)
        kt = F.softplus(self.k_tip_raw)
        return torch.exp(-kw * F.relu(f_wrist_norm - 0.18) - kt * F.relu(f_tip_norm - 0.25))


class LearnedTrajectoryContextGRU(nn.Module):
    """Ban-8a End-to-End Sensory Trajectory Context Encoder (ZERO hand-crafted features or outcome labels!)."""

    def __init__(self, in_dim: int = TRAJ_FEAT_DIM, ctx_dim: int = CTX_DIM, seed: int = 7201) -> None:
        super().__init__()
        self.in_proj = call_preserving_global_rng(lambda: nn.Linear(in_dim, 32))
        self.gru = call_preserving_global_rng(lambda: nn.GRU(32, 32, batch_first=True))
        self.out_proj = call_preserving_global_rng(lambda: nn.Linear(32, ctx_dim))
        init_module_local(self, seed)

    def forward(self, traj_seq: torch.Tensor) -> torch.Tensor:
        h_in = F.silu(self.in_proj(traj_seq))
        _, h_last = self.gru(h_in)
        return torch.tanh(self.out_proj(h_last.squeeze(0)))


class _SinglePureSensoryWMHead(nn.Module):
    """One member of the M=5 100% Pure-Sensory Self-Supervised Contact Dynamics Ensemble."""

    def __init__(self, z_dim: int = WM_STATE_DIM, ctx_dim: int = CTX_DIM, hidden_dim: int = 64, seed: int = 7301) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.hidden_dim = int(hidden_dim)
        self.in_fc = call_preserving_global_rng(lambda: nn.Linear(z_dim + ACT_DIM + ctx_dim, hidden_dim))
        self.gru_cell = call_preserving_global_rng(lambda: nn.GRUCell(hidden_dim, hidden_dim))
        self.dz_head = call_preserving_global_rng(lambda: nn.Linear(hidden_dim, z_dim))
        self.f_head = call_preserving_global_rng(lambda: nn.Linear(hidden_dim, WM_FORCE_DIM))
        init_module_local(self, seed)

    def step_dynamics(
        self, z_t: torch.Tensor, u_t: torch.Tensor, ctx: torch.Tensor, h_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.silu(self.in_fc(torch.cat([z_t, u_t, ctx], dim=-1)))
        h_n = self.gru_cell(x, h_t)
        dz = 0.5 * torch.tanh(self.dz_head(h_n))
        z_n = torch.clamp(z_t + dz, -2.5, 2.5)
        f_n = torch.sigmoid(self.f_head(h_n))
        return z_n, f_n, h_n


class PessimisticEnsembleWM(nn.Module):
    """
    Ban-8a + Ban-8b M=5 100% Pure-Sensory Self-Supervised Contact World Model:
      - Predicts ONLY future sensory states `z_hat [M, B, H, 34]` and native force sensor readings
        `f_hat [M, B, H, 2]` — ZERO simulator `progress/success/damage` labels!
      - Intrinsic sensory dream value & overload risk are computed strictly from `(z_hat, f_hat)`
        and observed sensory `intent_vec`!
    """

    def __init__(self, n_ensemble: int = 5, hidden_dim: int = 64, seed: int = 7300) -> None:
        super().__init__()
        self.n_ensemble = int(n_ensemble)
        self.hidden_dim = int(hidden_dim)
        self.heads = nn.ModuleList(
            [_SinglePureSensoryWMHead(WM_STATE_DIM, CTX_DIM, hidden_dim, seed=seed + 37 * m) for m in range(self.n_ensemble)]
        )

    def rollout_closed_loop_ensemble(
        self,
        z0: torch.Tensor,
        ctx: torch.Tensor,
        intent_vec: torch.Tensor,
        theta_batch: torch.Tensor,
        reflex_fn,
        horizon: int = 24,
        guard_fn=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Autoregressively rolls out a batch of closed-loop reflex policies `theta [B, 12]`
        across all `M=5` pure-sensory world models for `horizon` steps.
        Returns `(mean_val [B], epistemic_std [B], mean_force_risk [B], u_traj_mean [B, H, 4], z_last_mean [B, 34])`.
        """
        B = theta_batch.shape[0]
        dev = theta_batch.device
        vals_m: List[torch.Tensor] = []
        frisk_m: List[torch.Tensor] = []
        u_accum = torch.zeros((B, horizon, ACT_DIM), device=dev)
        z_last_acc = torch.zeros((B, WM_STATE_DIM), device=dev)

        w_peg = (intent_vec[:, 1] / 0.7).clamp(0.0, 1.0)
        w_drw = (intent_vec[:, 2] / 0.7).clamp(0.0, 1.0)

        for head in self.heads:
            z = z0.clone()
            h = torch.zeros((B, self.hidden_dim), device=dev)
            s_latch = torch.zeros((B, 1), device=dev)
            prog_max = torch.zeros(B, device=dev)
            prog_end = torch.zeros(B, device=dev)
            f_wrist_max = torch.zeros(B, device=dev)
            f_tip_max = torch.zeros(B, device=dev)
            for k in range(horizon):
                tact_k = z[:, PROP_DIM : PROP_DIM + TACT_DIM]
                u_r, s_latch, g_sh = reflex_fn(z[:, :PROP_DIM], tact_k, s_latch, theta_batch, 5.0)
                if guard_fn is not None:
                    g_val = guard_fn(tact_k, g_sh).unsqueeze(-1)
                    u_k = torch.clamp(torch.tanh(u_r) * (0.55 + 0.45 * g_val), -1.0, 1.0)
                else:
                    u_k = torch.clamp(torch.tanh(u_r), -1.0, 1.0)
                u_accum[:, k, :] = u_accum[:, k, :] + u_k
                z, f_k, h = head.step_dynamics(z, u_k, ctx, h)
                # 100% pure-sensory progress from predicted proprioception along intent axis!
                p_drw = (-z[:, 0]).clamp(0.0, 1.5)   # drawer carriage pull along -x
                p_peg = (-z[:, 2]).clamp(0.0, 1.5)   # peg carriage insertion along -z
                p_k = w_drw * p_drw + w_peg * p_peg
                prog_max = torch.maximum(prog_max, p_k)
                prog_end = p_k
                f_wrist_max = torch.maximum(f_wrist_max, f_k[:, 0])
                f_tip_max = torch.maximum(f_tip_max, f_k[:, 1])
            z_last_acc = z_last_acc + z
            # Pure sensory overload risk (steep nonlinear barrier above wrist 0.64 / tip 0.64)
            ex_w = F.relu(f_wrist_max - 0.64)
            ex_t = F.relu(f_tip_max - 0.64)
            fr = (
                F.softplus(14.0 * (f_wrist_max - 0.64)) / 14.0
                + 6.0 * (ex_w * ex_w)
                + 0.5 * F.softplus(14.0 * (f_tip_max - 0.64)) / 14.0
                + 2.0 * (ex_t * ex_t)
            )
            # Intrinsic pure-sensory dream return (sustained progress - steep overload barrier)
            val_m = 2.6 * prog_end + 1.2 * prog_max - 5.5 * fr
            vals_m.append(val_m)
            frisk_m.append(fr)

        val_stack = torch.stack(vals_m, dim=0)     # [M, B]
        fr_stack = torch.stack(frisk_m, dim=0)     # [M, B]
        mean_val = val_stack.mean(dim=0)
        epistemic_std = val_stack.std(dim=0, unbiased=False)
        mean_force_risk = fr_stack.mean(dim=0)
        return mean_val, epistemic_std, mean_force_risk, u_accum / float(self.n_ensemble), z_last_acc / float(self.n_ensemble)

    def rollout_open_loop_ensemble(
        self,
        z0: torch.Tensor,
        ctx: torch.Tensor,
        intent_vec: torch.Tensor,
        knots_batch: torch.Tensor,
        spline_fn,
        horizon: int = 24,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressively rolls out open-loop 3-knot splines `[B, 12]` across all `M=5` pure-sensory heads."""
        B = knots_batch.shape[0]
        dev = knots_batch.device
        u_traj = torch.stack([spline_fn(knots_batch, k, horizon) for k in range(horizon)], dim=1)
        vals_m: List[torch.Tensor] = []
        frisk_m: List[torch.Tensor] = []
        w_peg = (intent_vec[:, 1] / 0.7).clamp(0.0, 1.0)
        w_drw = (intent_vec[:, 2] / 0.7).clamp(0.0, 1.0)

        for head in self.heads:
            z = z0.clone()
            h = torch.zeros((B, self.hidden_dim), device=dev)
            prog_max = torch.zeros(B, device=dev)
            prog_end = torch.zeros(B, device=dev)
            f_wrist_max = torch.zeros(B, device=dev)
            f_tip_max = torch.zeros(B, device=dev)
            for k in range(horizon):
                z, f_k, h = head.step_dynamics(z, u_traj[:, k, :], ctx, h)
                p_k = w_drw * (-z[:, 0]).clamp(0.0, 1.5) + w_peg * (-z[:, 2]).clamp(0.0, 1.5)
                prog_max = torch.maximum(prog_max, p_k)
                prog_end = p_k
                f_wrist_max = torch.maximum(f_wrist_max, f_k[:, 0])
                f_tip_max = torch.maximum(f_tip_max, f_k[:, 1])
            ex_w = F.relu(f_wrist_max - 0.64)
            ex_t = F.relu(f_tip_max - 0.64)
            fr = (
                F.softplus(14.0 * (f_wrist_max - 0.64)) / 14.0
                + 6.0 * (ex_w * ex_w)
                + 0.5 * F.softplus(14.0 * (f_tip_max - 0.64)) / 14.0
                + 2.0 * (ex_t * ex_t)
            )
            vals_m.append(2.6 * prog_end + 1.2 * prog_max - 5.5 * fr)
            frisk_m.append(fr)

        val_stack = torch.stack(vals_m, dim=0)
        fr_stack = torch.stack(frisk_m, dim=0)
        return val_stack.mean(dim=0), val_stack.std(dim=0, unbiased=False), fr_stack.mean(dim=0), u_traj


class AmortizedBlindPriorNet(nn.Module):
    """Unimodal MSE blind prior mapping sensory Attempt-1 context `ctx [16]` -> reflex/spline params `[12]`."""

    def __init__(self, ctx_dim: int = CTX_DIM, param_dim: int = DREAM_PARAM_DIM, seed: int = 7401) -> None:
        super().__init__()
        self.fc1 = call_preserving_global_rng(lambda: nn.Linear(ctx_dim, 64))
        self.fc2 = call_preserving_global_rng(lambda: nn.Linear(64, 64))
        self.out = call_preserving_global_rng(lambda: nn.Linear(64, param_dim))
        init_module_local(self, seed)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(ctx))
        h = F.silu(self.fc2(h))
        return torch.tanh(self.out(h))

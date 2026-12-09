"""
Step 2 (Prototype 1): Bio-Inspired Dendritic k-WTA + Multi-Scale Compound Synapse Plasticity Network
and Symmetric Online Baselines (FrozenBase, LHBMCoreV2 Halfspace, OnlineAdam, OnlineLoRA).

Zero global backpropagation (`loss.backward()`) during online deployment for `DendriticPlasticityNet`:
  1. Apical Context-Gated Sparse Dendritic Layer (Dendritic k-WTA):
     Only top-k (~2%) dendritic branches fire per context -> ~98% of plastic synapses have exact zero
     activation and exact zero online update (native topological isolation, no lookup table).
  2. Multi-Scale Compound Synapses (W_slow, W_fast, s_stiff) + Silent-Synapse Conflict Recruitment:
     W_eff = W_slow + W_fast; stiff consolidated branches resist overwriting via 1 / (1 + s_stiff).
     When stiff active branches suffer strong contradictory surprise (e.g. a visually ~90% identical
     false friend with opposite dynamics), silent dendritic spines are locally recruited onto the
     distinguishing context subspace without overwriting the stiff old circuit.
  3. Multiplicative Basal-Apical Dendritic Readout + Surprise-Gated Three-Factor Hebbian Rule:
     Apical context branches gate basal proprioceptive channels phi_prop(o_t); local three-factor
     updates Delta W_fast = eta * g(||e_t||) * (h_t x (delta_t x phi_prop)) / (1 + s_stiff) reshape
     both control gains (additive boost OR softening) and gravity/force biases in 1-3 episodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fast_track.lhbm_v2.lhbm_core_v2 import ActionSpaceSpec, LHBMCoreV2, MetricConfig


# ---------------------------------------------------------------------------
# Shared Pretrained Slow Base Policy (identical starting point for ALL methods)
# ---------------------------------------------------------------------------

class BaseMLPPolicy(nn.Module):
    """Compact 2-hidden-layer slow base policy pretrained offline on Nominal episodes only."""

    def __init__(self, obs_dim: int = 28, act_dim: int = 2, hidden: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return self.fc3(h)


def train_nominal_slow_base(
    obs_data: np.ndarray,
    act_data: np.ndarray,
    seed: int = 0,
    epochs: int = 160,
    device: str = "cpu",
) -> BaseMLPPolicy:
    """Offline pretraining of the shared slow base policy strictly on Nominal physics trajectories."""
    torch.manual_seed(seed)
    model = BaseMLPPolicy(obs_dim=obs_data.shape[1], act_dim=act_data.shape[1], hidden=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    X = torch.as_tensor(obs_data, dtype=torch.float32, device=device)
    Y = torch.as_tensor(act_data, dtype=torch.float32, device=device)
    n = X.shape[0]
    bs = 128
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            pred = model(X[idx])
            loss = F.mse_loss(pred, Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Prototype 1: Dendritic k-WTA + Multi-Scale Compound Synapses (ZERO Online Backprop!)
# ---------------------------------------------------------------------------

@dataclass
class PlasticityConfig:
    num_branches: int = 384          # random initial dendritic branches
    num_silent: int = 96             # silent dendritic spines available for conflict recruitment
    top_k: int = 6                   # k-WTA active branches (~1.25% sparsity!)
    eta_fast: float = 0.85           # local dendritic delta-rule step size
    local_steps: int = 6             # local postsynaptic integration steps (ZERO backprop!)
    target_alpha: float = 0.65       # directional error target fraction (symmetric with Adam/LoRA!)
    stiff_gain: float = 4.0          # autonomous stiffness consolidation on successful low-error rollouts
    surprise_thresh: float = 1.2     # surprise gate threshold (zero drift on Nominal!)
    conflict_stiff_thresh: float = 0.4
    conflict_err_thresh: float = 2.5
    recruit_count: int = 6           # fills all top_k slots on recruited false-friend cluster!
    recruit_thresh: float = 0.935    # sharp dendritic firing threshold on newly recruited spines
    # Ablation switches:
    use_sparse_kwta: bool = True
    use_stiffness: bool = True
    use_conflict_split: bool = True


class DendriticPlasticityNet(nn.Module):
    """
    Prototype 1 Lifelong Plastic Neural Circuit:
      - Wrapped around the shared pretrained `base_net` (W_slow backbone).
      - Online adaptation runs strictly inside `torch.no_grad()` with ZERO global backpropagation!
    """

    def __init__(
        self,
        base_net: BaseMLPPolicy,
        vis_slice: slice = slice(12, 28),
        cfg: Optional[PlasticityConfig] = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.base_net = copy.deepcopy(base_net)
        for p in self.base_net.parameters():
            p.requires_grad_(False)
        self.base_net.eval()

        self.cfg = cfg if cfg is not None else PlasticityConfig()
        self.vis_slice = vis_slice
        self.vis_dim = vis_slice.stop - vis_slice.start
        self.prop_dim = 4  # basal sensory-motor basis [1, tanh(rem_x), ee_vx, ee_z_err]
        self.act_dim = 2
        self.total_branches = self.cfg.num_branches + self.cfg.num_silent

        gen = torch.Generator().manual_seed(seed + 77)
        # Apical dendritic receptive fields C_dend in R^{M x vis_dim}, unit-normalized
        C = torch.randn(self.total_branches, self.vis_dim, generator=gen)
        C = F.normalize(C, dim=-1)
        self.register_buffer("C_dend", C)

        # Firing thresholds & gains: initial branches have mild threshold; silent spines start inactive (thresh=2.0)
        thresh = torch.full((self.total_branches,), 0.15, dtype=torch.float32)
        thresh[self.cfg.num_branches :] = 2.0  # silent until recruited!
        gain = torch.ones((self.total_branches,), dtype=torch.float32)
        self.register_buffer("dend_thresh", thresh)
        self.register_buffer("dend_gain", gain)
        self._next_silent = self.cfg.num_branches

        # Multi-scale compound readout synapses: W_eff = W_slow_res + W_fast, shape (M, act_dim, prop_dim)
        self.register_buffer("W_slow_res", torch.zeros(self.total_branches, self.act_dim, self.prop_dim))
        self.register_buffer("W_fast", torch.zeros(self.total_branches, self.act_dim, self.prop_dim))
        self.register_buffer("s_stiff", torch.zeros(self.total_branches))
        self.recruited_events = 0

    def _basal_basis(self, obs: torch.Tensor) -> torch.Tensor:
        """Extracts 4 normalized basal proprioceptive channels directly from raw obs (no hidden state)."""
        # obs[..., 8] = (target_x - blk_x)*4, obs[..., 6] = ee_vx*0.5, obs[..., 9] = (0.205 - ee_z)*8
        ones = torch.ones_like(obs[..., :1])
        push_drive = torch.tanh(obs[..., 8:9] * 2.5)
        vel_x = torch.clamp(obs[..., 6:7], -2.0, 2.0)
        z_err = torch.clamp(obs[..., 9:10], -2.0, 2.0)
        return torch.cat([ones, push_drive, vel_x, z_err], dim=-1)  # (..., 4)

    def _dendritic_code(self, obs: torch.Tensor) -> torch.Tensor:
        """Context-gated apical dendritic activation with k-WTA lateral inhibition."""
        v = F.normalize(obs[..., self.vis_slice], dim=-1, eps=1e-8)
        sim = torch.matmul(v, self.C_dend.T)  # (..., M)
        pre = F.relu(sim - self.dend_thresh) * self.dend_gain
        if self.cfg.use_sparse_kwta:
            k = min(self.cfg.top_k, self.total_branches)
            vals, idxs = torch.topk(pre, k=k, dim=-1)
            h = torch.zeros_like(pre)
            h.scatter_(-1, idxs, vals)
        else:
            # Dense ablation (no k-WTA sparsity!)
            h = F.relu(sim[:, : self.cfg.num_branches])
            if self.cfg.num_silent > 0:
                h = torch.cat([h, torch.zeros_like(pre[:, self.cfg.num_branches :])], dim=-1)
        norm = torch.linalg.norm(h, dim=-1, keepdim=True)
        return torch.where(norm > 1e-8, h / (norm + 1e-8), h)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        u_base = self.base_net(x)
        h = self._dendritic_code(x)         # (1, M)
        phi = self._basal_basis(x)          # (1, 4)
        W_eff = self.W_slow_res + self.W_fast  # (M, 2, 4)
        # Weighted combination over active dendritic branches: sum_m h_m * (W_eff[m] @ phi)
        w_ctx = torch.einsum("bm,map->bap", h, W_eff)  # (1, 2, 4)
        u_plast = torch.einsum("bap,bp->ba", w_ctx, phi)
        return (u_base + u_plast).squeeze(0).numpy().astype(np.float64)

    @torch.no_grad()
    def _maybe_recruit_silent_spines(self, v_mean: torch.Tensor, h_mean: torch.Tensor, err_mag: float) -> bool:
        """
        Conflict-driven structural plasticity (silent-synapse unsilencing):
        When surprise is high (`err_mag >= conflict_err_thresh`) and the currently active dendritic
        branches are NOT already sharply tuned to this sensory context (`mean_active_sim < 0.955`),
        unsilence a local cluster of `top_k` silent dendritic spines aligned to `v_mean` with sharp
        receptive threshold `0.935` so novel or false-friend contexts get dedicated plastic circuits
        without overwriting stiff or previously written branches!
        """
        if (not self.cfg.use_conflict_split) or (not self.cfg.use_sparse_kwta):
            return False
        if err_mag < self.cfg.conflict_err_thresh:
            return False
        active_mask = h_mean > 1e-4
        if torch.any(active_mask):
            sims_all = torch.matmul(self.C_dend, v_mean)
            mean_active_sim = float((h_mean * sims_all).sum() / (h_mean.sum() + 1e-8))
            if mean_active_sim >= 0.955:
                # Already have a dedicated sharply tuned dendritic cluster for this exact context!
                return False
        rem_silent = self.total_branches - self._next_silent
        n_rec = min(self.cfg.recruit_count, rem_silent)
        if n_rec <= 0:
            return False
        idx0 = self._next_silent
        idx1 = idx0 + n_rec
        self._next_silent = idx1
        for i in range(idx0, idx1):
            jitter = torch.randn_like(v_mean) * 0.012
            self.C_dend[i] = F.normalize(v_mean + jitter, dim=-1, eps=1e-8)
            self.dend_thresh[i] = self.cfg.recruit_thresh
            self.dend_gain[i] = 24.0
            self.W_fast[i].zero_()
            self.s_stiff[i] = 0.0
        self.recruited_events += 1
        return True

    @torch.no_grad()
    def online_plasticity_update(
        self,
        obs_seq: np.ndarray,
        dir_err_seq: np.ndarray,
        episode_success: bool,
    ) -> None:
        """
        Purely local, ZERO-backprop, ZERO-task-boundary surprise-gated three-factor Hebbian update
        on one episode's raw sensory stream `(obs_seq, dir_err_seq)`.
        """
        X = torch.as_tensor(obs_seq, dtype=torch.float32)       # (T, 28)
        E = torch.as_tensor(dir_err_seq, dtype=torch.float32)   # (T, 2)
        err_norms = torch.linalg.norm(E, dim=-1)                # (T,)
        mean_err = float(err_norms.mean())

        # Compute current dendritic activation & check for false-friend conflict on stiff branches
        h = self._dendritic_code(X)                             # (T, M)
        if episode_success:
            # Zero drift once task succeeds cleanly; autonomously consolidate stiffness on active branches!
            if self.cfg.use_stiffness:
                h_act = h.mean(dim=0)
                max_h = float(h_act.max())
                if max_h > 1e-6:
                    self.s_stiff.add_(self.cfg.stiff_gain * (h_act > 0.05 * max_h).float() * (h_act / max_h))
            return

        v_mean = F.normalize(X[:, self.vis_slice].mean(dim=0), dim=-1, eps=1e-8)
        if self._maybe_recruit_silent_spines(v_mean, h.mean(dim=0), mean_err):
            # Re-evaluate dendritic code immediately so newly recruited spines absorb this episode's update!
            h = self._dendritic_code(X)

        # Surprise gate g(||e_t||): zero update when nominal tracking is already accurate!
        surp = (err_norms > self.cfg.surprise_thresh).float()   # (T,)
        if float(surp.sum()) > 0.0:
            phi = self._basal_basis(X)                          # (T, 4)
            phi_norm_sq = (phi * phi).sum(dim=-1, keepdim=True).clamp(min=1.0)
            phi_eff = phi / phi_norm_sq                         # (T, 4)
            denom = surp.sum().clamp(min=1.0)
            if self.cfg.use_stiffness:
                shield = 1.0 / (1.0 + self.s_stiff).view(-1, 1, 1)
            else:
                shield = 1.0
            # Local target residual for the active dendritic readout (ZERO global backprop!):
            W_eff_0 = self.W_slow_res + self.W_fast
            r_old = torch.einsum("tm,map,tp->ta", h, W_eff_0, phi)
            r_tgt = torch.clamp(r_old + self.cfg.target_alpha * E, -28.0, 28.0)
            for _ in range(self.cfg.local_steps):
                r_pred = torch.einsum("tm,map,tp->ta", h, self.W_slow_res + self.W_fast, phi)
                e_loc = (r_tgt - r_pred) * surp.unsqueeze(-1)
                hebb = torch.einsum("tm,ta,tp->map", h, e_loc, phi_eff) / denom
                self.W_fast.add_(self.cfg.eta_fast * shield * hebb)
                self.W_fast.clamp_(-28.0, 28.0)


# ---------------------------------------------------------------------------
# Symmetric Online Baselines (EXACT SAME observations & directional error signal!)
# ---------------------------------------------------------------------------

class OnlineAdamPolicy:
    """Full-network online Adam fine-tuning of the exact same BaseMLPPolicy."""

    def __init__(self, base_net: BaseMLPPolicy, lr: float = 2e-3, grad_steps: int = 8) -> None:
        self.net = copy.deepcopy(base_net)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.grad_steps = int(grad_steps)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        self.net.eval()
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        return self.net(x).squeeze(0).numpy().astype(np.float64)

    def update(self, obs_seq: np.ndarray, act_seq: np.ndarray, dir_err_seq: np.ndarray, episode_success: bool = False) -> None:
        if episode_success:
            return
        X = torch.as_tensor(obs_seq, dtype=torch.float32)
        Y_tgt = torch.as_tensor(np.clip(act_seq + 0.65 * dir_err_seq, -30.0, 30.0), dtype=torch.float32)
        mask = torch.linalg.norm(torch.as_tensor(dir_err_seq, dtype=torch.float32), dim=-1) > 1.2
        if int(mask.sum()) == 0:
            return
        self.net.train()
        for _ in range(self.grad_steps):
            pred = self.net(X[mask])
            loss = F.mse_loss(pred, Y_tgt[mask])
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
            self.opt.step()
        self.net.eval()


class _LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, rank: int = 4) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(rank, base_linear.in_features) * 0.05)
        self.B = nn.Parameter(torch.zeros(base_linear.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.A), self.B)


class OnlineLoRAPolicy:
    """Rank-4 online LoRA adapter on the exact same BaseMLPPolicy updated with Adam."""

    def __init__(self, base_net: BaseMLPPolicy, rank: int = 4, lr: float = 8e-3, grad_steps: int = 10) -> None:
        self.net = copy.deepcopy(base_net)
        self.net.fc1 = _LoRALinear(self.net.fc1, rank=rank)
        self.net.fc2 = _LoRALinear(self.net.fc2, rank=rank)
        self.net.fc3 = _LoRALinear(self.net.fc3, rank=rank)
        lora_params = [p for p in self.net.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(lora_params, lr=lr)
        self.grad_steps = int(grad_steps)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        self.net.eval()
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        return self.net(x).squeeze(0).numpy().astype(np.float64)

    def update(self, obs_seq: np.ndarray, act_seq: np.ndarray, dir_err_seq: np.ndarray, episode_success: bool = False) -> None:
        if episode_success:
            return
        X = torch.as_tensor(obs_seq, dtype=torch.float32)
        Y_tgt = torch.as_tensor(np.clip(act_seq + 0.65 * dir_err_seq, -30.0, 30.0), dtype=torch.float32)
        mask = torch.linalg.norm(torch.as_tensor(dir_err_seq, dtype=torch.float32), dim=-1) > 1.2
        if int(mask.sum()) == 0:
            return
        self.net.train()
        for _ in range(self.grad_steps):
            pred = self.net(X[mask])
            loss = F.mse_loss(pred, Y_tgt[mask])
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.opt.param_groups[0]["params"], 5.0)
            self.opt.step()
        self.net.eval()


class LHBMHalfspacePolicy:
    """
    Frozen BaseMLPPolicy wrapped by UNMODIFIED sealed Layer-0 `LHBMCoreV2` (halfspace projection).
    Demonstrates the exact geometric ceiling: works on crush-avoidance clipping (Regime C),
    but cannot perform additive gain/gravity remodeling (Regimes A, B, D)!
    """

    def __init__(self, base_net: BaseMLPPolicy, vis_slice: slice = slice(12, 28), seed: int = 0) -> None:
        self.base_net = copy.deepcopy(base_net)
        self.base_net.eval()
        self.vis_slice = vis_slice
        self.sp = ActionSpaceSpec(dim=2, low=np.array([-30.0, -30.0]), high=np.array([30.0, 30.0]))
        self.core = LHBMCoreV2(
            context_dim=vis_slice.stop - vis_slice.start,
            action_space=self.sp,
            metric=MetricConfig(mode="euclidean"),
            key_radius=0.30,  # strict visual context locality
            feas_tol_exec=1e-4,
            seed=seed,
        )
        self._ev = 0

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        u_base = self.base_net(x).squeeze(0).numpy().astype(np.float64)
        ctx = np.asarray(obs_np[self.vis_slice], dtype=np.float64)
        res = self.core.propose_action(context=ctx, a_base=u_base, regime_id=0)
        if res.decision == "execute" and res.action is not None:
            return res.action
        return u_base

    def update(self, obs_seq: np.ndarray, act_seq: np.ndarray, dir_err_seq: np.ndarray, crushed: bool, success: bool) -> None:
        if success:
            return
        ctx = np.mean(obs_seq[:, self.vis_slice], axis=0)
        ctx = ctx / max(float(np.linalg.norm(ctx)), 1e-12)
        # Register a halfspace guard from the worst-error step's directional correction (public API only!)
        errs = np.linalg.norm(dir_err_seq, axis=-1)
        idx = int(np.argmax(errs))
        if errs[idx] < 1.2:
            return
        a_fail = np.clip(act_seq[idx], -30.0, 30.0)
        a_corr = np.clip(a_fail + 0.65 * dir_err_seq[idx], -30.0, 30.0)
        if np.linalg.norm(a_corr - a_fail) < 0.25:
            return
        self._ev += 1
        self.core.update(
            context=ctx,
            action=a_fail,
            is_success=False,
            event_id=f"ev_{self._ev}",
            regime_id=0,
            corrective_action=a_corr,
        )

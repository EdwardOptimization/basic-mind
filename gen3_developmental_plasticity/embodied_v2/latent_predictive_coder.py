"""
Phase 4B: Self-Supervised Action-Conditioned Latent Predictive Coding (JEPA-style) &
Self-Supervised Latent Jacobian Network (`embodied_plasticity_v2`).

Strictly ZERO privileged 3D object coordinates (`y_next` / `y_err_next`) in training or inference!
All modules train ONLY on Nominal sensory streams `(prop_t [12D], tact_t [12D], rgbd_t [144D])`
from `Cup_Nominal`, `Drawer_Normal`, and `Peg_Nominal`.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from embodied_v2.dexterous_arena_env import DexterousSensoryArenaEnv


def extract_geom_sensory(obs: torch.Tensor) -> torch.Tensor:
    """Color-invariant hardware dynamics sensory vector (60D): prop(12) + tact(12) + 6x6 depth(36)."""
    depth = obs[..., 24:168].reshape(*obs.shape[:-1], 36, 4)[..., 3]
    return torch.cat([obs[..., :24], depth], dim=-1)


class SensoryLatentJEPA(nn.Module):
    """Maps color-invariant hardware sensory input (60D: prop + tact + 6x6 depth) -> latent manifold z_t (12D)."""

    def __init__(self, sens_dim: int = 60, act_dim: int = 4, lat_dim: int = 12) -> None:
        super().__init__()
        self.sens_dim, self.act_dim, self.lat_dim = sens_dim, act_dim, lat_dim
        self.encoder = nn.Sequential(
            nn.Linear(sens_dim, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Linear(96, 48), nn.LayerNorm(48), nn.SiLU(),
            nn.Linear(48, lat_dim),
        )
        self.fwd_pred = nn.Sequential(
            nn.Linear(lat_dim + act_dim, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, lat_dim),
        )
        # Auxiliary self-supervised sensory head (predicts observable prop+tact only, ZERO privileged pose!)
        self.sens_head = nn.Linear(lat_dim, 24)

    def encode(self, sens: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.encoder(sens))

    def predict_delta(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.fwd_pred(torch.cat([z, u], dim=-1))


class LatentJacobianNet(nn.Module):
    """Self-supervised local latent sensitivity: `z_t [12D] -> (J_z [12x4], b_z [12])` such that `dz ≈ J_z u + b_z`."""

    def __init__(self, lat_dim: int = 12, act_dim: int = 4) -> None:
        super().__init__()
        self.lat_dim, self.act_dim = lat_dim, act_dim
        self.net = nn.Sequential(
            nn.Linear(lat_dim, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 48), nn.LayerNorm(48), nn.SiLU(),
        )
        self.head_J = nn.Linear(48, lat_dim * act_dim)
        self.head_b = nn.Linear(48, lat_dim)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(z)
        return self.head_J(h).view(-1, self.lat_dim, self.act_dim), self.head_b(h)


class DexterousSlowBaseMLP(nn.Module):
    """Frozen slow nominal skill base: `(z_t [12D], prop_t [12D]) -> h_t [64D] -> u_base [4D]`."""

    def __init__(self, lat_dim: int = 12, prop_dim: int = 12, hid_dim: int = 64, act_dim: int = 4) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(lat_dim + prop_dim, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, hid_dim), nn.LayerNorm(hid_dim), nn.SiLU(),
        )
        self.motor_head = nn.Linear(hid_dim, act_dim)

    def encode_hidden(self, z: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.cat([z, prop], dim=-1))

    def forward(self, z: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.motor_head(self.encode_hidden(z, prop)))


class LatentNominalRefTwin(nn.Module):
    """3-member latent forward-dynamics ensemble predicting nominal latent velocity `dz_ref` & epistemic uncertainty."""

    def __init__(self, lat_dim: int = 12, act_dim: int = 4, n_ens: int = 3) -> None:
        super().__init__()
        self.members = nn.ModuleList([
            nn.Sequential(
                nn.Linear(lat_dim + act_dim, 48), nn.LayerNorm(48), nn.SiLU(),
                nn.Linear(48, lat_dim),
            )
            for _ in range(n_ens)
        ])

    def forward_ensemble(self, z: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([z, u], dim=-1)
        preds = torch.stack([m(inp) for m in self.members], dim=0)  # [E, B, D]
        mean_dz = preds.mean(dim=0)
        # Strictly O(D)-invariant Euclidean ensemble dispersion (invariant under z -> Q z!)
        epi_unc = torch.sqrt(((preds - mean_dz.unsqueeze(0)) ** 2).sum(dim=-1).mean(dim=0) + 1e-8)
        return mean_dz, epi_unc


def train_nominal_latent_stack(
    env: DexterousSensoryArenaEnv,
    seed: int = 0,
) -> Tuple[SensoryLatentJEPA, LatentJacobianNet, DexterousSlowBaseMLP, LatentNominalRefTwin, dict]:
    """
    Trains the entire self-supervised sensory-motor latent stack strictly on Nominal worlds
    (`Cup_Nominal`, `Drawer_Normal`, `Peg_Nominal`) with ZERO privileged coordinates.
    """
    torch.manual_seed(seed + 11)
    np.random.seed(seed + 11)
    O_d, U_d, ON_d = env.collect_nominal_demos(n_eps_per_task=16, seed=seed)
    O_b, U_b, ON_b = env.collect_nominal_babbling(n_eps_per_task=18, seed=seed)

    S_all = extract_geom_sensory(torch.as_tensor(np.concatenate([O_d, O_b], axis=0), dtype=torch.float32))
    U_all = torch.as_tensor(np.concatenate([U_d, U_b], axis=0), dtype=torch.float32)
    SN_all = extract_geom_sensory(torch.as_tensor(np.concatenate([ON_d, ON_b], axis=0), dtype=torch.float32))

    # 1) Train JEPA sensory latent encoder with VICReg + action-conditioned dynamics prediction
    jepa = SensoryLatentJEPA(sens_dim=60, act_dim=env.ACT_DIM, lat_dim=12)
    opt = torch.optim.Adam(jepa.parameters(), lr=3.5e-3)
    N = S_all.shape[0]
    bs = 256
    for _ in range(55):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            z = jepa.encode(S_all[idx])
            with torch.no_grad():
                zn = jepa.encode(SN_all[idx])
            dz_hat = jepa.predict_delta(z, U_all[idx])
            loss_dyn = F.mse_loss(z + dz_hat, zn)
            # VICReg anti-collapse variance + off-diagonal covariance
            std_z = torch.sqrt(z.var(dim=0) + 1e-4)
            loss_var = F.relu(0.45 - std_z).mean()
            zc = z - z.mean(dim=0, keepdim=True)
            cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
            off = cov - torch.diag(torch.diag(cov))
            loss_cov = (off ** 2).mean()
            # Self-supervised observable prop+tact fidelity (24D raw sensors only!)
            loss_sens = F.mse_loss(jepa.sens_head(z), S_all[idx, :24])
            loss = 2.0 * loss_dyn + 0.6 * loss_var + 0.2 * loss_cov + 0.8 * loss_sens
            opt.zero_grad(); loss.backward(); opt.step()
    jepa.eval()

    with torch.no_grad():
        Z_all = jepa.encode(S_all)
        ZN_all = jepa.encode(SN_all)
        DZ_all = ZN_all - Z_all
        Z_d = jepa.encode(extract_geom_sensory(torch.as_tensor(O_d, dtype=torch.float32)))
        P_d = torch.as_tensor(O_d[:, : env.PROP_DIM], dtype=torch.float32)
        U_dt = torch.as_tensor(U_d, dtype=torch.float32)

    # 2) Train self-supervised LatentJacobianNet: dz ≈ J_z(z) u + b_z(z)
    jnet = LatentJacobianNet(lat_dim=12, act_dim=env.ACT_DIM)
    opt_j = torch.optim.Adam(jnet.parameters(), lr=4.0e-3)
    for _ in range(55):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            J, b = jnet(Z_all[idx])
            dz_p = torch.bmm(J, U_all[idx].unsqueeze(-1)).squeeze(-1) + b
            loss_j = F.mse_loss(dz_p, DZ_all[idx])
            opt_j.zero_grad(); loss_j.backward(); opt_j.step()
    jnet.eval()

    with torch.no_grad():
        J_ev, b_ev = jnet(Z_all)
        dz_ev = torch.bmm(J_ev, U_all.unsqueeze(-1)).squeeze(-1) + b_ev
        j_r2 = float(1.0 - ((DZ_all - dz_ev) ** 2).sum() / (((DZ_all - DZ_all.mean(0)) ** 2).sum() + 1e-8))

    # 3) Train frozen DexterousSlowBaseMLP on Nominal demonstrations only
    base = DexterousSlowBaseMLP(lat_dim=12, prop_dim=env.PROP_DIM, hid_dim=64, act_dim=env.ACT_DIM)
    opt_b = torch.optim.Adam(base.parameters(), lr=4.0e-3)
    Nd = Z_d.shape[0]
    for _ in range(70):
        perm = torch.randperm(Nd)
        for i in range(0, Nd, 128):
            idx = perm[i : i + 128]
            loss_b = F.mse_loss(base(Z_d[idx], P_d[idx]), U_dt[idx])
            opt_b.zero_grad(); loss_b.backward(); opt_b.step()
    base.eval()

    # 4) Train 3-member LatentNominalRefTwin ensemble
    twin = LatentNominalRefTwin(lat_dim=12, act_dim=env.ACT_DIM, n_ens=3)
    for m_idx, member in enumerate(twin.members):
        torch.manual_seed(seed + 500 + m_idx)
        opt_m = torch.optim.Adam(member.parameters(), lr=4.0e-3)
        for _ in range(45):
            perm = torch.randperm(N)
            for i in range(0, N, bs):
                idx = perm[i : i + bs]
                pred = member(torch.cat([Z_all[idx], U_all[idx]], dim=-1))
                loss_m = F.mse_loss(pred, DZ_all[idx])
                opt_m.zero_grad(); loss_m.backward(); opt_m.step()
    twin.eval()

    with torch.no_grad():
        dz_tw, _ = twin.forward_ensemble(Z_all, U_all)
        tw_r2 = float(1.0 - ((DZ_all - dz_tw) ** 2).sum() / (((DZ_all - DZ_all.mean(0)) ** 2).sum() + 1e-8))

    stats = {"latent_jac_r2": round(j_r2, 4), "latent_twin_r2": round(tw_r2, 4), "z_std_min": round(float(Z_all.std(0).min()), 4)}
    return jepa, jnet, base, twin, stats

"""Self-contained parametric Voronoi-contractive Cortical Familiarity Autoencoder (zero external repo imports)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CorticalFamiliarityAE(nn.Module):
    """100% parametric Voronoi-contractive Denoising Autoencoder on unit visual context `v in S^{vis_dim-1}`."""

    def __init__(self, vis_dim: int = 16, bottleneck: int = 12, hidden: int = 64) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(vis_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, bottleneck),
        )
        self.dec = nn.Sequential(
            nn.Linear(bottleneck, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, vis_dim),
        )

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.dec(self.enc(v)), dim=-1, eps=1e-8)

    @torch.no_grad()
    def recon_error(self, v: torch.Tensor) -> torch.Tensor:
        vn = F.normalize(v, dim=-1, eps=1e-8)
        return torch.linalg.norm(vn - self.forward(vn), dim=-1)

"""Four-Pillar Bilevel PGPE-ClipUp Evolution Engine.

Outer objective evolves <= 400 B local plasticity rules (zero freezing, from mu = 0.0)
under four minimal, physically grounded developmental pressures:
  1. Supervised / predictive feedback grounding (multiplicative developmental gate)
  2. Zero-label imitation / mirroring (breaks high-DoF cold-start exploration traps)
  3. Anti-forgetting continual retention (drives local gating & myelin consolidation)
  4. Anti-memorization (OOD compositional generalization x autonomous rho-exploration / ATP)

Optimizer: Symmetric antithetic PGPE + per-dimension adaptive sigma + Euclidean ClipUp
trust-region momentum + elite-anchor safeguard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class PGPEClipUpConfig:
    dim: int = 100
    pop_size: int = 192  # must be even (pop_size // 2 antithetic pairs)
    init_sigma: float = 0.28
    min_sigma: float = 0.025
    max_sigma: float = 0.65
    center_lr: float = 0.16
    sigma_lr: float = 0.08
    max_speed: float = 0.24
    momentum: float = 0.85
    clip_mu: float = 4.5
    seed: int = 42


def centered_rank_transform(fitness: np.ndarray) -> np.ndarray:
    """Rank-based fitness shaping in [-0.5, +0.5] (robust to scale outliers)."""
    n = len(fitness)
    order = np.argsort(fitness, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.linspace(-0.5, 0.5, n, dtype=np.float64)
    return ranks


def four_pillar_bilevel_fitness(
    supervise_score: float,
    imitation_score: float,
    retention_score: float,
    ood_and_explore_score: float,
    atp_mean: float,
    atp_weight: float = 0.35,
    gate_floor: float = 0.20,
) -> float:
    """Multiplicative developmental fitness gate preventing single-metric gaming."""
    dev_gate = gate_floor + (1.0 - gate_floor) * float(np.clip(1.35 * supervise_score, 0.0, 1.0))
    core = (
        1.5 * supervise_score
        + dev_gate * (2.0 * imitation_score + 2.5 * retention_score + 3.0 * ood_and_explore_score)
    )
    metabolic_denom = 1.0 + atp_weight * max(0.0, float(atp_mean))
    return float(core / metabolic_denom)


@dataclass
class PGPEClipUp:
    cfg: PGPEClipUpConfig
    mu: np.ndarray = field(init=False)
    sigma: np.ndarray = field(init=False)
    vel: np.ndarray = field(init=False)
    rng: np.random.Generator = field(init=False)
    best_fitness: float = -1e18
    best_genome: np.ndarray = field(init=False)
    gen: int = 0

    def __post_init__(self) -> None:
        assert self.cfg.pop_size % 2 == 0, "pop_size must be even for antithetic pairs"
        self.mu = np.zeros(self.cfg.dim, dtype=np.float64)
        self.sigma = np.full(self.cfg.dim, self.cfg.init_sigma, dtype=np.float64)
        self.vel = np.zeros(self.cfg.dim, dtype=np.float64)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.best_genome = np.zeros(self.cfg.dim, dtype=np.float32)

    def ask(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (population [pop, dim] float32, eps [half, dim] float64)."""
        half = self.cfg.pop_size // 2
        eps = self.rng.standard_normal((half, self.cfg.dim))
        delta = eps * self.sigma[None, :]
        pos = np.clip(self.mu[None, :] + delta, -self.cfg.clip_mu, self.cfg.clip_mu)
        neg = np.clip(self.mu[None, :] - delta, -self.cfg.clip_mu, self.cfg.clip_mu)
        pop = np.empty((self.cfg.pop_size, self.cfg.dim), dtype=np.float32)
        pop[0::2] = pos.astype(np.float32)
        pop[1::2] = neg.astype(np.float32)
        return pop, eps

    def tell(self, pop: np.ndarray, eps: np.ndarray, fitness: np.ndarray) -> dict[str, float]:
        """Update center mu via ClipUp trust region and per-dim sigma via antithetic curvature."""
        fit = np.asarray(fitness, dtype=np.float64)
        idx_best = int(np.argmax(fit))
        if float(fit[idx_best]) > self.best_fitness:
            self.best_fitness = float(fit[idx_best])
            self.best_genome = pop[idx_best].astype(np.float32).copy()

        shaped = centered_rank_transform(fit)
        f_pos = shaped[0::2]
        f_neg = shaped[1::2]
        baseline = float(np.mean(shaped))

        # Center gradient with Euclidean ClipUp trust region
        grad_mu = np.mean((0.5 * (f_pos - f_neg))[:, None] * (eps * self.sigma[None, :]), axis=0)
        g_norm = float(np.linalg.norm(grad_mu))
        if g_norm > 1e-12:
            step = self.cfg.center_lr * (grad_mu / g_norm)
            self.vel = self.cfg.momentum * self.vel + step
            v_norm = float(np.linalg.norm(self.vel))
            if v_norm > self.cfg.max_speed:
                self.vel *= self.cfg.max_speed / v_norm
            self.mu = np.clip(self.mu + self.vel, -self.cfg.clip_mu, self.cfg.clip_mu)

        # Per-dimension adaptive sigma update (antithetic curvature signal)
        pair_adv = 0.5 * (f_pos + f_neg) - baseline
        grad_sig = np.mean(pair_adv[:, None] * ((eps * eps - 1.0) / np.maximum(self.sigma[None, :], 1e-6)), axis=0)
        sig_step = np.clip(self.cfg.sigma_lr * np.tanh(grad_sig), -0.15, 0.15)
        self.sigma = np.clip(self.sigma * np.exp(sig_step), self.cfg.min_sigma, self.cfg.max_sigma)

        self.gen += 1
        return {
            "gen": float(self.gen),
            "mean_fit": float(np.mean(fit)),
            "max_fit": float(np.max(fit)),
            "best_fit": float(self.best_fitness),
            "sigma_mean": float(np.mean(self.sigma)),
            "mu_norm": float(np.linalg.norm(self.mu)),
        }

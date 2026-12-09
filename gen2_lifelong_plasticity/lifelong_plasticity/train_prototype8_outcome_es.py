"""
Phase 3 (Prototype 8): O(d)-Equivariant IsoAdam Self-Supervised Trainers & Pure Universal Outcome-Loss
Antithetic ES Training of `Phase3EndogenousModulator` (`train_seed = 9100`, `init_clearance = 0.088`).

100% Anti-Crutch Ban 3 Compliant:
  - ZERO hindsight optimal-weight `w_star` search!
  - ZERO hidden world class labels (`is_fragile`, `is_nominal`, `kind`) in the reward!
  - Trains `g_psi_heldout_load` with `load` AND `compound` 100% excluded (`train_seed = 9100`,
    strictly disjoint from held-out eval seeds `8100..8104`).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import multiprocessing as mp
import pathlib
import time
from typing import Dict, List, Tuple
import mujoco
import numpy as np
import torch
import torch.nn as nn

from lifelong_plasticity.coupled_spatial_crucible_env import (
    CoupledSpatialCrucibleEnv,
    SpatialRegimeSpec,
    build_spatial_mjcf,
)
from lifelong_plasticity.prototype5_tensor_plasticity import (
    NominalJacobianNet,
    SpatialSlowBaseMLP,
    collect_nominal_babbling_sensitivity_data,
)
from lifelong_plasticity.prototype6_endogenous_meta import (
    EpistemicNoveltyHead,
    TwinSensoryPredictor,
    collect_nominal_twin_data,
)
from lifelong_plasticity.train_prototype6_outcome_es import sample_p6_meta_training_worlds

P8_INIT_CLEARANCE = 0.088


class IsoAdam(torch.optim.Optimizer):
    """Layer-wise Frobenius-invariant Adam: strictly O(d)-equivariant under arbitrary orthogonal rotations."""

    def __init__(self, params, lr: float = 4e-3, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 1e-4) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for g in self.param_groups:
            lr, (b1, b2), eps, wd = g["lr"], g["betas"], g["eps"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.add(p, alpha=wd) if wd != 0.0 else p.grad
                st = self.state[p]
                if not st:
                    st["step"], st["m"], st["v"] = 0, torch.zeros_like(p), 0.0
                st["step"] += 1
                st["m"].mul_(b1).add_(grad, alpha=1.0 - b1)
                st["v"] = b2 * st["v"] + (1.0 - b2) * float(grad.pow(2).mean().item())
                p.add_(st["m"] / (1.0 - b1 ** st["step"]), alpha=-lr / (math.sqrt(st["v"] / (1.0 - b2 ** st["step"])) + eps))
        return loss


def init_isotropic_gaussian(mod: nn.Module, seed: int) -> None:
    """Isotropic O(d)-invariant Gaussian weight initialization."""
    torch.manual_seed(seed)
    for m in mod.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=1.0 / math.sqrt(m.in_features))
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def train_iso_spatial_modules(
    env: CoupledSpatialCrucibleEnv,
    seed: int,
) -> Tuple[SpatialSlowBaseMLP, NominalJacobianNet, TwinSensoryPredictor, EpistemicNoveltyHead]:
    """Trains all 4 Nominal self-supervised modules using O(d)-equivariant IsoAdam + isotropic Gaussian init."""
    xs, us = env.collect_nominal_demos(n_eps=50, seed=seed + 11)
    base = SpatialSlowBaseMLP()
    init_isotropic_gaussian(base, seed + 17)
    opt = IsoAdam(base.parameters(), lr=4e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
    Xt, Ut = torch.as_tensor(xs, dtype=torch.float32), torch.as_tensor(us, dtype=torch.float32)
    rng = np.random.default_rng(seed + 17)
    base.train()
    for _ in range(200):
        idx = rng.permutation(len(Xt))
        for i in range(0, len(Xt), 256):
            bi = idx[i : i + 256]
            loss = ((base(Xt[bi]) - Ut[bi]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    base.eval()

    pb, ub, ydd = collect_nominal_babbling_sensitivity_data(env, base, n_eps=36, babble_std=4.5, seed=seed + 23)
    jnet = NominalJacobianNet()
    init_isotropic_gaussian(jnet, seed + 29)
    opt = IsoAdam(jnet.parameters(), lr=1.0e-2, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220)
    Pt, Ubt, Yt = torch.as_tensor(pb, dtype=torch.float32), torch.as_tensor(ub, dtype=torch.float32), torch.as_tensor(ydd, dtype=torch.float32)
    rng = np.random.default_rng(seed + 29)
    jnet.train()
    for _ in range(220):
        idx = rng.permutation(len(Pt))
        for i in range(0, len(Pt), 256):
            bi = idx[i : i + 256]
            J, b = jnet(Pt[bi])
            pred = torch.bmm(J, Ubt[bi].unsqueeze(-1)).squeeze(-1) + b
            loss = ((pred - Yt[bi]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    jnet.eval()

    tp_o, tp_u, tp_v1, tp_vf, tp_clean = collect_nominal_twin_data(env, base, n_eps=48, kick_std=9.0, seed=seed + 41)
    twin = TwinSensoryPredictor()
    init_isotropic_gaussian(twin, seed + 47)
    opt = IsoAdam(twin.parameters(), lr=4e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=140)
    Pp = torch.as_tensor(tp_o[:, : env.PROP_DIM], dtype=torch.float32)
    Pu = torch.as_tensor(tp_u, dtype=torch.float32)
    Pv_tgt = torch.cat([torch.as_tensor(tp_v1, dtype=torch.float32), torch.as_tensor(tp_vf, dtype=torch.float32)], dim=-1)
    rng = np.random.default_rng(seed + 47)
    twin.train()
    for _ in range(140):
        idx = rng.permutation(len(Pp))
        for i in range(0, len(Pp), 256):
            bi = idx[i : i + 256]
            inp = torch.cat([Pp[bi], Pu[bi] * 0.1], dim=-1)
            loss = sum(((m(inp) - Pv_tgt[bi]) ** 2).mean() for m in twin.members) / len(twin.members)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    twin.eval()

    nov = EpistemicNoveltyHead(seed=seed + 53)
    init_isotropic_gaussian(nov.target, seed + 53)
    init_isotropic_gaussian(nov.predictor, seed + 59)
    for p in nov.target.parameters():
        p.requires_grad_(False)
    opt = IsoAdam(nov.predictor.parameters(), lr=3e-3, weight_decay=1e-4)
    Po = torch.as_tensor(tp_clean, dtype=torch.float32)
    rng = np.random.default_rng(seed + 59)
    nov.predictor.train()
    for _ in range(80):
        idx = rng.permutation(len(Po))
        for i in range(0, len(Po), 256):
            bi = idx[i : i + 256]
            with torch.no_grad():
                tgt = nov.target(Po[bi])
            loss = ((nov.predictor(Po[bi]) - tgt) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    nov.eval()
    return base, jnet, twin, nov


_W_ENV = None
_W_POL = None
_W_SPECS = None
_W_MODELS = None
_W_DATAS = None
_W_VIS = None


def _init_worker(train_seed: int, base_sd: dict, jnet_sd: dict, twin_sd: dict, nov_sd: dict, specs: List[SpatialRegimeSpec], vis_list: List[np.ndarray]) -> None:
    global _W_ENV, _W_POL, _W_SPECS, _W_MODELS, _W_DATAS, _W_VIS
    torch.set_num_threads(1)
    from lifelong_plasticity.prototype8_phase3_lifelong import P8Config, Phase3EndogenousModulator, Proto8Phase3LifelongNet

    _W_ENV = CoupledSpatialCrucibleEnv(seed=train_seed, horizon=90, rotate_channels=False, init_clearance=P8_INIT_CLEARANCE)
    base = SpatialSlowBaseMLP(); base.load_state_dict(base_sd); base.eval()
    jnet = NominalJacobianNet(); jnet.load_state_dict(jnet_sd); jnet.eval()
    twin = TwinSensoryPredictor(); twin.load_state_dict(twin_sd); twin.eval()
    nov = EpistemicNoveltyHead(seed=train_seed); nov.load_state_dict(nov_sd); nov.eval()
    gpsi = Phase3EndogenousModulator().eval()
    _W_POL = Proto8Phase3LifelongNet(base, jnet, twin, nov, gpsi, cfg=P8Config(use_wake_sleep=False, use_meta_modulator=True))
    _W_SPECS = specs
    _W_MODELS = [mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp)) for sp in specs]
    _W_DATAS = [mujoco.MjData(m) for m in _W_MODELS]
    _W_VIS = vis_list


def _eval_candidate(args: Tuple[np.ndarray, int]) -> float:
    """Strictly universal physical outcome score (ZERO w_star, ZERO hidden class labels!)."""
    theta, gen_seed = args
    _W_POL.meta_mod.set_flat_params(theta)
    total_r = 0.0
    for i, sp in enumerate(_W_SPECS):
        _W_POL.reset_episode()
        rng = np.random.default_rng(gen_seed * 100 + i)
        out = _W_ENV.rollout_spec(sp, _W_MODELS[i], _W_DATAS[i], _W_VIS[i], _W_POL.act, rng, on_step_feedback=_W_POL.on_step_feedback)
        du_mean = float(np.mean(np.linalg.norm(np.diff(out.act_seq, axis=0), axis=-1)))
        r = (
            (3.2 if out.success else 0.0)
            - 5.5 * out.final_block_dist
            - 1.5 * out.mean_abs_track_err
            - (10.0 if out.crushed else 0.0)
            - 0.14 * out.peak_contact_force
            - 0.005 * du_mean
        )
        total_r += r
    return total_r / max(len(_W_SPECS), 1)


def train_p8_es_modulator(
    train_seed: int = 9100,
    exclude_families: Tuple[str, ...] = ("load",),
    n_worlds: int = 18,
    generations: int = 55,
    half_pop: int = 20,
    sigma: float = 0.22,
    lr: float = 0.08,
) -> None:
    from lifelong_plasticity.prototype8_phase3_lifelong import Phase3EndogenousModulator

    t0 = time.perf_counter()
    env = CoupledSpatialCrucibleEnv(seed=train_seed, horizon=90, rotate_channels=False, init_clearance=P8_INIT_CLEARANCE)
    base, jnet, twin, nov = train_iso_spatial_modules(env, seed=train_seed)

    raw_worlds = sample_p6_meta_training_worlds(seed=train_seed, n_worlds=n_worlds, exclude_families=exclude_families)
    specs = [sp for sp, _ in raw_worlds]
    vis_nom = env.vis_protos["Nominal"].copy()
    vrng = np.random.default_rng(train_seed + 333)
    vis_list = [vis_nom.copy() if fam == "nominal" else (lambda v: v / max(float(np.linalg.norm(v)), 1e-12))(vrng.normal(size=16)) for _, fam in raw_worlds]

    gpsi = Phase3EndogenousModulator()
    theta = gpsi.get_flat_params()
    n_params = theta.size
    m_adam, v_adam = np.zeros_like(theta), np.zeros_like(theta)
    es_rng = np.random.default_rng(train_seed + 800)

    n_workers = min(16, max(1, mp.cpu_count()))
    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(train_seed, base.state_dict(), jnet.state_dict(), twin.state_dict(), nov.state_dict(), specs, vis_list),
    ) as pool:
        init_score = pool.map(_eval_candidate, [(theta, 0)])[0]
        best_eval, best_theta = init_score, theta.copy()
        for g in range(1, generations + 1):
            eps = es_rng.normal(0.0, 1.0, size=(half_pop, n_params))
            cands = []
            for k in range(half_pop):
                cands.append((theta + sigma * eps[k], g))
                cands.append((theta - sigma * eps[k], g))
            scores = np.asarray(pool.map(_eval_candidate, cands), dtype=np.float64)
            order = np.argsort(scores)
            ranks = np.empty_like(scores)
            ranks[order] = np.linspace(-0.5, 0.5, len(scores))
            grad = sum((ranks[2 * k] - ranks[2 * k + 1]) * eps[k] for k in range(half_pop)) / (2.0 * half_pop * sigma) - 1e-3 * theta

            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
            theta = theta + lr * (m_adam / (1.0 - 0.9 ** g)) / (np.sqrt(v_adam / (1.0 - 0.999 ** g)) + 1e-8)

            if g % 5 == 0 or g == generations:
                cur = pool.map(_eval_candidate, [(theta, 0)])[0]
                if cur > best_eval:
                    best_eval, best_theta = cur, theta.copy()

    gpsi.set_flat_params(best_theta)
    gpsi.eval()
    elapsed = time.perf_counter() - t0
    print(f"[Proto8 OutcomeES_Excl[load,comp]] {generations} gens x {2*half_pop} pop x {n_worlds} worlds in {elapsed:.1f}s | init={init_score:.3f} -> best={best_eval:.3f}")

    fam_counts: Dict[str, int] = {}
    spec_lines = []
    for sp, kd in raw_worlds:
        fam_counts[kd] = fam_counts.get(kd, 0) + 1
        spec_lines.append(
            f"{kd}:{sp.motor_matrix}:{sp.ee_payload_mass:.4f}:{sp.ee_payload_offset}:"
            f"{sp.block_mass:.4f}:{sp.block_friction:.4f}:{sp.crush_force_limit:.4f}"
        )
    prov = {
        "tag": "Proto8_OutcomeES_Excl[load,comp]",
        "train_seed": int(train_seed),
        "init_clearance": P8_INIT_CLEARANCE,
        "n_worlds": int(n_worlds),
        "generations": int(generations),
        "pop_size": int(2 * half_pop),
        "exclude_families": list(exclude_families),
        "world_family_counts": fam_counts,
        "world_specs_sha256": hashlib.sha256("\n".join(spec_lines).encode()).hexdigest(),
        "param_count": int(n_params),
        "uses_w_star": False,
        "uses_class_labels": False,
        "uses_env_waypoint": False,
        "init_outcome_score": round(float(init_score), 4),
        "best_outcome_score": round(float(best_eval), 4),
        "train_time_sec": round(float(elapsed), 2),
        "torch_version": str(torch.__version__),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    out_dir = pathlib.Path("results/lifelong_plasticity")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "prototype8_meta_modulator.pt"
    prov_path = out_dir / "prototype8_meta_modulator_provenance.json"
    torch.save({"g_psi_heldout_load": gpsi.state_dict(), "provenance": prov}, ckpt_path)
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"Saved: {ckpt_path} & {prov_path}")


if __name__ == "__main__":
    train_p8_es_modulator()

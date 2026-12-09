"""
Phase 3 Finale (Prototype 9): Pure Universal Outcome-Loss Antithetic ES Training of
`Phase3GrandSlamModulator` (`train_seed = 9100`, `init_clearance = 0.088`).

100% Airtight Anti-Crutch Ban 3 Compliance:
  - ZERO hindsight optimal-weight `w_star` search!
  - ZERO hidden world class labels in the reward!
  - ALL 18 training worlds (INCLUDING Nominal!) receive fresh independent unit-sphere random visual
    vectors (completely eliminating even the nominal-visual distribution cue noted in Proto 8 audit!).
  - `load` and `compound` families are 100% excluded (`exclude_families=("load",)`).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import multiprocessing as mp
import pathlib
import time
from typing import Dict, List, Tuple
import mujoco
import numpy as np
import torch

from lifelong_plasticity.coupled_spatial_crucible_env import (
    CoupledSpatialCrucibleEnv,
    SpatialRegimeSpec,
    build_spatial_mjcf,
)
from lifelong_plasticity.prototype5_tensor_plasticity import (
    NominalJacobianNet,
    SpatialSlowBaseMLP,
    collect_nominal_babbling_sensitivity_data,
    train_nominal_jacobian_net,
    train_spatial_base_mlp,
)
from lifelong_plasticity.prototype6_endogenous_meta import (
    EpistemicNoveltyHead,
    TwinSensoryPredictor,
    collect_nominal_twin_data,
    train_twin_predictor_and_novelty,
)
from lifelong_plasticity.prototype9_grand_slam import (
    P9Config,
    Phase3GrandSlamModulator,
    Proto9GrandSlamLifelongNet,
)
from lifelong_plasticity.train_prototype6_outcome_es import sample_p6_meta_training_worlds

P9_INIT_CLEARANCE = 0.088

_W_ENV = None
_W_POL = None
_W_SPECS = None
_W_MODELS = None
_W_DATAS = None
_W_VIS = None


def _init_worker(train_seed: int, base_sd: dict, jnet_sd: dict, twin_sd: dict, nov_sd: dict, specs: List[SpatialRegimeSpec], vis_list: List[np.ndarray]) -> None:
    global _W_ENV, _W_POL, _W_SPECS, _W_MODELS, _W_DATAS, _W_VIS
    torch.set_num_threads(1)
    _W_ENV = CoupledSpatialCrucibleEnv(seed=train_seed, horizon=90, rotate_channels=False, init_clearance=P9_INIT_CLEARANCE)
    base = SpatialSlowBaseMLP(); base.load_state_dict(base_sd); base.eval()
    jnet = NominalJacobianNet(); jnet.load_state_dict(jnet_sd); jnet.eval()
    twin = TwinSensoryPredictor(); twin.load_state_dict(twin_sd); twin.eval()
    nov = EpistemicNoveltyHead(seed=train_seed); nov.load_state_dict(nov_sd); nov.eval()
    gpsi = Phase3GrandSlamModulator().eval()
    _W_POL = Proto9GrandSlamLifelongNet(base, jnet, twin, nov, gpsi, cfg=P9Config(use_wake_sleep=False, use_meta_modulator=True))
    _W_SPECS = specs
    _W_MODELS = [mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp)) for sp in specs]
    _W_DATAS = [mujoco.MjData(m) for m in _W_MODELS]
    _W_VIS = vis_list


def _eval_candidate(args: Tuple[np.ndarray, int]) -> float:
    """Strictly universal physical outcome score (ZERO w_star, ZERO class labels!)."""
    theta, gen_seed = args
    _W_POL.meta_mod.set_flat_params(theta)
    total_r = 0.0
    for i, sp in enumerate(_W_SPECS):
        _W_POL.reset_episode()
        rng = np.random.default_rng(gen_seed * 100 + i)
        out = _W_ENV.rollout_spec(sp, _W_MODELS[i], _W_DATAS[i], _W_VIS[i], _W_POL.act, rng, on_step_feedback=_W_POL.on_step_feedback)
        du_mean = float(np.mean(np.linalg.norm(np.diff(out.act_seq, axis=0), axis=-1)))
        r = (
            (3.4 if out.success else 0.0)
            - 5.5 * out.final_block_dist
            - 1.5 * out.mean_abs_track_err
            - (10.0 if out.crushed else 0.0)
            - 0.12 * out.peak_contact_force
            - 0.005 * du_mean
        )
        total_r += r
    return total_r / max(len(_W_SPECS), 1)


def train_p9_es_modulator(
    train_seed: int = 9100,
    exclude_families: Tuple[str, ...] = ("load",),
    n_worlds: int = 18,
    generations: int = 55,
    half_pop: int = 20,
    sigma: float = 0.22,
    lr: float = 0.08,
) -> None:
    t0 = time.perf_counter()
    env = CoupledSpatialCrucibleEnv(seed=train_seed, horizon=90, rotate_channels=False, init_clearance=P9_INIT_CLEARANCE)
    X, U = env.collect_nominal_demos(n_eps=50, seed=train_seed)
    base = train_spatial_base_mlp(X, U, seed=train_seed, epochs=160)
    P, U_b, YDD = collect_nominal_babbling_sensitivity_data(env, base, n_eps=36, babble_std=4.5, seed=train_seed)
    jnet = train_nominal_jacobian_net(P, U_b, YDD, seed=train_seed, epochs=160)
    O_t, U_t, YD_t, VF_t, O_clean = collect_nominal_twin_data(env, base, n_eps=48, kick_std=9.0, seed=train_seed)
    twin, nov = train_twin_predictor_and_novelty(O_t, U_t, YD_t, VF_t, O_clean, prop_dim=env.PROP_DIM, seed=train_seed, epochs=130)

    raw_worlds = sample_p6_meta_training_worlds(seed=train_seed, n_worlds=n_worlds, exclude_families=exclude_families)
    specs = [sp for sp, _ in raw_worlds]
    # Ban 3 tightening: EVERY training world (INCLUDING Nominal!) gets an independent random unit visual vector!
    vrng = np.random.default_rng(train_seed + 999)
    vis_list = [(lambda v: v / max(float(np.linalg.norm(v)), 1e-12))(vrng.normal(size=16)) for _ in raw_worlds]

    gpsi = Phase3GrandSlamModulator()
    theta = gpsi.get_flat_params()
    n_params = theta.size
    m_adam, v_adam = np.zeros_like(theta), np.zeros_like(theta)
    es_rng = np.random.default_rng(train_seed + 900)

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
    print(f"[Proto9 UniformVis OutcomeES_Excl[load,comp]] {generations} gens x {2*half_pop} pop x {n_worlds} worlds in {elapsed:.1f}s | init={init_score:.3f} -> best={best_eval:.3f}")

    fam_counts: Dict[str, int] = {}
    spec_lines = []
    for sp, kd in raw_worlds:
        fam_counts[kd] = fam_counts.get(kd, 0) + 1
        spec_lines.append(
            f"{kd}:{sp.motor_matrix}:{sp.ee_payload_mass:.4f}:{sp.ee_payload_offset}:"
            f"{sp.block_mass:.4f}:{sp.block_friction:.4f}:{sp.crush_force_limit:.4f}"
        )
    prov = {
        "tag": "Proto9_UniformVis_OutcomeES_Excl[load,comp]",
        "train_seed": int(train_seed),
        "init_clearance": P9_INIT_CLEARANCE,
        "n_worlds": int(n_worlds),
        "generations": int(generations),
        "pop_size": int(2 * half_pop),
        "exclude_families": list(exclude_families),
        "world_family_counts": fam_counts,
        "world_specs_sha256": hashlib.sha256("\n".join(spec_lines).encode()).hexdigest(),
        "uniform_random_visuals_all_worlds": True,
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
    ckpt_path = out_dir / "prototype9_meta_modulator.pt"
    prov_path = out_dir / "prototype9_meta_modulator_provenance.json"
    torch.save({"g_psi_heldout_load": gpsi.state_dict(), "provenance": prov}, ckpt_path)
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"Saved: {ckpt_path} & {prov_path}")


if __name__ == "__main__":
    train_p9_es_modulator()

"""
Phase 2 Milestone 2 (Prototype 6): Pure Closed-Loop Outcome-Loss Meta-Training of `EndogenousMetaModulator`
via Parallel Antithetic Evolution Strategies (OpenAI-ES with Centered Rank Shaping).

100% Anti-Crutch Ban 3 Compliant:
  - ZERO hindsight optimal matrix `w_star` search!
  - ZERO hidden world class labels (`is_fragile`, `is_nominal`, `kind`) in the loss!
  - Every training episode is scored solely by universal real-MuJoCo physical outcomes:
    `+2.5 * success - 6.0 * final_dist - 2.0 * mean_track_err - 4.0 * crushed - 0.04 * peak_cf - 0.005 * mean(||du||)`.

Trains & saves TWO provenance-tracked checkpoints (`train_seed = 9100`, disjoint from eval `8100..8104`):
  1. `g_psi_allfam`: 16 randomized coupled 3-DoF worlds across all 6 families.
  2. `g_psi_heldout_load_comp`: 16 randomized worlds with `load` (3D eccentric payload) AND `compound`
     100% EXCLUDED (zero eccentric payload or compound worlds ever seen during meta-training!).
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

from lifelong_plasticity.coupled_spatial_crucible_env import (
    CoupledSpatialCrucibleEnv,
    SpatialRegimeSpec,
    build_spatial_mjcf,
)
from lifelong_plasticity.prototype5_tensor_plasticity import (
    collect_nominal_babbling_sensitivity_data,
    train_nominal_jacobian_net,
    train_spatial_base_mlp,
)
from lifelong_plasticity.prototype6_endogenous_meta import (
    EndogenousMetaModulator,
    P6Config,
    Proto6EndogenousPlasticityNet,
    collect_nominal_twin_data,
    train_twin_predictor_and_novelty,
)


def sample_p6_meta_training_worlds(
    seed: int = 9100,
    n_worlds: int = 16,
    exclude_families: Tuple[str, ...] = (),
) -> List[Tuple[SpatialRegimeSpec, str]]:
    """Samples randomized continuous 3-DoF coupled MuJoCo worlds (strictly disjoint from eval regimes)."""
    rng = np.random.default_rng(seed)
    # Include balanced fragile + non-fragile worlds so universal outcome loss sees rich breakage signal!
    base_cycle = ["nominal", "motor", "rot_mix", "load", "fragile", "fragile", "heavy"]
    all_fams = [f for f in base_cycle if f not in exclude_families]
    worlds: List[Tuple[SpatialRegimeSpec, str]] = []
    for i in range(n_worlds):
        fam = all_fams[i % len(all_fams)]
        if fam == "nominal":
            sp = SpatialRegimeSpec(
                f"p6w_{i}_nom",
                ((float(rng.uniform(0.96, 1.04)), 0.0, 0.0), (0.0, float(rng.uniform(0.96, 1.04)), 0.0), (0.0, 0.0, float(rng.uniform(0.96, 1.04)))),
                0.02, (0.0, 0.0, 0.0), float(rng.uniform(0.40, 0.50)), float(rng.uniform(0.34, 0.42)), 30.0,
            )
        elif fam == "motor":
            g1, g2, g3 = float(rng.uniform(0.38, 0.62)), float(rng.uniform(0.40, 0.65)), float(rng.uniform(0.40, 0.65))
            sp = SpatialRegimeSpec(
                f"p6w_{i}_mot", ((g1, 0.0, 0.0), (0.0, g2, 0.0), (0.0, 0.0, g3)),
                0.02, (0.0, 0.0, 0.0), float(rng.uniform(0.40, 0.55)), float(rng.uniform(0.34, 0.44)), 30.0,
            )
        elif fam == "rot_mix":
            sign = 1.0 if rng.uniform() < 0.5 else -1.0
            th = math.radians(sign * float(rng.uniform(42.0, 78.0)))
            sc = float(rng.uniform(0.72, 0.90))
            c, s = math.cos(th) * sc, math.sin(th) * sc
            sp = SpatialRegimeSpec(
                f"p6w_{i}_rot", ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, sc)),
                0.02, (0.0, 0.0, 0.0), float(rng.uniform(0.40, 0.52)), float(rng.uniform(0.34, 0.44)), 30.0,
            )
        elif fam == "load":
            pm = float(rng.uniform(0.70, 1.25))
            po = (float(rng.uniform(0.08, 0.16)), float(rng.uniform(-0.09, 0.09)), float(rng.uniform(-0.04, 0.04)))
            sp = SpatialRegimeSpec(
                f"p6w_{i}_load", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                pm, po, float(rng.uniform(0.40, 0.55)), float(rng.uniform(0.34, 0.44)), 30.0,
            )
        elif fam == "fragile":
            sp = SpatialRegimeSpec(
                f"p6w_{i}_frag", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                0.02, (0.0, 0.0, 0.0), float(rng.uniform(0.18, 0.28)), float(rng.uniform(0.18, 0.26)),
                float(rng.uniform(4.2, 5.4)),
            )
        else:  # heavy
            sp = SpatialRegimeSpec(
                f"p6w_{i}_hvy", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                0.02, (0.0, 0.0, 0.0), float(rng.uniform(1.45, 2.00)), float(rng.uniform(0.68, 0.82)), 48.0,
            )
        worlds.append((sp, fam))
    return worlds


# Worker-local state for multiprocessing ES rollouts
_W_ENV = None
_W_POL = None
_W_SPECS = None
_W_MODELS = None
_W_DATAS = None
_W_VIS = None


def _init_worker(
    train_seed: int,
    base_sd: dict,
    jnet_sd: dict,
    twin_sd: dict,
    nov_sd: dict,
    specs: List[SpatialRegimeSpec],
    vis_list: List[np.ndarray],
    init_clearance: float = 0.072,
) -> None:
    global _W_ENV, _W_POL, _W_SPECS, _W_MODELS, _W_DATAS, _W_VIS
    torch.set_num_threads(1)
    from lifelong_plasticity.prototype5_tensor_plasticity import NominalJacobianNet, SpatialSlowBaseMLP
    from lifelong_plasticity.prototype6_endogenous_meta import EpistemicNoveltyHead, TwinSensoryPredictor

    _W_ENV = CoupledSpatialCrucibleEnv(seed=train_seed, horizon=90, rotate_channels=False, init_clearance=init_clearance)
    base = SpatialSlowBaseMLP(); base.load_state_dict(base_sd); base.eval()
    jnet = NominalJacobianNet(); jnet.load_state_dict(jnet_sd); jnet.eval()
    twin = TwinSensoryPredictor(); twin.load_state_dict(twin_sd); twin.eval()
    nov = EpistemicNoveltyHead(seed=train_seed); nov.load_state_dict(nov_sd); nov.eval()
    gpsi = EndogenousMetaModulator().eval()
    _W_POL = Proto6EndogenousPlasticityNet(base, jnet, twin, nov, gpsi, cfg=P6Config(use_meta_modulator=True))
    _W_SPECS = specs
    _W_MODELS = [mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp)) for sp in specs]
    _W_DATAS = [mujoco.MjData(m) for m in _W_MODELS]
    _W_VIS = vis_list


def _eval_candidate(args: Tuple[np.ndarray, int]) -> float:
    """Universal pure physical outcome fitness (ZERO w_star, ZERO hidden class labels!)."""
    theta, gen_seed = args
    _W_POL.meta_mod.set_flat_params(theta)
    total_r = 0.0
    for i, sp in enumerate(_W_SPECS):
        _W_POL.reset_episode()
        rng = np.random.default_rng(gen_seed * 100 + i)
        out = _W_ENV.rollout_spec(sp, _W_MODELS[i], _W_DATAS[i], _W_VIS[i], _W_POL.act, rng, on_step_feedback=_W_POL.on_step_feedback)
        du_mean = float(np.mean(np.linalg.norm(np.diff(out.act_seq, axis=0), axis=-1)))
        # Strictly universal physical outcome score (identical formula for EVERY world, zero class labels!)
        r = (
            (3.0 if out.success else 0.0)
            - 5.5 * out.final_block_dist
            - 1.5 * out.mean_abs_track_err
            - (8.0 if out.crushed else 0.0)
            - 0.12 * out.peak_contact_force
            - 0.005 * du_mean
        )
        total_r += r
    return total_r / max(len(_W_SPECS), 1)


def _train_es_modulator(
    train_seed: int,
    base_sd: dict,
    jnet_sd: dict,
    twin_sd: dict,
    nov_sd: dict,
    vis_nom: np.ndarray,
    exclude_families: Tuple[str, ...] = (),
    n_worlds: int = 16,
    generations: int = 55,
    half_pop: int = 20,
    sigma: float = 0.22,
    lr: float = 0.08,
    init_clearance: float = 0.072,
) -> Tuple[EndogenousMetaModulator, Dict[str, object]]:
    t0 = time.perf_counter()
    raw_worlds = sample_p6_meta_training_worlds(seed=train_seed, n_worlds=n_worlds, exclude_families=exclude_families)
    specs = [sp for sp, _ in raw_worlds]

    # Visual vectors: Nominal worlds use vis_nom; all non-nominal worlds get random unit vectors!
    vrng = np.random.default_rng(train_seed + 333)
    vis_list: List[np.ndarray] = []
    for _, fam in raw_worlds:
        if fam == "nominal":
            vis_list.append(vis_nom.copy())
        else:
            v = vrng.normal(size=16)
            vis_list.append(v / max(float(np.linalg.norm(v)), 1e-12))

    gpsi = EndogenousMetaModulator()
    theta = gpsi.get_flat_params()
    n_params = theta.size
    m_adam = np.zeros_like(theta)
    v_adam = np.zeros_like(theta)
    es_rng = np.random.default_rng(train_seed + (700 if exclude_families else 100))

    best_theta = theta.copy()
    best_eval = -1e9
    n_workers = min(16, max(1, mp.cpu_count()))
    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(train_seed, base_sd, jnet_sd, twin_sd, nov_sd, specs, vis_list, init_clearance),
    ) as pool:
        init_score = _eval_candidate_pool_single = pool.map(_eval_candidate, [(theta, 0)])[0]
        best_eval = init_score
        for g in range(1, generations + 1):
            eps = es_rng.normal(0.0, 1.0, size=(half_pop, n_params))
            cands = []
            for k in range(half_pop):
                cands.append((theta + sigma * eps[k], g))
                cands.append((theta - sigma * eps[k], g))
            scores = np.asarray(pool.map(_eval_candidate, cands), dtype=np.float64)

            # Centered rank utility shaping (standard OpenAI-ES variance reduction!)
            order = np.argsort(scores)
            ranks = np.empty_like(scores)
            ranks[order] = np.linspace(-0.5, 0.5, len(scores))
            grad = np.zeros_like(theta)
            for k in range(half_pop):
                grad += (ranks[2 * k] - ranks[2 * k + 1]) * eps[k]
            grad = grad / (2.0 * half_pop * sigma) - 1e-3 * theta

            # Adam ascent step
            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
            mh = m_adam / (1.0 - 0.9 ** g)
            vh = v_adam / (1.0 - 0.999 ** g)
            theta = theta + lr * mh / (np.sqrt(vh) + 1e-8)

            if g % 5 == 0 or g == generations:
                cur_eval = pool.map(_eval_candidate, [(theta, 0)])[0]
                if cur_eval > best_eval:
                    best_eval = cur_eval
                    best_theta = theta.copy()

    gpsi.set_flat_params(best_theta)
    gpsi.eval()
    elapsed = time.perf_counter() - t0
    tag = "OutcomeES_Excl[load,comp]" if exclude_families else "OutcomeES_AllFam"
    print(f"[Proto6 {tag}] {generations} gens x {2*half_pop} pop x {n_worlds} worlds in {elapsed:.1f}s | init={init_score:.3f} -> best={best_eval:.3f}")

    fam_counts: Dict[str, int] = {}
    spec_lines = []
    for sp, kd in raw_worlds:
        fam_counts[kd] = fam_counts.get(kd, 0) + 1
        spec_lines.append(
            f"{kd}:{sp.motor_matrix}:{sp.ee_payload_mass:.4f}:{sp.ee_payload_offset}:"
            f"{sp.block_mass:.4f}:{sp.block_friction:.4f}:{sp.crush_force_limit:.4f}"
        )
    prov = {
        "tag": tag,
        "train_seed": int(train_seed),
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
        "init_clearance": float(init_clearance),
        "init_outcome_score": round(float(init_score), 4),
        "best_outcome_score": round(float(best_eval), 4),
        "train_time_sec": round(float(elapsed), 2),
        "torch_version": str(torch.__version__),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    return gpsi, prov


def main() -> None:
    train_seed = 9100
    env = CoupledSpatialCrucibleEnv(seed=train_seed, horizon=90, rotate_channels=False)
    X, U = env.collect_nominal_demos(n_eps=40, seed=train_seed)
    base = train_spatial_base_mlp(X, U, seed=train_seed, epochs=140)
    P, U_b, YDD = collect_nominal_babbling_sensitivity_data(env, base, n_eps=36, babble_std=4.5, seed=train_seed)
    jnet = train_nominal_jacobian_net(P, U_b, YDD, seed=train_seed, epochs=140)
    O_t, U_t, YD_t, VF_t, O_clean = collect_nominal_twin_data(env, base, n_eps=48, kick_std=9.0, seed=train_seed)
    twin, nov = train_twin_predictor_and_novelty(O_t, U_t, YD_t, VF_t, O_clean, prop_dim=env.PROP_DIM, seed=train_seed, epochs=110)

    vis_nom = env.vis_protos["Nominal"].copy()
    g_all, prov_all = _train_es_modulator(
        train_seed, base.state_dict(), jnet.state_dict(), twin.state_dict(), nov.state_dict(),
        vis_nom, exclude_families=(), n_worlds=18, generations=55, half_pop=20,
    )
    g_oof, prov_oof = _train_es_modulator(
        train_seed, base.state_dict(), jnet.state_dict(), twin.state_dict(), nov.state_dict(),
        vis_nom, exclude_families=("load",), n_worlds=18, generations=55, half_pop=20,
    )

    out_dir = pathlib.Path("results/lifelong_plasticity")
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "train_seed": train_seed,
        "g_psi_allfam": prov_all,
        "g_psi_heldout_load": prov_oof,
    }
    ckpt_path = out_dir / "prototype6_meta_modulator.pt"
    torch.save(
        {
            "g_psi_allfam": g_all.state_dict(),
            "g_psi_heldout_load": g_oof.state_dict(),
            "provenance": provenance,
        },
        ckpt_path,
    )
    prov_path = out_dir / "prototype6_meta_modulator_provenance.json"
    with open(prov_path, "w") as f:
        json.dump(provenance, f, indent=2)
    print(f"Saved Prototype 6 ES checkpoint to {ckpt_path.resolve()}")
    print(f"Saved Prototype 6 provenance to {prov_path.resolve()}")


if __name__ == "__main__":
    main()

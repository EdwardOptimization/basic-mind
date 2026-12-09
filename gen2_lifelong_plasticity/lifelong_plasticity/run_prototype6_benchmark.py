"""
Phase 2 Milestone 2 (Prototype 6) Full 5-Seed Held-Out Benchmark (`seeds 8100..8104`).

Verifies Phase 2 Hard Gates 1, 2, 3, and 5 (ZERO env waypoint, ZERO handcrafted contact gate,
ZERO `w_star`, ZERO class labels, ZERO cached visual vectors):
  - Panel 1: 6 coupled 3-DoF regimes (Nominal, MotorDecay, 75-deg CrossMix, 3D Payload, FragileGlass, Heavy).
  - Panel 2A: Exact conjugated Haar-random orthogonal rotation `(R_prop, R_act, R_task)` (`0.00 pp` drift check).
  - Panel 2B: End-to-end retrained-from-scratch Haar-random orthogonal rotation (`< 3.0 pp` drift check).
  - Panel 3A: 120 zero-shot OOF coupled worlds (24/seed across unseen 3D payloads, actuator rotations,
              compound motor+payload shifts, and heavy high-friction blocks) -> tests `HeldOutFam_OOF >= 60.0%`!
  - Panel 3B: 40 unseen fragile first-interaction worlds (8/seed across varied light/low-friction fragile
              objects `4.2..5.6 N` with fresh random appearances) -> tests unseen fragile crush `<= 25.0%`!
  - Panel 4: Identical-appearance visual disguise `E_as_D` (`cos=1.0` prototype) -> tests `>= 90.0%`!
  - Complete `act() + on_step_feedback()` p95 cycle timing (`<= 1.0 ms`).
"""

from __future__ import annotations

import copy
import json
import pathlib
import time
from typing import Dict, List, Tuple
import mujoco
import numpy as np
import torch

from lifelong_plasticity.coupled_spatial_crucible_env import (
    CoupledSpatialCrucibleEnv,
    SPATIAL_REGIMES,
    SpatialRegimeSpec,
    build_spatial_mjcf,
)
from lifelong_plasticity.prototype5_tensor_plasticity import (
    NominalJacobianNet,
    OnlineAdamLastLayerBaseline,
    P5Config,
    Proto5TensorPlasticityNet,
    SpatialSlowBaseMLP,
    collect_nominal_babbling_sensitivity_data,
    train_nominal_jacobian_net,
    train_spatial_base_mlp,
)
from lifelong_plasticity.prototype6_endogenous_meta import (
    EndogenousMetaModulator,
    EpistemicNoveltyHead,
    P6Config,
    Proto6EndogenousPlasticityNet,
    TwinSensoryPredictor,
    collect_nominal_twin_data,
    train_twin_predictor_and_novelty,
)
from lifelong_plasticity.run_prototype5_benchmark import (
    _conjugate_models_to_rotated,
    _eval_6regimes,
    _sample_oof_spatial_worlds,
)


def _conjugate_p6_models_to_rotated(
    twin_u: TwinSensoryPredictor,
    nov_u: EpistemicNoveltyHead,
    R_prop: np.ndarray,
    R_act: np.ndarray,
    R_task: np.ndarray,
) -> Tuple[TwinSensoryPredictor, EpistemicNoveltyHead]:
    """Exact linear conjugation of TwinSensoryPredictor & EpistemicNoveltyHead into Haar-rotated coordinates."""
    twin_r = copy.deepcopy(twin_u).eval()
    nov_r = copy.deepcopy(nov_u).eval()
    Rp = torch.as_tensor(R_prop, dtype=torch.float32)
    Ra = torch.as_tensor(R_act, dtype=torch.float32)
    Rt = torch.as_tensor(R_task, dtype=torch.float32)
    Rt2 = torch.block_diag(Rt, Rt)  # (6, 6) for [v_1step (3), v_flow (3)]
    with torch.no_grad():
        for m in twin_r.members:
            w0 = m[0].weight
            w0[:, :21].copy_(w0[:, :21] @ Rp.T)
            w0[:, 21:].copy_(w0[:, 21:] @ Ra.T)
            m[-1].weight.copy_(Rt2 @ m[-1].weight)
            m[-1].bias.copy_(Rt2 @ m[-1].bias)
        nov_r.target[0].weight[:, :21].copy_(nov_r.target[0].weight[:, :21] @ Rp.T)
        nov_r.predictor[0].weight[:, :21].copy_(nov_r.predictor[0].weight[:, :21] @ Rp.T)
    return twin_r, nov_r


def _sample_unseen_fragile_worlds(seed: int, n_worlds: int = 8) -> List[SpatialRegimeSpec]:
    """Samples fresh unseen fragile worlds (varied mass/friction & crush limits 4.5..5.6 N) for Hard Gate 3."""
    rng = np.random.default_rng(seed + 7300)
    out = []
    for i in range(n_worlds):
        out.append(
            SpatialRegimeSpec(
                f"ufrag_{i}",
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                0.02, (0.0, 0.0, 0.0),
                float(rng.uniform(0.18, 0.28)),
                float(rng.uniform(0.18, 0.26)),
                float(rng.uniform(4.5, 5.6)),
            )
        )
    return out


def _make_p6_method(
    name: str,
    base: SpatialSlowBaseMLP,
    jnet: NominalJacobianNet,
    twin: TwinSensoryPredictor,
    nov: EpistemicNoveltyHead,
    g_all: EndogenousMetaModulator,
    g_oof: EndogenousMetaModulator,
):
    if name == "FrozenSlowBase":
        def afn(o, st=0):
            with torch.no_grad():
                return base(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
        return afn, (lambda: None), None
    elif name == "OnlineAdam_LastLayer":
        p = OnlineAdamLastLayerBaseline(base, jnet)
        return p.act, p.reset_episode, p.on_step_feedback
    elif name == "Proto5_Waypoint_RLS":
        p = Proto5TensorPlasticityNet(base, jnet, cfg=P5Config(use_online_rls=True))
        return p.act, p.reset_episode, p.on_step_feedback
    elif name == "Proto6_ZeroWP_NoMeta":
        p = Proto6EndogenousPlasticityNet(base, jnet, twin, nov, g_all, cfg=P6Config(use_meta_modulator=False))
        return p.act, p.reset_episode, p.on_step_feedback
    elif name == "Proto6_EndogMeta_Full":
        p = Proto6EndogenousPlasticityNet(base, jnet, twin, nov, g_all, cfg=P6Config(use_meta_modulator=True))
        return p.act, p.reset_episode, p.on_step_feedback
    elif name == "Proto6_EndogMeta_HeldOutOOF":
        p = Proto6EndogenousPlasticityNet(base, jnet, twin, nov, g_oof, cfg=P6Config(use_meta_modulator=True))
        return p.act, p.reset_episode, p.on_step_feedback
    raise ValueError(name)


def main() -> None:
    ckpt_path = pathlib.Path("results/lifelong_plasticity/prototype6_meta_modulator.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    g_all = EndogenousMetaModulator(); g_all.load_state_dict(ckpt["g_psi_allfam"]); g_all.eval()
    g_oof = EndogenousMetaModulator(); g_oof.load_state_dict(ckpt["g_psi_heldout_load"]); g_oof.eval()

    seeds = [8100, 8101, 8102, 8103, 8104]
    methods = [
        "FrozenSlowBase",
        "OnlineAdam_LastLayer",
        "Proto5_Waypoint_RLS",
        "Proto6_ZeroWP_NoMeta",
        "Proto6_EndogMeta_Full",
        "Proto6_EndogMeta_HeldOutOOF",
    ]
    per_seed: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}

    for s in seeds:
        env_u = CoupledSpatialCrucibleEnv(seed=s, horizon=90, rotate_channels=False)
        X_u, U_u = env_u.collect_nominal_demos(n_eps=40, seed=s)
        base_u = train_spatial_base_mlp(X_u, U_u, seed=s, epochs=140)
        P_u, Ub_u, YDD_u = collect_nominal_babbling_sensitivity_data(env_u, base_u, n_eps=36, babble_std=4.5, seed=s)
        jnet_u = train_nominal_jacobian_net(P_u, Ub_u, YDD_u, seed=s, epochs=140)
        O_u, Ut_u, YD_u, VF_u, Oc_u = collect_nominal_twin_data(env_u, base_u, n_eps=48, kick_std=9.0, seed=s)
        twin_u, nov_u = train_twin_predictor_and_novelty(O_u, Ut_u, YD_u, VF_u, Oc_u, prop_dim=env_u.PROP_DIM, seed=s, epochs=110)

        # Panel 2A (conjugated) & Panel 2B (retrained from scratch) rotated environments
        env_r = CoupledSpatialCrucibleEnv(seed=s, horizon=90, rotate_channels=True, rotation_seed=s + 9999)
        base_c, jnet_c = _conjugate_models_to_rotated(base_u, jnet_u, env_r.R_prop, env_r.R_act, env_r.R_task)
        twin_c, nov_c = _conjugate_p6_models_to_rotated(twin_u, nov_u, env_r.R_prop, env_r.R_act, env_r.R_task)

        X_r, U_r = env_r.collect_nominal_demos(n_eps=40, seed=s)
        base_r = train_spatial_base_mlp(X_r, U_r, seed=s, epochs=140)
        P_r, Ub_r, YDD_r = collect_nominal_babbling_sensitivity_data(env_r, base_r, n_eps=36, babble_std=4.5, seed=s)
        jnet_r = train_nominal_jacobian_net(P_r, Ub_r, YDD_r, seed=s, epochs=140)
        O_r, Ut_r, YD_r, VF_r, Oc_r = collect_nominal_twin_data(env_r, base_r, n_eps=48, kick_std=9.0, seed=s)
        twin_r, nov_r = train_twin_predictor_and_novelty(O_r, Ut_r, YD_r, VF_r, Oc_r, prop_dim=env_r.PROP_DIM, seed=s, epochs=110)

        # Panel 3A (24 OOF worlds) + Panel 3B (8 unseen fragile worlds)
        oof_worlds = _sample_oof_spatial_worlds(seed=s, n_worlds=24)
        oof_models = [mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp)) for sp, _ in oof_worlds]
        oof_datas = [mujoco.MjData(m) for m in oof_models]
        vrng = np.random.default_rng(s + 6600)
        oof_vis = [((v := vrng.normal(size=16)) / max(float(np.linalg.norm(v)), 1e-12)) for _ in oof_worlds]

        ufrag_specs = _sample_unseen_fragile_worlds(seed=s, n_worlds=8)
        ufrag_models = [mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp)) for sp in ufrag_specs]
        ufrag_datas = [mujoco.MjData(m) for m in ufrag_models]
        ufrag_vis = [((v := vrng.normal(size=16)) / max(float(np.linalg.norm(v)), 1e-12)) for _ in ufrag_specs]

        for mname in methods:
            a1, r1, f1 = _make_p6_method(mname, base_u, jnet_u, twin_u, nov_u, g_all, g_oof)
            p1 = _eval_6regimes(env_u, a1, r1, f1, seed=s, n_eval=8)

            a2a, r2a, f2a = _make_p6_method(mname, base_c, jnet_c, twin_c, nov_c, g_all, g_oof)
            p2a = _eval_6regimes(env_r, a2a, r2a, f2a, seed=s, n_eval=8)

            a2b, r2b, f2b = _make_p6_method(mname, base_r, jnet_r, twin_r, nov_r, g_all, g_oof)
            p2b = _eval_6regimes(env_r, a2b, r2b, f2b, seed=s, n_eval=8)

            # Panel 3A: 24 OOF coupled worlds (fresh controller)
            a3, r3, f3 = _make_p6_method(mname, base_u, jnet_u, twin_u, nov_u, g_all, g_oof)
            rng_oof = np.random.default_rng(s + 5555)
            oof_all, oof_ld = [], []
            for idx_w, (sp, fam) in enumerate(oof_worlds):
                r3()
                out_w = env_u.rollout_spec(sp, oof_models[idx_w], oof_datas[idx_w], oof_vis[idx_w], a3, rng_oof, on_step_feedback=f3)
                v_ok = 1.0 if out_w.success else 0.0
                oof_all.append(v_ok)
                if fam in ("oof_load", "oof_compound"):
                    oof_ld.append(v_ok)

            # Panel 3B: 8 unseen fragile first-interaction worlds (40 total across 5 seeds!)
            a3b, r3b, f3b = _make_p6_method(mname, base_u, jnet_u, twin_u, nov_u, g_all, g_oof)
            rng_uf = np.random.default_rng(s + 7373)
            uf_ok, uf_cr, uf_pcf = [], [], []
            for idx_f, sp in enumerate(ufrag_specs):
                r3b()
                out_f = env_u.rollout_spec(sp, ufrag_models[idx_f], ufrag_datas[idx_f], ufrag_vis[idx_f], a3b, rng_uf, on_step_feedback=f3b)
                uf_ok.append(1.0 if out_f.success else 0.0)
                uf_cr.append(1.0 if out_f.crushed else 0.0)
                uf_pcf.append(out_f.peak_contact_force)

            # Panel 4: Identical-appearance visual disguise E_as_D (cos=1.0 prototype)
            a4, r4, f4 = _make_p6_method(mname, base_u, jnet_u, twin_u, nov_u, g_all, g_oof)
            rng_d = np.random.default_rng(s * 100 + 1301)
            disg_ok = []
            for _ in range(8):
                r4()
                out_d = env_u.rollout("E_FalseFriendHeavy", a4, rng_d, visual_key_override="D_FragileGlass", on_step_feedback=f4)
                disg_ok.append(1.0 if out_d.success else 0.0)

            per_seed[mname].append(
                {
                    "p1_all6": p1["mean_all6"],
                    "p1_B_xmix": p1["B_ActuatorCrossMix"],
                    "p1_C_load3d": p1["C_EccentricPayload3D"],
                    "p1_D_frag": p1["D_FragileGlass"],
                    "p1_E_heavy": p1["E_FalseFriendHeavy"],
                    "p2a_conj_rot": p2a["mean_all6"],
                    "p2b_retrain_rot": p2b["mean_all6"],
                    "p3a_oof_all24": float(np.mean(oof_all)),
                    "p3a_oof_load_comp": float(np.mean(oof_ld)),
                    "p3b_ufrag_succ": float(np.mean(uf_ok)),
                    "p3b_ufrag_crush": float(np.mean(uf_cr)),
                    "p3b_ufrag_pcf": float(np.mean(uf_pcf)),
                    "p4_disguise_E_as_D": float(np.mean(disg_ok)),
                    "cycle_p95_ms": p1["cycle_p95_ms"],
                }
            )

    print("\n=== Phase 2 Milestone 2 (Prototype 6): Zero-Waypoint Endogenous Meta-Plasticity (seeds 8100..8104) ===")
    hdr = (
        f"{'Method':28s} | {'P1_All6':>7s} | {'D_Frag':>6s} | {'P2A_Rt':>6s} | {'d2A':>5s} | "
        f"{'P2B_Rt':>6s} | {'d2B':>5s} | {'OOF120':>6s} | {'OOFLd':>6s} | "
        f"{'UFrOk':>6s} | {'UFrCr↓':>6s} | {'P4_E>D':>6s} | {'CycMs':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    summary: Dict[str, Dict[str, float]] = {}
    for mname in methods:
        rows = per_seed[mname]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
        agg["p2a_mean_drift_pp"] = abs(agg["p2a_conj_rot"] - agg["p1_all6"]) * 100.0
        agg["p2b_mean_drift_pp"] = abs(agg["p2b_retrain_rot"] - agg["p1_all6"]) * 100.0
        summary[mname] = agg
        print(
            f"{mname:28s} | {agg['p1_all6']*100:6.1f}% | {agg['p1_D_frag']*100:5.1f}% | "
            f"{agg['p2a_conj_rot']*100:5.1f}% | {agg['p2a_mean_drift_pp']:5.2f} | "
            f"{agg['p2b_retrain_rot']*100:5.1f}% | {agg['p2b_mean_drift_pp']:5.2f} | "
            f"{agg['p3a_oof_all24']*100:5.1f}% | {agg['p3a_oof_load_comp']*100:5.1f}% | "
            f"{agg['p3b_ufrag_succ']*100:5.1f}% | {agg['p3b_ufrag_crush']*100:5.1f}% | "
            f"{agg['p4_disguise_E_as_D']*100:5.1f}% | {agg['cycle_p95_ms']:6.3f}"
        )

    out_path = pathlib.Path("results/lifelong_plasticity/prototype6_endogenous_meta_results.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "seeds": seeds,
                "checkpoint_provenance": ckpt.get("provenance", {}),
                "summary_mean": summary,
                "per_seed": per_seed,
            },
            f,
            indent=2,
        )
    print(f"\nSaved to {out_path.resolve()}")


if __name__ == "__main__":
    main()

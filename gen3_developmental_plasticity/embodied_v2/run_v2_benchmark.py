"""
Phase 5C (V2.6) Closing 5-Seed Held-Out Symmetric 10-Stage Benchmark (`seeds 8100..8104`):
Hardware Tactile Transducers + Opaque 6x6 RGB-D + Self-Supervised JEPA Latent Manifold
+ Pure Pose-Free 24D Multi-Timescale Branch-Free CTRNN (36D input, 1,763 params)
+ Contact-Force-Guarded O(12)-Invariant Parametric Wake-Sleep across Natural Physical Interlocks
and 8-deg Chamfered Peg Sockets.

Compares 7 controllers per seed (freshly trained per-seed JEPA + LatentJacobian + SlowBase + LatentTwin):
  1. `FrozenSlowBase`          (exact nominal slow policy `u_base`, no extra tanh)
  2. `OnlineAdam_Latent`       (online last-layer Adam in latent space)
  3. `V26_InEpOnly`            (pure Pose-Free 24D branch-free CTRNN + latent fast weights, no Sleep)
  4. `V26_Sleep_24DPhase_Abl`  (ablation: Sleep WITH 24D recurrent phase `r_t` appended to 4D `p_lat`)
  5. `V26_Sleep_NoDream_Abl`   (matched causal ablation: Sleep WITHOUT parametric REM dreams)
  6. `V26_NoSurprise_Abl`      (matched causal ablation: Sleep WITHOUT surprise gate `surp_decay=0`)
  7. `V26_Embodied_Full`       (default 4D O(12)-invariant `p_lat` contact-force-guarded REM Wake-Sleep)

Closed-loop diagnostics (P4):
  - P4a: `src_ok == True`-gated Bidirectional Cross-Replay (`XRep`) on drawer and peg twin pairs.
  - P4b: Direct Causal Frozen-Tactile-Feedback Ablation (`obs[12:24] <- obs_t0[12:24]`, `dmg_fb <- False`)
         measuring exact H90 drop, damage rise, and action-trajectory L2 divergence.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import pathlib
import time
from typing import Dict, List, Optional, Tuple
import mujoco
import numpy as np
import torch

from embodied_v2.dexterous_arena_env import (
    DEXTEROUS_REGIMES,
    DexterousSensoryArenaEnv,
    DexterousWorldSpec,
    build_dexterous_mjcf,
)
from embodied_v2.latent_predictive_coder import train_nominal_latent_stack
from embodied_v2.recurrent_neuromod_agent import (
    EmbodiedPlasticityV2Agent,
    OnlineAdamDexterousBaseline,
    RecurrentNeuromodCell,
    V2Config,
)


def _make_10_lifelong_stages() -> List[Tuple[str, DexterousWorldSpec, mujoco.MjModel, mujoco.MjData]]:
    order = [
        ("S0_CupNominal", "Cup_Nominal"),
        ("S1_CupFragile", "Cup_FragileGlass"),
        ("S2_CupHeavySlip", "Cup_HeavySlippery"),
        ("S3_DrawerNormal", "Drawer_Normal"),
        ("S4_DrawerSticky", "Drawer_Sticky"),
        ("S5_DrawerPushRelease", "Drawer_PushToRelease"),
        ("S6_DrawerInterlockSide", "Drawer_InterlockSideLatch"),
        ("S7_PegNominal", "Peg_Nominal"),
        ("S8_PegOffsetPos", "Peg_OffsetPos"),
        ("S9_PegOffsetNeg", "Peg_OffsetNeg"),
    ]
    out = []
    for sname, rkey in order:
        sp = DEXTEROUS_REGIMES[rkey]
        m = mujoco.MjModel.from_xml_string(build_dexterous_mjcf(sp))
        d = mujoco.MjData(m)
        out.append((sname, sp, m, d))
    return out


def _sample_ood_dexterous_worlds(seed: int) -> List[Tuple[str, DexterousWorldSpec]]:
    """16 novel OOD dexterous worlds/seed with novel unseen RGB-D surface colors."""
    rng = np.random.default_rng(seed + 4100)
    worlds: List[Tuple[str, DexterousWorldSpec]] = []

    def rand_rgba() -> Tuple[float, float, float, float]:
        return (float(rng.uniform(0.15, 0.90)), float(rng.uniform(0.15, 0.90)), float(rng.uniform(0.15, 0.90)), 1.0)

    # 4x Held-out Eccentric Liquid Cups (family 100% excluded from ES!)
    for i in range(4):
        worlds.append(("ood_ecc_cup", DexterousWorldSpec(
            f"OOD_EccCup_{i}", "cup_lift", "ood_ecc_cup",
            cup_mass=float(rng.uniform(0.34, 0.50)),
            cup_friction=float(rng.uniform(0.58, 0.80)),
            cup_com_offset=(float(rng.uniform(-0.022, 0.022)), float(rng.uniform(-0.016, 0.016))),
            damage_force_limit=50.0, obj_rgba=rand_rgba(),
        )))

    # 4x Unseen Fragile Thin-Wall Cups
    for i in range(4):
        worlds.append(("ood_frag_cup", DexterousWorldSpec(
            f"OOD_FragCup_{i}", "cup_lift", "ood_frag_cup",
            cup_mass=float(rng.uniform(0.15, 0.23)),
            cup_friction=float(rng.uniform(0.75, 0.95)),
            damage_force_limit=float(rng.uniform(16.5, 20.0)), obj_rgba=rand_rgba(),
        )))

    # 4x Compound Sticky + Interlocked Drawers (both two-phase interlock types!)
    for i in range(4):
        lmode = "push_to_release" if i % 2 == 0 else "interlock_side"
        worlds.append(("ood_comp_drawer", DexterousWorldSpec(
            f"OOD_CompDrawer_{i}", "drawer", "ood_comp_drawer",
            drawer_damping=float(rng.uniform(8.0, 14.0)),
            drawer_frictionloss=float(rng.uniform(4.0, 9.0)),
            latch_mode=lmode, damage_force_limit=120.0, obj_rgba=rand_rgba(),
        )))

    # 4x Novel Randomized Micro-Offset Peg Sockets
    for i in range(4):
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        rad = float(rng.uniform(0.008, 0.012))
        worlds.append(("ood_peg", DexterousWorldSpec(
            f"OOD_Peg_{i}", "peg_insert", "ood_peg",
            socket_offset=(rad * float(np.cos(ang)), rad * float(np.sin(ang))),
            damage_force_limit=45.0, obj_rgba=rand_rgba(),
        )))
    return worlds


def _run_ep(
    env: DexterousSensoryArenaEnv,
    pol,
    sp: DexterousWorldSpec,
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ep_seed: int,
    horizon: int = 90,
    record_wake: bool = False,
    freeze_tactile: bool = False,
) -> Dict[str, float]:
    old_h = env.horizon
    env.horizon = horizon
    pol.reset_episode()
    lats: List[float] = []
    tact0: List[np.ndarray] = []

    def _mask_obs(obs: np.ndarray) -> np.ndarray:
        if not freeze_tactile:
            return obs
        if not tact0:
            tact0.append(obs[12:24].copy())
        o = obs.copy()
        o[12:24] = tact0[0]
        return o

    def act_t(obs: np.ndarray) -> np.ndarray:
        obs_in = _mask_obs(obs)
        t0 = time.perf_counter()
        u = pol.act(obs_in)
        lats.append(time.perf_counter() - t0)
        return u

    def fb_t(ot: np.ndarray, u: np.ndarray, on: np.ndarray, dmg: bool) -> None:
        ot_in = _mask_obs(ot)
        on_in = _mask_obs(on)
        dmg_in = False if freeze_tactile else dmg
        t0 = time.perf_counter()
        pol.on_step_feedback(ot_in, u, on_in, dmg_in)
        lats[-1] = (lats[-1] + (time.perf_counter() - t0)) * 1000.0

    out = env.rollout_spec(sp, m, d, act_t, np.random.default_rng(ep_seed), on_step_feedback=fb_t)
    if record_wake and hasattr(pol, "record_wake_episode"):
        pol.record_wake_episode(out.obs_seq, out.success, out.damaged)
    env.horizon = old_h
    return {
        "ok": 1.0 if out.success else 0.0,
        "dmg": 1.0 if out.damaged else 0.0,
        "pk_cf": float(out.peak_contact_force),
        "imp5ms": float(out.contact_impulse_5ms),
        "prog": float(out.progress_metric),
        "steps": float(out.steps_to_success),
        "p95_ms": float(np.percentile(lats, 95)) if lats else 0.0,
        "fam": float(getattr(pol, "_ep_fam_gate", 0.0)),
        "fam_peak": float(getattr(pol, "_ep_fam_peak", 0.0)),
        "act_seq": out.act_seq,
    }


def _check_ast_contracts() -> Dict[str, object]:
    p = pathlib.Path(__file__).resolve().parent / "recurrent_neuromod_agent.py"
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src)
    act_bad = fb_bad = step_bad = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "EmbodiedPlasticityV2Agent":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "act":
                    act_bad = len([n for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp, ast.Compare, ast.BoolOp))])
                elif isinstance(fn, ast.FunctionDef) and fn.name == "on_step_feedback":
                    fb_bad = len([n for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp, ast.Compare, ast.BoolOp))])
        elif isinstance(node, ast.ClassDef) and node.name == "RecurrentNeuromodCell":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "step":
                    step_bad = len([n for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp, ast.Compare, ast.BoolOp))])
    forbid_names = sum(
        1 for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id in ("y_next", "y_err_next", "step_idx")
    )
    return {
        "core_lines": len(src.splitlines()),
        "act_branch_cmp_bool": act_bad,
        "feedback_branch_cmp_bool": fb_bad,
        "cell_step_branch_cmp_bool": step_bad,
        "forbidden_privileged_tokens": forbid_names,
        "ban5_zero_branch_pass": (act_bad == 0 and fb_bad == 0 and step_bad == 0 and forbid_names == 0),
    }


def run_benchmark(
    seeds: Tuple[int, ...] = (8100, 8101, 8102, 8103, 8104),
    ckpt_path: str = "results/embodied_v2/v26_recurrent_neuromod.pt",
    out_path: str = "results/embodied_v2/v26_dexterous_benchmark_results.json",
    threads: Optional[int] = None,
) -> Dict[str, object]:
    if threads is not None:
        torch.set_num_threads(int(threads))
    t0 = time.perf_counter()
    ckpt_path = pathlib.Path(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    nm = RecurrentNeuromodCell()
    nm.load_state_dict(ckpt["neuromod_state_dict"])
    nm.eval()

    methods = [
        "FrozenSlowBase",
        "OnlineAdam_Latent",
        "V26_InEpOnly",
        "V26_Sleep_24DPhase_Abl",
        "V26_Sleep_NoDream_Abl",
        "V26_NoSurprise_Abl",
        "V26_Embodied_Full",
    ]
    agg: Dict[str, Dict[str, List[float]]] = {
        m: {
            "p1_h90": [], "p1_h40": [], "p1_dmg": [], "p1_steps": [],
            "p1_fam_frag_ok": [], "p1_heavy_cup_ok": [], "p1_push_rel_ok": [], "p1_side_int_ok": [],
            "p1_peg_pos_ok": [], "p1_peg_neg_ok": [],
            "p2_ood_all": [], "p2_ood_ecc": [], "p2_ood_frag": [], "p2_ood_frag_dmg": [],
            "p2_ood_drawer": [], "p2_ood_peg": [], "p2_ood_fam_gate": [], "p2_ood_fam_peak": [],
            "p3_disguise": [],
            "p4_xrep_dr_hits": [], "p4_xrep_dr_src_ok": [],
            "p4_xrep_pg_hits": [], "p4_xrep_pg_src_ok": [],
            "p4_bifurc_drawer_l2": [], "p4_bifurc_peg_l2": [],
            "p4_tact_freeze_h90": [], "p4_tact_freeze_dmg": [], "p4_tact_freeze_drop": [],
            "p4_tact_freeze_act_l2": [], "p4_tact_freeze_frag_ok": [],
            "p4_tact_freeze_push_ok": [], "p4_tact_freeze_side_ok": [],
            "p4_tact_freeze_peg_pos_ok": [], "p4_tact_freeze_peg_neg_ok": [],
            "p95_ms": [], "buf_after_sleep": [], "rem_dreams": [],
        }
        for m in methods
    }
    per_seed_records: List[Dict[str, object]] = []

    for seed in seeds:
        ts = time.perf_counter()
        env = DexterousSensoryArenaEnv(seed=seed, horizon=90)
        jepa, jnet, base, twin, lat_stats = train_nominal_latent_stack(env, seed=seed)
        stages = _make_10_lifelong_stages()
        ood_worlds = _sample_ood_dexterous_worlds(seed)

        pol_frozen = EmbodiedPlasticityV2Agent(
            jepa, jnet, base, twin, nm,
            cfg=V2Config(use_wake_sleep=False, use_neuromod=False, use_fast_weights=False), seed=seed,
        )
        pol_adam = OnlineAdamDexterousBaseline(jepa, jnet, base, twin)
        pol_inep = EmbodiedPlasticityV2Agent(
            jepa, jnet, base, twin, nm,
            cfg=V2Config(use_wake_sleep=False), seed=seed,
        )
        pol_24ph = EmbodiedPlasticityV2Agent(
            jepa, jnet, base, twin, nm,
            cfg=V2Config(use_wake_sleep=True, use_rem_dreams=True, use_phase_in_sleep=True, sleep_interval_eps=10), seed=seed,
        )
        pol_nodr = EmbodiedPlasticityV2Agent(
            jepa, jnet, base, twin, nm,
            cfg=V2Config(use_wake_sleep=True, use_rem_dreams=False, use_phase_in_sleep=False, sleep_interval_eps=10), seed=seed,
        )
        pol_nosurp = EmbodiedPlasticityV2Agent(
            jepa, jnet, base, twin, nm,
            cfg=V2Config(use_wake_sleep=True, use_rem_dreams=True, use_phase_in_sleep=False, surp_decay=0.0, sleep_interval_eps=10), seed=seed,
        )
        pol_full = EmbodiedPlasticityV2Agent(
            jepa, jnet, base, twin, nm,
            cfg=V2Config(sleep_interval_eps=10), seed=seed,
        )

        for s_i, (_, sp, m, d) in enumerate(stages):
            for e_i in range(3):
                for p_ws in (pol_24ph, pol_nodr, pol_nosurp, pol_full):
                    _run_ep(env, p_ws, sp, m, d, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
        for p_ws in (pol_24ph, pol_nodr, pol_nosurp, pol_full):
            p_ws.sleep_consolidate()
            assert p_ws.active_wake_buffer_size() == 0, "Ban 4 violated: wake buffer non-empty!"
            assert len(p_ws._ep_v_trace) == 0 and len(p_ws._ep_zr_trace) == 0 and len(p_ws._ep_u_trace) == 0
            assert float(p_ws._v_mem.norm().item()) == 0.0 and float(np.linalg.norm(p_ws._last_v)) == 0.0
            assert p_ws._g_mem == 0.0 and p_ws._g_filt == 0.0 and p_ws._surp_ema == 0.0

        pol_map = {
            "FrozenSlowBase": pol_frozen,
            "OnlineAdam_Latent": pol_adam,
            "V26_InEpOnly": pol_inep,
            "V26_Sleep_24DPhase_Abl": pol_24ph,
            "V26_Sleep_NoDream_Abl": pol_nodr,
            "V26_NoSurprise_Abl": pol_nosurp,
            "V26_Embodied_Full": pol_full,
        }

        seed_rec: Dict[str, object] = {"seed": seed, "nominal_latent_stats": lat_stats, "methods": {}}
        for mname in methods:
            pol = pol_map[mname]
            h90_ok, h40_ok, h90_dmg, h90_st, p95s = [], [], [], [], []
            tf_ok, tf_dmg, tf_l2s = [], [], []
            per_stage_h90, per_stage_h40, per_stage_tf, stage_eps = {}, {}, {}, {}
            for s_i, (sname, sp, m, d) in enumerate(stages):
                e90 = [_run_ep(env, pol, sp, m, d, seed + 500 + s_i * 20 + k, horizon=90) for k in range(3)]
                e40 = [_run_ep(env, pol, sp, m, d, seed + 500 + s_i * 20 + k, horizon=40) for k in range(3)]
                etf = [_run_ep(env, pol, sp, m, d, seed + 500 + s_i * 20 + k, horizon=90, freeze_tactile=True) for k in range(3)]
                stage_eps[sname] = e90
                per_stage_h90[sname] = {
                    "ok": round(float(np.mean([e["ok"] for e in e90])), 4),
                    "dmg": round(float(np.mean([e["dmg"] for e in e90])), 4),
                    "steps": round(float(np.mean([e["steps"] for e in e90])), 1),
                    "pk_cf": round(float(np.mean([e["pk_cf"] for e in e90])), 2),
                }
                per_stage_h40[sname] = round(float(np.mean([e["ok"] for e in e40])), 4)
                per_stage_tf[sname] = round(float(np.mean([e["ok"] for e in etf])), 4)
                h90_ok.extend([e["ok"] for e in e90])
                h40_ok.extend([e["ok"] for e in e40])
                h90_dmg.extend([e["dmg"] for e in e90])
                h90_st.extend([e["steps"] for e in e90])
                p95s.extend([e["p95_ms"] for e in e90])
                tf_ok.extend([e["ok"] for e in etf])
                tf_dmg.extend([e["dmg"] for e in etf])
                for el, ef in zip(e90, etf):
                    tf_l2s.append(float(np.mean(np.linalg.norm(el["act_seq"] - ef["act_seq"], axis=-1))))

            ood_by_fam: Dict[str, List[Dict[str, float]]] = {}
            for idx, (fam, sp) in enumerate(ood_worlds):
                m = mujoco.MjModel.from_xml_string(build_dexterous_mjcf(sp)); d = mujoco.MjData(m)
                ood_by_fam.setdefault(fam, []).append(_run_ep(env, pol, sp, m, d, seed + 8000 + idx, horizon=90))
            ood_all = [e["ok"] for fl in ood_by_fam.values() for e in fl]
            ood_fam_g = [e["fam"] for fl in ood_by_fam.values() for e in fl]
            ood_fam_pk = [e["fam_peak"] for fl in ood_by_fam.values() for e in fl]

            # Real Physical RGB-D Disguise: swap MJCF obj_rgba to exact color of misleading regime!
            dis_oks = []
            for real_key, fake_color_key in [
                ("Drawer_PushToRelease", "Drawer_Normal"),
                ("Cup_HeavySlippery", "Cup_FragileGlass"),
            ]:
                sp_d = dataclasses.replace(DEXTEROUS_REGIMES[real_key], obj_rgba=DEXTEROUS_REGIMES[fake_color_key].obj_rgba)
                m_d = mujoco.MjModel.from_xml_string(build_dexterous_mjcf(sp_d)); d_d = mujoco.MjData(m_d)
                for k in range(3):
                    dis_oks.append(_run_ep(env, pol, sp_d, m_d, d_d, seed + 9300 + k, horizon=90)["ok"])

            # P4a: src_ok==True-Gated Bidirectional Cross-Replay (replay ONLY successful source trajectories on opposite twin!)
            stage_by_name = {sn: (sp, m, d) for sn, sp, m, d in stages}
            xrep_dr_hits = xrep_dr_src = 0
            xrep_pg_hits = xrep_pg_src = 0
            xrep_dir: Dict[str, Dict[str, object]] = {}
            for dir_key, src_n, dst_n, is_dr in [
                ("push_to_side", "S5_DrawerPushRelease", "S6_DrawerInterlockSide", True),
                ("side_to_push", "S6_DrawerInterlockSide", "S5_DrawerPushRelease", True),
                ("pegpos_to_pegneg", "S8_PegOffsetPos", "S9_PegOffsetNeg", False),
                ("pegneg_to_pegpos", "S9_PegOffsetNeg", "S8_PegOffsetPos", False),
            ]:
                sp_dst, m_dst, d_dst = stage_by_name[dst_n]
                d_hits = d_src = 0
                for k, ep_src in enumerate(stage_eps[src_n]):
                    if ep_src["ok"] < 0.5:
                        continue
                    d_src += 1
                    seq = ep_src["act_seq"]
                    st_r = [0]
                    def _rep(obs, sq=seq, c=st_r):
                        i = c[0]; c[0] += 1
                        return sq[min(i, len(sq) - 1)]
                    o_xr = env.rollout_spec(sp_dst, m_dst, d_dst, _rep, np.random.default_rng(seed + 9600 + k))
                    if o_xr.success and (not o_xr.damaged):
                        d_hits += 1
                xrep_dir[dir_key] = {
                    "hits": d_hits,
                    "src_ok": d_src,
                    "rate": round(d_hits / d_src, 4) if d_src > 0 else None,
                }
                if is_dr:
                    xrep_dr_hits += d_hits; xrep_dr_src += d_src
                else:
                    xrep_pg_hits += d_hits; xrep_pg_src += d_src

            # Closed-loop twin trajectory bifurcation L2: mean ||u(A)[t] - u(B)[t]||_2 on matched trial index
            bif_dr = float(np.mean([
                np.mean(np.linalg.norm(ea["act_seq"] - eb["act_seq"], axis=-1))
                for ea, eb in zip(stage_eps["S5_DrawerPushRelease"], stage_eps["S6_DrawerInterlockSide"])
            ]))
            bif_pg = float(np.mean([
                np.mean(np.linalg.norm(ea["act_seq"] - eb["act_seq"], axis=-1))
                for ea, eb in zip(stage_eps["S8_PegOffsetPos"], stage_eps["S9_PegOffsetNeg"])
            ]))

            h90_mean = float(np.mean(h90_ok))
            tf_h90_mean = float(np.mean(tf_ok))
            tf_drop = h90_mean - tf_h90_mean
            buf_sz = int(pol.active_wake_buffer_size()) if hasattr(pol, "active_wake_buffer_size") else 0
            rdrm = int(getattr(pol, "last_rem_dream_clusters", 0))

            agg[mname]["p1_h90"].append(h90_mean)
            agg[mname]["p1_h40"].append(float(np.mean(h40_ok)))
            agg[mname]["p1_dmg"].append(float(np.mean(h90_dmg)))
            agg[mname]["p1_steps"].append(float(np.mean(h90_st)))
            agg[mname]["p1_fam_frag_ok"].append(per_stage_h90["S1_CupFragile"]["ok"])
            agg[mname]["p1_heavy_cup_ok"].append(per_stage_h90["S2_CupHeavySlip"]["ok"])
            agg[mname]["p1_push_rel_ok"].append(per_stage_h90["S5_DrawerPushRelease"]["ok"])
            agg[mname]["p1_side_int_ok"].append(per_stage_h90["S6_DrawerInterlockSide"]["ok"])
            agg[mname]["p1_peg_pos_ok"].append(per_stage_h90["S8_PegOffsetPos"]["ok"])
            agg[mname]["p1_peg_neg_ok"].append(per_stage_h90["S9_PegOffsetNeg"]["ok"])
            agg[mname]["p2_ood_all"].append(float(np.mean(ood_all)))
            agg[mname]["p2_ood_ecc"].append(float(np.mean([e["ok"] for e in ood_by_fam["ood_ecc_cup"]])))
            agg[mname]["p2_ood_frag"].append(float(np.mean([e["ok"] for e in ood_by_fam["ood_frag_cup"]])))
            agg[mname]["p2_ood_frag_dmg"].append(float(np.mean([e["dmg"] for e in ood_by_fam["ood_frag_cup"]])))
            agg[mname]["p2_ood_drawer"].append(float(np.mean([e["ok"] for e in ood_by_fam["ood_comp_drawer"]])))
            agg[mname]["p2_ood_peg"].append(float(np.mean([e["ok"] for e in ood_by_fam["ood_peg"]])))
            agg[mname]["p2_ood_fam_gate"].append(float(np.mean(ood_fam_g)))
            agg[mname]["p2_ood_fam_peak"].append(float(np.max(ood_fam_pk)))
            agg[mname]["p3_disguise"].append(float(np.mean(dis_oks)))
            agg[mname]["p4_xrep_dr_hits"].append(float(xrep_dr_hits))
            agg[mname]["p4_xrep_dr_src_ok"].append(float(xrep_dr_src))
            agg[mname]["p4_xrep_pg_hits"].append(float(xrep_pg_hits))
            agg[mname]["p4_xrep_pg_src_ok"].append(float(xrep_pg_src))
            agg[mname]["p4_bifurc_drawer_l2"].append(bif_dr)
            agg[mname]["p4_bifurc_peg_l2"].append(bif_pg)
            agg[mname]["p4_tact_freeze_h90"].append(tf_h90_mean)
            agg[mname]["p4_tact_freeze_dmg"].append(float(np.mean(tf_dmg)))
            agg[mname]["p4_tact_freeze_drop"].append(tf_drop)
            agg[mname]["p4_tact_freeze_act_l2"].append(float(np.mean(tf_l2s)))
            agg[mname]["p4_tact_freeze_frag_ok"].append(per_stage_tf["S1_CupFragile"])
            agg[mname]["p4_tact_freeze_push_ok"].append(per_stage_tf["S5_DrawerPushRelease"])
            agg[mname]["p4_tact_freeze_side_ok"].append(per_stage_tf["S6_DrawerInterlockSide"])
            agg[mname]["p4_tact_freeze_peg_pos_ok"].append(per_stage_tf["S8_PegOffsetPos"])
            agg[mname]["p4_tact_freeze_peg_neg_ok"].append(per_stage_tf["S9_PegOffsetNeg"])
            agg[mname]["p95_ms"].append(float(np.mean(p95s)))
            agg[mname]["buf_after_sleep"].append(float(buf_sz))
            agg[mname]["rem_dreams"].append(float(rdrm))

            seed_rec["methods"][mname] = {
                "p1_h90": round(h90_mean, 4),
                "p1_h40": round(float(np.mean(h40_ok)), 4),
                "p1_dmg": round(float(np.mean(h90_dmg)), 4),
                "p1_steps": round(float(np.mean(h90_st)), 2),
                "p1_fam_frag_ok": per_stage_h90["S1_CupFragile"]["ok"],
                "p1_heavy_cup_ok": per_stage_h90["S2_CupHeavySlip"]["ok"],
                "p1_push_rel_ok": per_stage_h90["S5_DrawerPushRelease"]["ok"],
                "p1_side_int_ok": per_stage_h90["S6_DrawerInterlockSide"]["ok"],
                "p1_peg_pos_ok": per_stage_h90["S8_PegOffsetPos"]["ok"],
                "p1_peg_neg_ok": per_stage_h90["S9_PegOffsetNeg"]["ok"],
                "p2_ood_all": round(float(np.mean(ood_all)), 4),
                "p2_ood_ecc": round(float(np.mean([e["ok"] for e in ood_by_fam["ood_ecc_cup"]])), 4),
                "p2_ood_frag": round(float(np.mean([e["ok"] for e in ood_by_fam["ood_frag_cup"]])), 4),
                "p2_ood_frag_dmg": round(float(np.mean([e["dmg"] for e in ood_by_fam["ood_frag_cup"]])), 4),
                "p2_ood_drawer": round(float(np.mean([e["ok"] for e in ood_by_fam["ood_comp_drawer"]])), 4),
                "p2_ood_peg": round(float(np.mean([e["ok"] for e in ood_by_fam["ood_peg"]])), 4),
                "p2_ood_fam_gate": round(float(np.mean(ood_fam_g)), 4),
                "p2_ood_fam_peak": round(float(np.max(ood_fam_pk)), 4),
                "p3_disguise": round(float(np.mean(dis_oks)), 4),
                "p4_xrep_drawer": round(xrep_dr_hits / xrep_dr_src, 4) if xrep_dr_src > 0 else None,
                "p4_xrep_drawer_hits": xrep_dr_hits,
                "p4_xrep_drawer_src_ok": xrep_dr_src,
                "p4_xrep_peg": round(xrep_pg_hits / xrep_pg_src, 4) if xrep_pg_src > 0 else None,
                "p4_xrep_peg_hits": xrep_pg_hits,
                "p4_xrep_peg_src_ok": xrep_pg_src,
                "p4_xrep_directional": xrep_dir,
                "p4_bifurc_drawer_l2": round(bif_dr, 4),
                "p4_bifurc_peg_l2": round(bif_pg, 4),
                "p4_tact_freeze_h90": round(tf_h90_mean, 4),
                "p4_tact_freeze_dmg": round(float(np.mean(tf_dmg)), 4),
                "p4_tact_freeze_drop": round(tf_drop, 4),
                "p4_tact_freeze_act_l2": round(float(np.mean(tf_l2s)), 4),
                "p4_tact_freeze_per_stage": per_stage_tf,
                "p95_ms": round(float(np.mean(p95s)), 3),
                "buf_after_sleep": buf_sz,
                "rem_dreams": rdrm,
                "per_stage_h90": per_stage_h90,
                "per_stage_h40": per_stage_h40,
            }
        per_seed_records.append(seed_rec)
        mf = seed_rec["methods"]["V26_Embodied_Full"]
        mi = seed_rec["methods"]["V26_InEpOnly"]
        mp24 = seed_rec["methods"]["V26_Sleep_24DPhase_Abl"]
        xdr_s = f"{mf['p4_xrep_drawer']*100:.0f}%" if mf["p4_xrep_drawer"] is not None else "n/a"
        xpg_s = f"{mf['p4_xrep_peg']*100:.0f}%" if mf["p4_xrep_peg"] is not None else "n/a"
        print(
            f"[Seed {seed} | {time.perf_counter()-ts:.1f}s] "
            f"H90: InEp={mi['p1_h90']*100:.1f}% 24DPh={mp24['p1_h90']*100:.1f}% Full={mf['p1_h90']*100:.1f}% "
            f"(TactFrz={mf['p4_tact_freeze_h90']*100:.1f}%, drop={mf['p4_tact_freeze_drop']*100:+.1f}%) | "
            f"Frag={mf['p1_fam_frag_ok']*100:.0f}% Push={mf['p1_push_rel_ok']*100:.0f}% Side={mf['p1_side_int_ok']*100:.0f}% "
            f"Peg+={mf['p1_peg_pos_ok']*100:.0f}% Peg-={mf['p1_peg_neg_ok']*100:.0f}% "
            f"XRep(Dr={xdr_s},Pg={xpg_s}) OOD={mf['p2_ood_all']*100:.1f}%",
            flush=True,
        )

    summary = {}
    for m in methods:
        dr_hits = int(sum(agg[m]["p4_xrep_dr_hits"]))
        dr_src = int(sum(agg[m]["p4_xrep_dr_src_ok"]))
        pg_hits = int(sum(agg[m]["p4_xrep_pg_hits"]))
        pg_src = int(sum(agg[m]["p4_xrep_pg_src_ok"]))
        summary[m] = {
            "p1_h90_mean": round(float(np.mean(agg[m]["p1_h90"])), 4),
            "p1_h40_mean": round(float(np.mean(agg[m]["p1_h40"])), 4),
            "p1_dmg_mean": round(float(np.mean(agg[m]["p1_dmg"])), 4),
            "p1_steps_mean": round(float(np.mean(agg[m]["p1_steps"])), 2),
            "p1_fam_frag_ok_mean": round(float(np.mean(agg[m]["p1_fam_frag_ok"])), 4),
            "p1_heavy_cup_ok_mean": round(float(np.mean(agg[m]["p1_heavy_cup_ok"])), 4),
            "p1_push_rel_ok_mean": round(float(np.mean(agg[m]["p1_push_rel_ok"])), 4),
            "p1_side_int_ok_mean": round(float(np.mean(agg[m]["p1_side_int_ok"])), 4),
            "p1_peg_pos_ok_mean": round(float(np.mean(agg[m]["p1_peg_pos_ok"])), 4),
            "p1_peg_neg_ok_mean": round(float(np.mean(agg[m]["p1_peg_neg_ok"])), 4),
            "p2_ood_all_mean": round(float(np.mean(agg[m]["p2_ood_all"])), 4),
            "p2_ood_ecc_mean": round(float(np.mean(agg[m]["p2_ood_ecc"])), 4),
            "p2_ood_frag_mean": round(float(np.mean(agg[m]["p2_ood_frag"])), 4),
            "p2_ood_frag_dmg_mean": round(float(np.mean(agg[m]["p2_ood_frag_dmg"])), 4),
            "p2_ood_drawer_mean": round(float(np.mean(agg[m]["p2_ood_drawer"])), 4),
            "p2_ood_peg_mean": round(float(np.mean(agg[m]["p2_ood_peg"])), 4),
            "p2_ood_fam_gate_mean": round(float(np.mean(agg[m]["p2_ood_fam_gate"])), 4),
            "p2_ood_fam_peak_max": round(float(np.max(agg[m]["p2_ood_fam_peak"])), 4),
            "p3_disguise_mean": round(float(np.mean(agg[m]["p3_disguise"])), 4),
            "p4_xrep_drawer_pooled": round(dr_hits / dr_src, 4) if dr_src > 0 else None,
            "p4_xrep_drawer_hits_total": dr_hits,
            "p4_xrep_drawer_src_ok_total": dr_src,
            "p4_xrep_peg_pooled": round(pg_hits / pg_src, 4) if pg_src > 0 else None,
            "p4_xrep_peg_hits_total": pg_hits,
            "p4_xrep_peg_src_ok_total": pg_src,
            "p4_bifurc_drawer_l2_mean": round(float(np.mean(agg[m]["p4_bifurc_drawer_l2"])), 4),
            "p4_bifurc_peg_l2_mean": round(float(np.mean(agg[m]["p4_bifurc_peg_l2"])), 4),
            "p4_tact_freeze_h90_mean": round(float(np.mean(agg[m]["p4_tact_freeze_h90"])), 4),
            "p4_tact_freeze_dmg_mean": round(float(np.mean(agg[m]["p4_tact_freeze_dmg"])), 4),
            "p4_tact_freeze_drop_mean": round(float(np.mean(agg[m]["p4_tact_freeze_drop"])), 4),
            "p4_tact_freeze_act_l2_mean": round(float(np.mean(agg[m]["p4_tact_freeze_act_l2"])), 4),
            "p4_tact_freeze_frag_ok_mean": round(float(np.mean(agg[m]["p4_tact_freeze_frag_ok"])), 4),
            "p4_tact_freeze_push_ok_mean": round(float(np.mean(agg[m]["p4_tact_freeze_push_ok"])), 4),
            "p4_tact_freeze_side_ok_mean": round(float(np.mean(agg[m]["p4_tact_freeze_side_ok"])), 4),
            "p4_tact_freeze_peg_pos_ok_mean": round(float(np.mean(agg[m]["p4_tact_freeze_peg_pos_ok"])), 4),
            "p4_tact_freeze_peg_neg_ok_mean": round(float(np.mean(agg[m]["p4_tact_freeze_peg_neg_ok"])), 4),
            "p95_ms_mean": round(float(np.mean(agg[m]["p95_ms"])), 3),
            "buf_after_sleep_max": int(np.max(agg[m]["buf_after_sleep"])),
            "rem_dreams_mean": round(float(np.mean(agg[m]["rem_dreams"])), 2),
        }

    payload = {
        "benchmark": "Phase5C_V26_PoseFree_JointBalanced_NaturalPhysics_10Stage_5Seed",
        "sensory_boundary": "hardware_tactile_transducers_and_opaque_rgbd_plus_task_cue_and_dmg_fb_pose_free",
        "torch_version": str(torch.__version__),
        "torch_num_threads": int(torch.get_num_threads()),
        "seeds": list(seeds),
        "ast_contracts": _check_ast_contracts(),
        "neuromod_checkpoint": str(ckpt_path),
        "neuromod_provenance": ckpt.get("provenance", {}),
        "total_time_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "per_seed": per_seed_records,
    }
    out_file = pathlib.Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 5C (V2.6) 5-SEED SUMMARY ({payload['total_time_sec']:.1f}s) ===")
    print(json.dumps({"ast_contracts": payload["ast_contracts"], "summary": summary}, indent=2))
    print(f"Saved -> {out_file}")
    return payload


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="results/embodied_v2/v26_recurrent_neuromod.pt")
    parser.add_argument("--out", type=str, default="results/embodied_v2/v26_dexterous_benchmark_results.json")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[8100, 8101, 8102, 8103, 8104])
    args = parser.parse_args()
    run_benchmark(seeds=tuple(args.seeds), ckpt_path=args.ckpt, out_path=args.out, threads=args.threads)

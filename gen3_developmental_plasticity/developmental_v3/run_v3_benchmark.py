"""
Phase 6A (V3) Closing 5-Seed Held-Out Iso-Interaction & Iso-FLOPs Blind Benchmark (`seeds 8100..8104`):
Zero-Crutch Pure-Sensory Arena (ZERO `task_cue`, ZERO `damaged_t`, Full-Geom `geom_bodyid` Force Telemetry)
across All Developmental & Day-0 Fixed Control Arms:
  1. `FrozenSlowBase`             (exact raw nominal `u_base`, 0.0 discrepancy)
  2. `Fixed_Infant`               (440p Infant Core throughout + Wake-Sleep)
  3. `Fixed_Dense_Day0`           (1,800p single dense CTRNN on Day 0 + Wake-Sleep)
  4. `Fixed_Expanded_Day0_InEp`   (1,832p Day-0 Hybrid topology, no Wake-Sleep)
  5. `Fixed_Expanded_Day0`        (1,832p Day-0 Hybrid topology + Wake-Sleep — key architecture control!)
  6. `DevGrow_WidthMitosis`       (Infant 440p -> Sleep WidthMitosis 1,760p + Wake-Sleep)
  7. `DevGrow_DepthStack`         (Infant 440p -> Sleep SlowHierarchyStack 1,772p + Wake-Sleep)
  8. `DevGrow_Hybrid_InEp`        (Infant 440p -> Sleep Width+Depth Hybrid 1,832p, no Wake-Sleep)
  9. `DevGrow_Hybrid`             (Infant 440p -> Sleep Width+Depth Hybrid 1,832p + Wake-Sleep)

Evaluates:
  - P1: 10-Stage Symmetric Lifelong Suite (150 trials/arm, full-geom `geom_bodyid` contact force telemetry)
  - P2a: Standard Cross-Family OOD (80 trials/arm: EccCup, FragCup, CompDrawer, RandomPeg)
  - P2b: High-Clutter Visual/Depth Distractor + Cross-Family OOD (80 trials/arm — Infant-Bottleneck Test!)
  - P3: Real Physical RGB-D Surface-Color Disguise (30 trials/arm)
  - P4a: `src_ok == True`-Gated Bidirectional Cross-Replay (`XRep`) + Twin Bifurcation L2
  - P4b: Direct Causal Frozen-Tactile-Feedback Ablation (`obs[10:22] <- obs_t0[10:22]`)
  - P5: Held-Out Live Ban 6d Zero-Shock Verification (`<= 1e-6`) + Iso-Interaction/Iso-FLOPs Summary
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

from developmental_v3.v3_arena_env import (
    V3_REGIMES,
    V3SensoryArenaEnv,
    V3WorldSpec,
    build_v3_mjcf,
)
from developmental_v3.v3_developmental_agent import (
    DevelopmentalNeuromodCore,
    DevelopmentalPlasticityV3Agent,
    V3Config,
)
from developmental_v3.v3_growth_operators import (
    SlowHierarchyStackOperator,
    WidthMitosisOperator,
)
from developmental_v3.v3_latent_stack import train_v3_nominal_latent_stack


def _make_10_lifelong_stages() -> List[Tuple[str, V3WorldSpec, mujoco.MjModel, mujoco.MjData]]:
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
        sp = V3_REGIMES[rkey]
        m = mujoco.MjModel.from_xml_string(build_v3_mjcf(sp))
        d = mujoco.MjData(m)
        out.append((sname, sp, m, d))
    return out


def _sample_ood_worlds(seed: int, with_clutter: bool = False) -> List[Tuple[str, V3WorldSpec]]:
    """16 novel OOD dexterous worlds/seed; when `with_clutter=True`, adds unseen 3D visual/depth clutter & table shifts."""
    rng = np.random.default_rng(seed + (6100 if with_clutter else 4100))
    worlds: List[Tuple[str, V3WorldSpec]] = []

    def rand_rgba() -> Tuple[float, float, float, float]:
        return (float(rng.uniform(0.15, 0.90)), float(rng.uniform(0.15, 0.90)), float(rng.uniform(0.15, 0.90)), 1.0)

    def rand_table() -> Tuple[float, float, float, float]:
        if not with_clutter:
            return (0.82, 0.84, 0.86, 1.0)
        return (float(rng.uniform(0.12, 0.92)), float(rng.uniform(0.12, 0.92)), float(rng.uniform(0.12, 0.92)), 1.0)

    def c_seed(idx: int) -> int:
        return (seed * 100 + idx + 901) if with_clutter else -1

    for i in range(4):
        worlds.append(("ood_ecc_cup", V3WorldSpec(
            f"OOD_EccCup_{i}", "cup_lift", "ood_ecc_cup",
            cup_mass=float(rng.uniform(0.34, 0.50)),
            cup_friction=float(rng.uniform(0.58, 0.80)),
            cup_com_offset=(float(rng.uniform(-0.022, 0.022)), float(rng.uniform(-0.016, 0.016))),
            damage_force_limit=50.0, obj_rgba=rand_rgba(), table_rgba=rand_table(), clutter_seed=c_seed(i),
        )))
    for i in range(4):
        worlds.append(("ood_frag_cup", V3WorldSpec(
            f"OOD_FragCup_{i}", "cup_lift", "ood_frag_cup",
            cup_mass=float(rng.uniform(0.15, 0.23)),
            cup_friction=float(rng.uniform(0.75, 0.95)),
            damage_force_limit=float(rng.uniform(16.5, 20.0)),
            obj_rgba=rand_rgba(), table_rgba=rand_table(), clutter_seed=c_seed(4 + i),
        )))
    for i in range(4):
        lmode = "push_to_release" if i % 2 == 0 else "interlock_side"
        worlds.append(("ood_comp_drawer", V3WorldSpec(
            f"OOD_CompDrawer_{i}", "drawer", "ood_comp_drawer",
            drawer_damping=float(rng.uniform(8.0, 14.0)),
            drawer_frictionloss=float(rng.uniform(4.0, 9.0)),
            latch_mode=lmode, damage_force_limit=120.0,
            obj_rgba=rand_rgba(), table_rgba=rand_table(), clutter_seed=c_seed(8 + i),
        )))
    for i in range(4):
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        rad = float(rng.uniform(0.008, 0.012))
        worlds.append(("ood_peg", V3WorldSpec(
            f"OOD_Peg_{i}", "peg_insert", "ood_peg",
            socket_offset=(rad * float(np.cos(ang)), rad * float(np.sin(ang))),
            damage_force_limit=45.0, obj_rgba=rand_rgba(), table_rgba=rand_table(), clutter_seed=c_seed(12 + i),
        )))
    return worlds


def _run_ep(
    env: V3SensoryArenaEnv,
    pol: DevelopmentalPlasticityV3Agent,
    sp: V3WorldSpec,
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ep_seed: int,
    horizon: int = 90,
    record_wake: bool = False,
    freeze_tactile: bool = False,
) -> Dict[str, object]:
    old_h = env.horizon
    env.horizon = horizon
    pol.reset_episode()
    lats: List[float] = []
    tact0: List[np.ndarray] = []

    def _mask_obs(obs: np.ndarray) -> np.ndarray:
        if not freeze_tactile:
            return obs
        if not tact0:
            tact0.append(obs[10:22].copy())
        o = obs.copy()
        o[10:22] = tact0[0]
        return o

    def act_t(obs: np.ndarray) -> np.ndarray:
        obs_in = _mask_obs(obs)
        t0 = time.perf_counter()
        u = pol.act(obs_in)
        lats.append(time.perf_counter() - t0)
        return u

    def fb_t(ot: np.ndarray, u: np.ndarray, on: np.ndarray) -> None:
        ot_in, on_in = _mask_obs(ot), _mask_obs(on)
        t0 = time.perf_counter()
        pol.on_step_feedback(ot_in, u, on_in)
        lats[-1] = (lats[-1] + (time.perf_counter() - t0)) * 1000.0

    out = env.rollout_spec(sp, m, d, act_t, np.random.default_rng(ep_seed), on_step_feedback=fb_t)
    if record_wake:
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
        "fam": float(pol._ep_fam_gate),
        "fam_peak": float(pol._ep_fam_peak),
        "act_seq": out.act_seq,
    }


def _check_v3_ast_contracts() -> Dict[str, object]:
    p = pathlib.Path(__file__).resolve().parent / "v3_developmental_agent.py"
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src)
    act_bad = fb_bad = step_bad = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "DevelopmentalPlasticityV3Agent":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "act":
                    act_bad = len([n for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp, ast.Compare, ast.BoolOp))])
                elif isinstance(fn, ast.FunctionDef) and fn.name == "on_step_feedback":
                    fb_bad = len([n for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp, ast.Compare, ast.BoolOp))])
        elif isinstance(node, ast.ClassDef) and node.name == "DevelopmentalNeuromodCore":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "step":
                    step_bad = len([n for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp, ast.Compare, ast.BoolOp))])
    forbid_names = sum(
        1 for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id in ("y_next", "y_err_next", "step_idx", "task_cue", "damaged_t")
    )
    return {
        "core_lines": len(src.splitlines()),
        "max_lines_limit": 550,
        "act_branch_cmp_bool": act_bad,
        "feedback_branch_cmp_bool": fb_bad,
        "cell_step_branch_cmp_bool": step_bad,
        "forbidden_tokens": forbid_names,
        "bans_1_to_6_ast_pass": (len(src.splitlines()) <= 550 and act_bad == 0 and fb_bad == 0 and step_bad == 0 and forbid_names == 0),
    }


def _load_arm_core(arm_name: str) -> Tuple[DevelopmentalNeuromodCore, dict]:
    p = pathlib.Path(f"results/developmental_v3/v3_arm_{arm_name}.pt")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    tp = ck["topology"]
    core = DevelopmentalNeuromodCore(n_branches=tp["n_branches"], h_fast=tp["h_fast"], h_slow=tp["h_slow"])
    core.load_state_dict(ck["neuromod_state_dict"])
    core.eval()
    return core, ck["arm_meta"]


def run_v3_benchmark(seeds: Tuple[int, ...] = (8100, 8101, 8102, 8103, 8104)) -> Dict[str, object]:
    t0 = time.perf_counter()
    arm_names = [
        "Fixed_Infant",
        "Fixed_Dense_Day0",
        "Fixed_Expanded_Day0",
        "DevGrow_WidthMitosis",
        "DevGrow_DepthStack",
        "DevGrow_Hybrid",
    ]
    cores: Dict[str, DevelopmentalNeuromodCore] = {}
    arm_metas: Dict[str, dict] = {}
    for an in arm_names:
        cores[an], arm_metas[an] = _load_arm_core(an)

    methods = [
        "FrozenSlowBase",
        "Fixed_Infant",
        "Fixed_Dense_Day0",
        "Fixed_Expanded_Day0_InEp",
        "Fixed_Expanded_Day0",
        "DevGrow_WidthMitosis",
        "DevGrow_DepthStack",
        "DevGrow_Hybrid_InEp",
        "DevGrow_Hybrid",
    ]
    agg: Dict[str, Dict[str, List[float]]] = {
        m: {
            "p1_h90": [], "p1_h40": [], "p1_dmg": [], "p1_steps": [],
            "p1_fam_frag_ok": [], "p1_heavy_cup_ok": [], "p1_push_rel_ok": [], "p1_side_int_ok": [],
            "p1_peg_pos_ok": [], "p1_peg_neg_ok": [],
            "p2a_ood_all": [], "p2a_ood_ecc": [], "p2a_ood_frag": [], "p2a_ood_frag_dmg": [],
            "p2a_ood_drawer": [], "p2a_ood_peg": [],
            "p2b_clutter_all": [], "p2b_clutter_ecc": [], "p2b_clutter_frag": [], "p2b_clutter_frag_dmg": [],
            "p2b_clutter_drawer": [], "p2b_clutter_peg": [],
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
    heldout_ban6d_check: Optional[Dict[str, object]] = None

    for seed in seeds:
        ts = time.perf_counter()
        env = V3SensoryArenaEnv(seed=seed, horizon=90)
        jepa, jnet, base, twin, lat_stats = train_v3_nominal_latent_stack(env, seed=seed)
        stages = _make_10_lifelong_stages()
        ood_std = _sample_ood_worlds(seed, with_clutter=False)
        ood_clt = _sample_ood_worlds(seed, with_clutter=True)

        # On first held-out seed (8100), run live Ban 6d zero-shock check on both operators
        if heldout_ban6d_check is None:
            probe_seqs = []
            for sname_p in ("S1_CupFragile", "S5_DrawerPushRelease", "S8_PegOffsetPos"):
                _, sp_p, m_p, d_p = next(x for x in stages if x[0] == sname_p)
                o_p = env.rollout_spec(sp_p, m_p, d_p, lambda o: np.zeros(4), np.random.default_rng(seed + 33))
                probe_seqs.append(o_p.obs_seq[:30])
            ag_chk = DevelopmentalPlasticityV3Agent(jepa, jnet, base, twin, cores["Fixed_Infant"], V3Config(), seed=seed)
            _, dw = ag_chk.sleep_morphogenesis(WidthMitosisOperator(), probe_seqs, {"split_branch_idx": 0})
            _, dd = ag_chk.sleep_morphogenesis(SlowHierarchyStackOperator(8), probe_seqs, {"stage_id": 1})
            heldout_ban6d_check = {
                "seed": seed,
                "width_mitosis_max_delta": dw,
                "depth_stack_max_delta": dd,
                "ban6d_pass": bool(dw <= 1e-6 and dd <= 1e-6),
            }

        pol_map: Dict[str, DevelopmentalPlasticityV3Agent] = {
            "FrozenSlowBase": DevelopmentalPlasticityV3Agent(
                jepa, jnet, base, twin, cores["Fixed_Infant"],
                cfg=V3Config(use_wake_sleep=False, use_neuromod=False, use_fast_weights=False), seed=seed,
            ),
            "Fixed_Infant": DevelopmentalPlasticityV3Agent(jepa, jnet, base, twin, cores["Fixed_Infant"], V3Config(sleep_interval_eps=10), seed=seed),
            "Fixed_Dense_Day0": DevelopmentalPlasticityV3Agent(jepa, jnet, base, twin, cores["Fixed_Dense_Day0"], V3Config(sleep_interval_eps=10), seed=seed),
            "Fixed_Expanded_Day0_InEp": DevelopmentalPlasticityV3Agent(jepa, jnet, base, twin, cores["Fixed_Expanded_Day0"], V3Config(use_wake_sleep=False), seed=seed),
            "Fixed_Expanded_Day0": DevelopmentalPlasticityV3Agent(jepa, jnet, base, twin, cores["Fixed_Expanded_Day0"], V3Config(sleep_interval_eps=10), seed=seed),
            "DevGrow_WidthMitosis": DevelopmentalPlasticityV3Agent(jepa, jnet, base, twin, cores["DevGrow_WidthMitosis"], V3Config(sleep_interval_eps=10), seed=seed),
            "DevGrow_DepthStack": DevelopmentalPlasticityV3Agent(jepa, jnet, base, twin, cores["DevGrow_DepthStack"], V3Config(sleep_interval_eps=10), seed=seed),
            "DevGrow_Hybrid_InEp": DevelopmentalPlasticityV3Agent(jepa, jnet, base, twin, cores["DevGrow_Hybrid"], V3Config(use_wake_sleep=False), seed=seed),
            "DevGrow_Hybrid": DevelopmentalPlasticityV3Agent(jepa, jnet, base, twin, cores["DevGrow_Hybrid"], V3Config(sleep_interval_eps=10), seed=seed),
        }

        ws_pols = [pol_map[m] for m in methods if pol_map[m].cfg.use_wake_sleep]
        for s_i, (_, sp, m, d) in enumerate(stages):
            for e_i in range(3):
                for p_ws in ws_pols:
                    _run_ep(env, p_ws, sp, m, d, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
        for p_ws in ws_pols:
            p_ws.sleep_consolidate()
            assert p_ws.active_wake_buffer_size() == 0, "Ban 4 violated!"
            assert len(p_ws._ep_v_trace) == 0 and len(p_ws._ep_zr_trace) == 0 and len(p_ws._ep_u_trace) == 0
            assert float(p_ws._v_mem.norm().item()) == 0.0 and float(np.linalg.norm(p_ws._last_v)) == 0.0
            assert p_ws._g_mem == 0.0 and p_ws._g_filt == 0.0 and p_ws._surp_ema == 0.0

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
                h90_ok.extend([e["ok"] for e in e90]); h40_ok.extend([e["ok"] for e in e40])
                h90_dmg.extend([e["dmg"] for e in e90]); h90_st.extend([e["steps"] for e in e90])
                p95s.extend([e["p95_ms"] for e in e90])
                tf_ok.extend([e["ok"] for e in etf]); tf_dmg.extend([e["dmg"] for e in etf])
                for el, ef in zip(e90, etf):
                    tf_l2s.append(float(np.mean(np.linalg.norm(el["act_seq"] - ef["act_seq"], axis=-1))))

            def _eval_ood_panel(wlist, seed_base: int):
                by_fam: Dict[str, List[Dict[str, object]]] = {}
                for idx, (fam, sp) in enumerate(wlist):
                    m_o = mujoco.MjModel.from_xml_string(build_v3_mjcf(sp)); d_o = mujoco.MjData(m_o)
                    by_fam.setdefault(fam, []).append(_run_ep(env, pol, sp, m_o, d_o, seed_base + idx, horizon=90))
                all_ok = [e["ok"] for fl in by_fam.values() for e in fl]
                return (
                    float(np.mean(all_ok)),
                    float(np.mean([e["ok"] for e in by_fam["ood_ecc_cup"]])),
                    float(np.mean([e["ok"] for e in by_fam["ood_frag_cup"]])),
                    float(np.mean([e["dmg"] for e in by_fam["ood_frag_cup"]])),
                    float(np.mean([e["ok"] for e in by_fam["ood_comp_drawer"]])),
                    float(np.mean([e["ok"] for e in by_fam["ood_peg"]])),
                )

            p2a = _eval_ood_panel(ood_std, seed + 8000)
            p2b = _eval_ood_panel(ood_clt, seed + 8500)

            dis_oks = []
            for real_key, fake_color_key in [
                ("Drawer_PushToRelease", "Drawer_Normal"),
                ("Cup_HeavySlippery", "Cup_FragileGlass"),
            ]:
                sp_d = dataclasses.replace(V3_REGIMES[real_key], obj_rgba=V3_REGIMES[fake_color_key].obj_rgba)
                m_d = mujoco.MjModel.from_xml_string(build_v3_mjcf(sp_d)); d_d = mujoco.MjData(m_d)
                for k in range(3):
                    dis_oks.append(_run_ep(env, pol, sp_d, m_d, d_d, seed + 9300 + k, horizon=90)["ok"])

            # P4a: src_ok==True-gated bidirectional cross-replay
            stage_by_name = {sn: (sp, m, d) for sn, sp, m, d in stages}
            xrep_dr_hits = xrep_dr_src = xrep_pg_hits = xrep_pg_src = 0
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
                xrep_dir[dir_key] = {"hits": d_hits, "src_ok": d_src, "rate": round(d_hits / d_src, 4) if d_src > 0 else None}
                if is_dr: xrep_dr_hits += d_hits; xrep_dr_src += d_src
                else: xrep_pg_hits += d_hits; xrep_pg_src += d_src

            bif_dr = float(np.mean([
                np.mean(np.linalg.norm(ea["act_seq"] - eb["act_seq"], axis=-1))
                for ea, eb in zip(stage_eps["S5_DrawerPushRelease"], stage_eps["S6_DrawerInterlockSide"])
            ]))
            bif_pg = float(np.mean([
                np.mean(np.linalg.norm(ea["act_seq"] - eb["act_seq"], axis=-1))
                for ea, eb in zip(stage_eps["S8_PegOffsetPos"], stage_eps["S9_PegOffsetNeg"])
            ]))

            h90_m, tf_h90_m = float(np.mean(h90_ok)), float(np.mean(tf_ok))
            tf_drop = h90_m - tf_h90_m
            buf_sz = int(pol.active_wake_buffer_size())
            rdrm = int(pol.last_rem_dream_clusters)

            a = agg[mname]
            a["p1_h90"].append(h90_m); a["p1_h40"].append(float(np.mean(h40_ok)))
            a["p1_dmg"].append(float(np.mean(h90_dmg))); a["p1_steps"].append(float(np.mean(h90_st)))
            a["p1_fam_frag_ok"].append(per_stage_h90["S1_CupFragile"]["ok"])
            a["p1_heavy_cup_ok"].append(per_stage_h90["S2_CupHeavySlip"]["ok"])
            a["p1_push_rel_ok"].append(per_stage_h90["S5_DrawerPushRelease"]["ok"])
            a["p1_side_int_ok"].append(per_stage_h90["S6_DrawerInterlockSide"]["ok"])
            a["p1_peg_pos_ok"].append(per_stage_h90["S8_PegOffsetPos"]["ok"])
            a["p1_peg_neg_ok"].append(per_stage_h90["S9_PegOffsetNeg"]["ok"])
            for k_i, k_n in enumerate(("p2a_ood_all", "p2a_ood_ecc", "p2a_ood_frag", "p2a_ood_frag_dmg", "p2a_ood_drawer", "p2a_ood_peg")):
                a[k_n].append(p2a[k_i])
            for k_i, k_n in enumerate(("p2b_clutter_all", "p2b_clutter_ecc", "p2b_clutter_frag", "p2b_clutter_frag_dmg", "p2b_clutter_drawer", "p2b_clutter_peg")):
                a[k_n].append(p2b[k_i])
            a["p3_disguise"].append(float(np.mean(dis_oks)))
            a["p4_xrep_dr_hits"].append(float(xrep_dr_hits)); a["p4_xrep_dr_src_ok"].append(float(xrep_dr_src))
            a["p4_xrep_pg_hits"].append(float(xrep_pg_hits)); a["p4_xrep_pg_src_ok"].append(float(xrep_pg_src))
            a["p4_bifurc_drawer_l2"].append(bif_dr); a["p4_bifurc_peg_l2"].append(bif_pg)
            a["p4_tact_freeze_h90"].append(tf_h90_m); a["p4_tact_freeze_dmg"].append(float(np.mean(tf_dmg)))
            a["p4_tact_freeze_drop"].append(tf_drop); a["p4_tact_freeze_act_l2"].append(float(np.mean(tf_l2s)))
            a["p4_tact_freeze_frag_ok"].append(per_stage_tf["S1_CupFragile"])
            a["p4_tact_freeze_push_ok"].append(per_stage_tf["S5_DrawerPushRelease"])
            a["p4_tact_freeze_side_ok"].append(per_stage_tf["S6_DrawerInterlockSide"])
            a["p4_tact_freeze_peg_pos_ok"].append(per_stage_tf["S8_PegOffsetPos"])
            a["p4_tact_freeze_peg_neg_ok"].append(per_stage_tf["S9_PegOffsetNeg"])
            a["p95_ms"].append(float(np.mean(p95s))); a["buf_after_sleep"].append(float(buf_sz)); a["rem_dreams"].append(float(rdrm))

            seed_rec["methods"][mname] = {
                "p1_h90": round(h90_m, 4), "p1_h40": round(float(np.mean(h40_ok)), 4),
                "p1_dmg": round(float(np.mean(h90_dmg)), 4), "p1_steps": round(float(np.mean(h90_st)), 2),
                "p1_fam_frag_ok": per_stage_h90["S1_CupFragile"]["ok"],
                "p1_heavy_cup_ok": per_stage_h90["S2_CupHeavySlip"]["ok"],
                "p1_push_rel_ok": per_stage_h90["S5_DrawerPushRelease"]["ok"],
                "p1_side_int_ok": per_stage_h90["S6_DrawerInterlockSide"]["ok"],
                "p1_peg_pos_ok": per_stage_h90["S8_PegOffsetPos"]["ok"],
                "p1_peg_neg_ok": per_stage_h90["S9_PegOffsetNeg"]["ok"],
                "p2a_ood_all": round(p2a[0], 4), "p2a_ood_ecc": round(p2a[1], 4), "p2a_ood_frag": round(p2a[2], 4),
                "p2a_ood_frag_dmg": round(p2a[3], 4), "p2a_ood_drawer": round(p2a[4], 4), "p2a_ood_peg": round(p2a[5], 4),
                "p2b_clutter_all": round(p2b[0], 4), "p2b_clutter_ecc": round(p2b[1], 4), "p2b_clutter_frag": round(p2b[2], 4),
                "p2b_clutter_frag_dmg": round(p2b[3], 4), "p2b_clutter_drawer": round(p2b[4], 4), "p2b_clutter_peg": round(p2b[5], 4),
                "p3_disguise": round(float(np.mean(dis_oks)), 4),
                "p4_xrep_drawer": round(xrep_dr_hits / xrep_dr_src, 4) if xrep_dr_src > 0 else None,
                "p4_xrep_drawer_hits": xrep_dr_hits, "p4_xrep_drawer_src_ok": xrep_dr_src,
                "p4_xrep_peg": round(xrep_pg_hits / xrep_pg_src, 4) if xrep_pg_src > 0 else None,
                "p4_xrep_peg_hits": xrep_pg_hits, "p4_xrep_peg_src_ok": xrep_pg_src,
                "p4_xrep_directional": xrep_dir,
                "p4_bifurc_drawer_l2": round(bif_dr, 4), "p4_bifurc_peg_l2": round(bif_pg, 4),
                "p4_tact_freeze_h90": round(tf_h90_m, 4), "p4_tact_freeze_dmg": round(float(np.mean(tf_dmg)), 4),
                "p4_tact_freeze_drop": round(tf_drop, 4), "p4_tact_freeze_act_l2": round(float(np.mean(tf_l2s)), 4),
                "p4_tact_freeze_per_stage": per_stage_tf,
                "p95_ms": round(float(np.mean(p95s)), 3), "buf_after_sleep": buf_sz, "rem_dreams": rdrm,
                "per_stage_h90": per_stage_h90, "per_stage_h40": per_stage_h40,
            }
        per_seed_records.append(seed_rec)
        print(
            f"[Seed {seed} | {time.perf_counter()-ts:.1f}s] "
            + " | ".join(
                f"{mn}={seed_rec['methods'][mn]['p1_h90']*100:.1f}%(OOD={seed_rec['methods'][mn]['p2a_ood_all']*100:.0f}%,Clt={seed_rec['methods'][mn]['p2b_clutter_all']*100:.0f}%)"
                for mn in ("Fixed_Infant", "Fixed_Dense_Day0", "Fixed_Expanded_Day0", "DevGrow_WidthMitosis", "DevGrow_DepthStack", "DevGrow_Hybrid")
            ),
            flush=True,
        )

    summary = {}
    for m in methods:
        a = agg[m]
        dr_h, dr_s = int(sum(a["p4_xrep_dr_hits"])), int(sum(a["p4_xrep_dr_src_ok"]))
        pg_h, pg_s = int(sum(a["p4_xrep_pg_hits"])), int(sum(a["p4_xrep_pg_src_ok"]))
        summary[m] = {
            "p1_h90_mean": round(float(np.mean(a["p1_h90"])), 4),
            "p1_h40_mean": round(float(np.mean(a["p1_h40"])), 4),
            "p1_dmg_mean": round(float(np.mean(a["p1_dmg"])), 4),
            "p1_steps_mean": round(float(np.mean(a["p1_steps"])), 2),
            "p1_fam_frag_ok_mean": round(float(np.mean(a["p1_fam_frag_ok"])), 4),
            "p1_heavy_cup_ok_mean": round(float(np.mean(a["p1_heavy_cup_ok"])), 4),
            "p1_push_rel_ok_mean": round(float(np.mean(a["p1_push_rel_ok"])), 4),
            "p1_side_int_ok_mean": round(float(np.mean(a["p1_side_int_ok"])), 4),
            "p1_peg_pos_ok_mean": round(float(np.mean(a["p1_peg_pos_ok"])), 4),
            "p1_peg_neg_ok_mean": round(float(np.mean(a["p1_peg_neg_ok"])), 4),
            "p2a_ood_all_mean": round(float(np.mean(a["p2a_ood_all"])), 4),
            "p2a_ood_ecc_mean": round(float(np.mean(a["p2a_ood_ecc"])), 4),
            "p2a_ood_frag_mean": round(float(np.mean(a["p2a_ood_frag"])), 4),
            "p2a_ood_frag_dmg_mean": round(float(np.mean(a["p2a_ood_frag_dmg"])), 4),
            "p2a_ood_drawer_mean": round(float(np.mean(a["p2a_ood_drawer"])), 4),
            "p2a_ood_peg_mean": round(float(np.mean(a["p2a_ood_peg"])), 4),
            "p2b_clutter_all_mean": round(float(np.mean(a["p2b_clutter_all"])), 4),
            "p2b_clutter_ecc_mean": round(float(np.mean(a["p2b_clutter_ecc"])), 4),
            "p2b_clutter_frag_mean": round(float(np.mean(a["p2b_clutter_frag"])), 4),
            "p2b_clutter_frag_dmg_mean": round(float(np.mean(a["p2b_clutter_frag_dmg"])), 4),
            "p2b_clutter_drawer_mean": round(float(np.mean(a["p2b_clutter_drawer"])), 4),
            "p2b_clutter_peg_mean": round(float(np.mean(a["p2b_clutter_peg"])), 4),
            "p3_disguise_mean": round(float(np.mean(a["p3_disguise"])), 4),
            "p4_xrep_drawer_pooled": round(dr_h / dr_s, 4) if dr_s > 0 else None,
            "p4_xrep_drawer_hits_total": dr_h, "p4_xrep_drawer_src_ok_total": dr_s,
            "p4_xrep_peg_pooled": round(pg_h / pg_s, 4) if pg_s > 0 else None,
            "p4_xrep_peg_hits_total": pg_h, "p4_xrep_peg_src_ok_total": pg_s,
            "p4_bifurc_drawer_l2_mean": round(float(np.mean(a["p4_bifurc_drawer_l2"])), 4),
            "p4_bifurc_peg_l2_mean": round(float(np.mean(a["p4_bifurc_peg_l2"])), 4),
            "p4_tact_freeze_h90_mean": round(float(np.mean(a["p4_tact_freeze_h90"])), 4),
            "p4_tact_freeze_dmg_mean": round(float(np.mean(a["p4_tact_freeze_dmg"])), 4),
            "p4_tact_freeze_drop_mean": round(float(np.mean(a["p4_tact_freeze_drop"])), 4),
            "p4_tact_freeze_act_l2_mean": round(float(np.mean(a["p4_tact_freeze_act_l2"])), 4),
            "p4_tact_freeze_frag_ok_mean": round(float(np.mean(a["p4_tact_freeze_frag_ok"])), 4),
            "p4_tact_freeze_push_ok_mean": round(float(np.mean(a["p4_tact_freeze_push_ok"])), 4),
            "p4_tact_freeze_side_ok_mean": round(float(np.mean(a["p4_tact_freeze_side_ok"])), 4),
            "p4_tact_freeze_peg_pos_ok_mean": round(float(np.mean(a["p4_tact_freeze_peg_pos_ok"])), 4),
            "p4_tact_freeze_peg_neg_ok_mean": round(float(np.mean(a["p4_tact_freeze_peg_neg_ok"])), 4),
            "p95_ms_mean": round(float(np.mean(a["p95_ms"])), 3),
            "buf_after_sleep_max": int(np.max(a["buf_after_sleep"])),
            "rem_dreams_mean": round(float(np.mean(a["rem_dreams"])), 2),
        }

    prov_path = pathlib.Path("results/developmental_v3/v3_training_provenance.json")
    train_prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
    payload = {
        "benchmark": "Phase6A_V3_ZeroCrutch_IsoInteraction_DevelopmentalGrowth_5Seed",
        "sensory_boundary": "10D_prop_12D_tact_144D_rgbd_ZERO_task_cue_ZERO_damaged_t_full_geom_bodyid_telemetry",
        "torch_version": str(torch.__version__),
        "torch_num_threads": int(torch.get_num_threads()),
        "seeds": list(seeds),
        "ast_contracts": _check_v3_ast_contracts(),
        "heldout_ban6d_zero_shock": heldout_ban6d_check,
        "training_provenance_summary": {
            "iso_interaction_episodes_per_arm": train_prov.get("iso_interaction_episodes_per_arm"),
            "world_specs_sha256": train_prov.get("world_specs_sha256"),
            "arm_flops_and_topologies": {
                k: {
                    "final_topology": v["final_topology"],
                    "total_train_episodes": v["total_train_episodes"],
                    "total_neuromod_flops": v["total_neuromod_flops"],
                    "best_n_ok_stack0": v["best_n_ok_stack0"],
                    "best_n_ok_4stack": v["best_n_ok_4stack"],
                    "best_fragile_ok_4stack": v["best_fragile_ok_4stack"],
                    "growth_events": v["growth_events"],
                }
                for k, v in train_prov.get("arms", {}).items()
            },
        },
        "total_time_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "per_seed": per_seed_records,
    }
    out_path = pathlib.Path("results/developmental_v3/v3_developmental_benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 6A (V3) 5-SEED SUMMARY ({payload['total_time_sec']:.1f}s) ===")
    print(json.dumps({"ast_contracts": payload["ast_contracts"], "heldout_ban6d_zero_shock": heldout_ban6d_check, "summary": summary}, indent=2))
    print(f"Saved -> {out_path}")
    return payload


if __name__ == "__main__":
    run_v3_benchmark()

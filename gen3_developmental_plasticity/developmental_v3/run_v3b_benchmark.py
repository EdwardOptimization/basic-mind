"""
Phase 6A-bis (V3b) Multi-Seed Held-Out Blind Benchmark with Paired-Physics Clutter A/B
(`developmental_plasticity_v3/run_v3b_benchmark.py`).

Evaluates ALL 7 arms across 2 independent training seeds (`9200, 9300`) on 5 sealed held-out
test seeds (`8100..8104`), reporting per-train-seed metrics AND multi-seed mean ± std:
  - `FrozenSlowBase`
  - `Fixed_Infant` (440p)
  - `Fixed_Dense_Day0` (1,800p)
  - `Fixed_Expanded_Day0` (1,832p Day-0 Hybrid topology)
  - `DevGrow_WidthMitosis` (440p -> 1,760p, parent_stiff=0.22)
  - `DevGrow_DepthStack` (440p -> 1,772p, parent_stiff=0.22)
  - `DevGrow_Hybrid_NoStiff` (440p -> 1,832p, plast_mask=1.0 — zero-confounder pure growth control!)
  - `DevGrow_Hybrid` (440p -> 1,832p, parent_stiff=0.22)

Key Phase 6A-bis upgrades:
  - Paired-Physics Clutter A/B (`P2a_Clean` vs `P2b_Clutter_Paired`): IDENTICAL 16 OOD physical worlds
    and IDENTICAL MuJoCo reset seeds per test seed, differing ONLY in `clutter_seed >= 0` + `table_rgba`!
  - Reports exact paired causal `p2_clutter_delta = P2b - P2a` and `p2_clutter_act_l2`.
  - Retains full `geom_bodyid` Ban 6c telemetry, `src_ok`-gated `P4a XRep`, and `obs[10:22]` `P4b` ablation.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import time
from typing import Dict, List, Tuple
import mujoco
import numpy as np
import torch

from developmental_v3.run_v3_benchmark import (
    _check_v3_ast_contracts,
    _make_10_lifelong_stages,
    _run_ep,
)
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
from developmental_v3.v3_latent_stack import train_v3_nominal_latent_stack


def _sample_paired_ood_worlds(seed: int) -> Tuple[List[Tuple[str, V3WorldSpec]], List[Tuple[str, V3WorldSpec]]]:
    """
    Returns `(clean_worlds, paired_clutter_worlds)` with 100% IDENTICAL physical mechanics and object RGBA;
    `paired_clutter_worlds` differs ONLY by non-contact background 3D clutter boxes (`clutter_seed >= 0`)
    and randomized `table_rgba`!
    """
    rng = np.random.default_rng(seed + 4100)
    rng_c = np.random.default_rng(seed + 6100)
    clean: List[Tuple[str, V3WorldSpec]] = []
    clutt: List[Tuple[str, V3WorldSpec]] = []

    def rand_rgba() -> Tuple[float, float, float, float]:
        return (float(rng.uniform(0.15, 0.90)), float(rng.uniform(0.15, 0.90)), float(rng.uniform(0.15, 0.90)), 1.0)

    def rand_table() -> Tuple[float, float, float, float]:
        return (float(rng_c.uniform(0.12, 0.92)), float(rng_c.uniform(0.12, 0.92)), float(rng_c.uniform(0.12, 0.92)), 1.0)

    def _add(fam: str, sp: V3WorldSpec, idx: int) -> None:
        clean.append((fam, sp))
        clutt.append((fam, dataclasses.replace(sp, table_rgba=rand_table(), clutter_seed=seed * 100 + idx + 901)))

    for i in range(4):
        _add("ood_ecc_cup", V3WorldSpec(
            f"OOD_EccCup_{i}", "cup_lift", "ood_ecc_cup",
            cup_mass=float(rng.uniform(0.34, 0.50)), cup_friction=float(rng.uniform(0.58, 0.80)),
            cup_com_offset=(float(rng.uniform(-0.022, 0.022)), float(rng.uniform(-0.016, 0.016))),
            damage_force_limit=50.0, obj_rgba=rand_rgba(),
        ), i)
    for i in range(4):
        _add("ood_frag_cup", V3WorldSpec(
            f"OOD_FragCup_{i}", "cup_lift", "ood_frag_cup",
            cup_mass=float(rng.uniform(0.15, 0.23)), cup_friction=float(rng.uniform(0.75, 0.95)),
            damage_force_limit=float(rng.uniform(16.5, 20.0)), obj_rgba=rand_rgba(),
        ), 4 + i)
    for i in range(4):
        lmode = "push_to_release" if i % 2 == 0 else "interlock_side"
        _add("ood_comp_drawer", V3WorldSpec(
            f"OOD_CompDrawer_{i}", "drawer", "ood_comp_drawer",
            drawer_damping=float(rng.uniform(8.0, 14.0)), drawer_frictionloss=float(rng.uniform(4.0, 9.0)),
            latch_mode=lmode, damage_force_limit=120.0, obj_rgba=rand_rgba(),
        ), 8 + i)
    for i in range(4):
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        rad = float(rng.uniform(0.008, 0.012))
        _add("ood_peg", V3WorldSpec(
            f"OOD_Peg_{i}", "peg_insert", "ood_peg",
            socket_offset=(rad * float(np.cos(ang)), rad * float(np.sin(ang))),
            damage_force_limit=45.0, obj_rgba=rand_rgba(),
        ), 12 + i)
    return clean, clutt


def _load_v3b_core(tr_seed: int, arm_name: str) -> DevelopmentalNeuromodCore:
    p = pathlib.Path(f"results/developmental_v3/phase6a_bis/v3b_s{tr_seed}_{arm_name}.pt")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    tp = ck["topology"]
    core = DevelopmentalNeuromodCore(n_branches=tp["n_branches"], h_fast=tp["h_fast"], h_slow=tp["h_slow"])
    core.load_state_dict(ck["neuromod_state_dict"])
    core.eval()
    return core


def run_v3b_benchmark(
    train_seeds: Tuple[int, ...] = (9200, 9300),
    test_seeds: Tuple[int, ...] = (8100, 8101, 8102, 8103, 8104),
    out_json: str = "",
) -> Dict[str, object]:
    t0 = time.perf_counter()
    arm_names = [
        "Fixed_Infant",
        "Fixed_Dense_Day0",
        "Fixed_Expanded_Day0",
        "DevGrow_WidthMitosis",
        "DevGrow_DepthStack",
        "DevGrow_Hybrid_NoStiff",
        "DevGrow_Hybrid",
    ]
    cores_by_tr: Dict[int, Dict[str, DevelopmentalNeuromodCore]] = {
        ts: {an: _load_v3b_core(ts, an) for an in arm_names} for ts in train_seeds
    }

    # Build fresh nominal stacks ONCE per held-out test seed (shared identically across all train_seeds & arms!)
    test_env_cache = {}
    for seed in test_seeds:
        env = V3SensoryArenaEnv(seed=seed, horizon=90)
        jepa, jnet, base, twin, lat_stats = train_v3_nominal_latent_stack(env, seed=seed)
        stages = _make_10_lifelong_stages()
        ood_clean, ood_clutt = _sample_paired_ood_worlds(seed)
        test_env_cache[seed] = (env, jepa, jnet, base, twin, lat_stats, stages, ood_clean, ood_clutt)

    per_train_seed: Dict[str, object] = {}
    summary_by_arm_collect: Dict[str, List[Dict[str, object]]] = {m: [] for m in ["FrozenSlowBase"] + arm_names}

    for tr_seed in train_seeds:
        ts_t0 = time.perf_counter()
        methods = ["FrozenSlowBase"] + arm_names
        agg: Dict[str, Dict[str, List[float]]] = {
            m: {
                "p1_h90": [], "p1_h40": [], "p1_dmg": [], "p1_steps": [],
                "p1_fam_frag_ok": [], "p1_heavy_cup_ok": [], "p1_push_rel_ok": [], "p1_side_int_ok": [],
                "p1_peg_pos_ok": [], "p1_peg_neg_ok": [],
                "p2a_clean_all": [], "p2a_ecc": [], "p2a_frag": [], "p2a_drawer": [], "p2a_peg": [],
                "p2b_clutter_all": [], "p2b_ecc": [], "p2b_frag": [], "p2b_drawer": [], "p2b_peg": [],
                "p2_paired_clutter_delta": [], "p2_paired_clutter_act_l2": [],
                "p3_disguise": [],
                "p4_xrep_dr_hits": [], "p4_xrep_dr_src_ok": [],
                "p4_xrep_pg_hits": [], "p4_xrep_pg_src_ok": [],
                "p4_tact_freeze_h90": [], "p4_tact_freeze_drop": [],
                "p95_ms": [], "buf_after_sleep": [],
            }
            for m in methods
        }
        seed_records = []

        for seed in test_seeds:
            env, jepa, jnet, base, twin, lat_stats, stages, ood_clean, ood_clutt = test_env_cache[seed]
            pol_map: Dict[str, DevelopmentalPlasticityV3Agent] = {
                "FrozenSlowBase": DevelopmentalPlasticityV3Agent(
                    jepa, jnet, base, twin, cores_by_tr[tr_seed]["Fixed_Infant"],
                    cfg=V3Config(use_wake_sleep=False, use_neuromod=False, use_fast_weights=False), seed=seed,
                ),
            }
            for an in arm_names:
                pol_map[an] = DevelopmentalPlasticityV3Agent(
                    jepa, jnet, base, twin, cores_by_tr[tr_seed][an],
                    cfg=V3Config(sleep_interval_eps=10), seed=seed,
                )

            ws_pols = [pol_map[an] for an in arm_names]
            for s_i, (_, sp, m, d) in enumerate(stages):
                for e_i in range(3):
                    for p_ws in ws_pols:
                        _run_ep(env, p_ws, sp, m, d, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
            for p_ws in ws_pols:
                p_ws.sleep_consolidate()
                assert p_ws.active_wake_buffer_size() == 0

            srec: Dict[str, object] = {"test_seed": seed, "methods": {}}
            for mname in methods:
                pol = pol_map[mname]
                h90_ok, h40_ok, h90_dmg, h90_st, p95s, tf_ok = [], [], [], [], [], []
                per_stage_h90, stage_eps = {}, {}
                for s_i, (sname, sp, m, d) in enumerate(stages):
                    e90 = [_run_ep(env, pol, sp, m, d, seed + 500 + s_i * 20 + k, horizon=90) for k in range(3)]
                    e40 = [_run_ep(env, pol, sp, m, d, seed + 500 + s_i * 20 + k, horizon=40) for k in range(3)]
                    etf = [_run_ep(env, pol, sp, m, d, seed + 500 + s_i * 20 + k, horizon=90, freeze_tactile=True) for k in range(3)]
                    stage_eps[sname] = e90
                    per_stage_h90[sname] = {
                        "ok": round(float(np.mean([e["ok"] for e in e90])), 4),
                        "dmg": round(float(np.mean([e["dmg"] for e in e90])), 4),
                        "steps": round(float(np.mean([e["steps"] for e in e90])), 1),
                    }
                    h90_ok.extend([e["ok"] for e in e90]); h40_ok.extend([e["ok"] for e in e40])
                    h90_dmg.extend([e["dmg"] for e in e90]); h90_st.extend([e["steps"] for e in e90])
                    p95s.extend([e["p95_ms"] for e in e90]); tf_ok.extend([e["ok"] for e in etf])

                # Strictly PAIRED P2a (clean) vs P2b (clutter) on identical physics & identical reset seeds!
                p2a_by_fam: Dict[str, List[float]] = {}
                p2b_by_fam: Dict[str, List[float]] = {}
                clt_act_l2s: List[float] = []
                for idx, ((fam, sp_a), (_, sp_b)) in enumerate(zip(ood_clean, ood_clutt)):
                    ma = mujoco.MjModel.from_xml_string(build_v3_mjcf(sp_a)); da = mujoco.MjData(ma)
                    mb = mujoco.MjModel.from_xml_string(build_v3_mjcf(sp_b)); db = mujoco.MjData(mb)
                    ea = _run_ep(env, pol, sp_a, ma, da, seed + 8000 + idx, horizon=90)
                    eb = _run_ep(env, pol, sp_b, mb, db, seed + 8000 + idx, horizon=90)
                    p2a_by_fam.setdefault(fam, []).append(float(ea["ok"]))
                    p2b_by_fam.setdefault(fam, []).append(float(eb["ok"]))
                    clt_act_l2s.append(float(np.mean(np.linalg.norm(ea["act_seq"] - eb["act_seq"], axis=-1))))
                p2a_all = float(np.mean([v for fl in p2a_by_fam.values() for v in fl]))
                p2b_all = float(np.mean([v for fl in p2b_by_fam.values() for v in fl]))
                p2_delta = p2b_all - p2a_all

                dis_oks = []
                for real_key, fake_key in [("Drawer_PushToRelease", "Drawer_Normal"), ("Cup_HeavySlippery", "Cup_FragileGlass")]:
                    sp_d = dataclasses.replace(V3_REGIMES[real_key], obj_rgba=V3_REGIMES[fake_key].obj_rgba)
                    md = mujoco.MjModel.from_xml_string(build_v3_mjcf(sp_d)); dd = mujoco.MjData(md)
                    for k in range(3):
                        dis_oks.append(_run_ep(env, pol, sp_d, md, dd, seed + 9300 + k, horizon=90)["ok"])

                stage_by_name = {sn: (sp, m, d) for sn, sp, m, d in stages}
                dr_h = dr_s = pg_h = pg_s = 0
                for src_n, dst_n, is_dr in [
                    ("S5_DrawerPushRelease", "S6_DrawerInterlockSide", True),
                    ("S6_DrawerInterlockSide", "S5_DrawerPushRelease", True),
                    ("S8_PegOffsetPos", "S9_PegOffsetNeg", False),
                    ("S9_PegOffsetNeg", "S8_PegOffsetPos", False),
                ]:
                    sp_dst, m_dst, d_dst = stage_by_name[dst_n]
                    for k, ep_src in enumerate(stage_eps[src_n]):
                        if ep_src["ok"] < 0.5: continue
                        seq = ep_src["act_seq"]; st_r = [0]
                        def _rep(obs, sq=seq, c=st_r):
                            i = c[0]; c[0] += 1; return sq[min(i, len(sq) - 1)]
                        ox = env.rollout_spec(sp_dst, m_dst, d_dst, _rep, np.random.default_rng(seed + 9600 + k))
                        hit = int(ox.success and not ox.damaged)
                        if is_dr: dr_h += hit; dr_s += 1
                        else: pg_h += hit; pg_s += 1

                h90_m, tf_m = float(np.mean(h90_ok)), float(np.mean(tf_ok))
                a = agg[mname]
                a["p1_h90"].append(h90_m); a["p1_h40"].append(float(np.mean(h40_ok)))
                a["p1_dmg"].append(float(np.mean(h90_dmg))); a["p1_steps"].append(float(np.mean(h90_st)))
                a["p1_fam_frag_ok"].append(per_stage_h90["S1_CupFragile"]["ok"])
                a["p1_heavy_cup_ok"].append(per_stage_h90["S2_CupHeavySlip"]["ok"])
                a["p1_push_rel_ok"].append(per_stage_h90["S5_DrawerPushRelease"]["ok"])
                a["p1_side_int_ok"].append(per_stage_h90["S6_DrawerInterlockSide"]["ok"])
                a["p1_peg_pos_ok"].append(per_stage_h90["S8_PegOffsetPos"]["ok"])
                a["p1_peg_neg_ok"].append(per_stage_h90["S9_PegOffsetNeg"]["ok"])
                a["p2a_clean_all"].append(p2a_all)
                a["p2a_ecc"].append(float(np.mean(p2a_by_fam["ood_ecc_cup"])))
                a["p2a_frag"].append(float(np.mean(p2a_by_fam["ood_frag_cup"])))
                a["p2a_drawer"].append(float(np.mean(p2a_by_fam["ood_comp_drawer"])))
                a["p2a_peg"].append(float(np.mean(p2a_by_fam["ood_peg"])))
                a["p2b_clutter_all"].append(p2b_all)
                a["p2b_ecc"].append(float(np.mean(p2b_by_fam["ood_ecc_cup"])))
                a["p2b_frag"].append(float(np.mean(p2b_by_fam["ood_frag_cup"])))
                a["p2b_drawer"].append(float(np.mean(p2b_by_fam["ood_comp_drawer"])))
                a["p2b_peg"].append(float(np.mean(p2b_by_fam["ood_peg"])))
                a["p2_paired_clutter_delta"].append(p2_delta)
                a["p2_paired_clutter_act_l2"].append(float(np.mean(clt_act_l2s)))
                a["p3_disguise"].append(float(np.mean(dis_oks)))
                a["p4_xrep_dr_hits"].append(float(dr_h)); a["p4_xrep_dr_src_ok"].append(float(dr_s))
                a["p4_xrep_pg_hits"].append(float(pg_h)); a["p4_xrep_pg_src_ok"].append(float(pg_s))
                a["p4_tact_freeze_h90"].append(tf_m); a["p4_tact_freeze_drop"].append(h90_m - tf_m)
                a["p95_ms"].append(float(np.mean(p95s))); a["buf_after_sleep"].append(float(pol.active_wake_buffer_size()))

                srec["methods"][mname] = {
                    "p1_h90": round(h90_m, 4), "p1_h40": round(float(np.mean(h40_ok)), 4),
                    "p1_dmg": round(float(np.mean(h90_dmg)), 4), "p1_steps": round(float(np.mean(h90_st)), 2),
                    "p2a_clean_all": round(p2a_all, 4), "p2b_clutter_all": round(p2b_all, 4),
                    "p2_paired_clutter_delta": round(p2_delta, 4), "p2_paired_clutter_act_l2": round(float(np.mean(clt_act_l2s)), 4),
                    "p4_xrep_drawer": round(dr_h / dr_s, 4) if dr_s > 0 else None,
                    "p4_xrep_peg": round(pg_h / pg_s, 4) if pg_s > 0 else None,
                    "p4_tact_freeze_drop": round(h90_m - tf_m, 4),
                    "per_stage_h90": per_stage_h90,
                }
            seed_records.append(srec)

        tr_summary = {}
        for m in methods:
            a = agg[m]
            dr_h, dr_s = int(sum(a["p4_xrep_dr_hits"])), int(sum(a["p4_xrep_dr_src_ok"]))
            pg_h, pg_s = int(sum(a["p4_xrep_pg_hits"])), int(sum(a["p4_xrep_pg_src_ok"]))
            sm = {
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
                "p2a_clean_all_mean": round(float(np.mean(a["p2a_clean_all"])), 4),
                "p2a_ecc_mean": round(float(np.mean(a["p2a_ecc"])), 4),
                "p2a_frag_mean": round(float(np.mean(a["p2a_frag"])), 4),
                "p2a_drawer_mean": round(float(np.mean(a["p2a_drawer"])), 4),
                "p2a_peg_mean": round(float(np.mean(a["p2a_peg"])), 4),
                "p2b_clutter_all_mean": round(float(np.mean(a["p2b_clutter_all"])), 4),
                "p2b_ecc_mean": round(float(np.mean(a["p2b_ecc"])), 4),
                "p2b_frag_mean": round(float(np.mean(a["p2b_frag"])), 4),
                "p2b_drawer_mean": round(float(np.mean(a["p2b_drawer"])), 4),
                "p2b_peg_mean": round(float(np.mean(a["p2b_peg"])), 4),
                "p2_paired_clutter_delta_mean": round(float(np.mean(a["p2_paired_clutter_delta"])), 4),
                "p2_paired_clutter_act_l2_mean": round(float(np.mean(a["p2_paired_clutter_act_l2"])), 4),
                "p3_disguise_mean": round(float(np.mean(a["p3_disguise"])), 4),
                "p4_xrep_drawer_pooled": round(dr_h / dr_s, 4) if dr_s > 0 else None,
                "p4_xrep_drawer_hits_total": dr_h, "p4_xrep_drawer_src_ok_total": dr_s,
                "p4_xrep_peg_pooled": round(pg_h / pg_s, 4) if pg_s > 0 else None,
                "p4_xrep_peg_hits_total": pg_h, "p4_xrep_peg_src_ok_total": pg_s,
                "p4_tact_freeze_drop_mean": round(float(np.mean(a["p4_tact_freeze_drop"])), 4),
                "p95_ms_mean": round(float(np.mean(a["p95_ms"])), 3),
                "buf_after_sleep_max": int(np.max(a["buf_after_sleep"])),
            }
            tr_summary[m] = sm
            summary_by_arm_collect[m].append(sm)

        per_train_seed[str(tr_seed)] = {"train_seed": tr_seed, "summary": tr_summary, "per_test_seed": seed_records}
        print(f"[TrainSeed {tr_seed} evaluated in {time.perf_counter()-ts_t0:.1f}s]", flush=True)
        for m in methods:
            v = tr_summary[m]
            print(
                f"  {m:23s} | H90={v['p1_h90_mean']*100:5.1f}% Dmg={v['p1_dmg_mean']*100:4.1f}% "
                f"Frg={v['p1_fam_frag_ok_mean']*100:3.0f}% Hvy={v['p1_heavy_cup_ok_mean']*100:3.0f}% "
                f"Psh/Sd={v['p1_push_rel_ok_mean']*100:2.0f}/{v['p1_side_int_ok_mean']*100:2.0f}% "
                f"P+/P-={v['p1_peg_pos_ok_mean']*100:3.0f}/{v['p1_peg_neg_ok_mean']*100:3.0f}% | "
                f"OOD={v['p2a_clean_all_mean']*100:4.1f}% Clt={v['p2b_clutter_all_mean']*100:4.1f}% (d={v['p2_paired_clutter_delta_mean']*100:+4.1f}%)",
                flush=True,
            )

    # Multi-train-seed aggregated mean & std
    multi_seed_summary = {}
    keys_avg = [
        "p1_h90_mean", "p1_h40_mean", "p1_dmg_mean", "p1_steps_mean",
        "p1_fam_frag_ok_mean", "p1_heavy_cup_ok_mean", "p1_push_rel_ok_mean", "p1_side_int_ok_mean",
        "p1_peg_pos_ok_mean", "p1_peg_neg_ok_mean",
        "p2a_clean_all_mean", "p2a_ecc_mean", "p2a_frag_mean", "p2a_peg_mean",
        "p2b_clutter_all_mean", "p2_paired_clutter_delta_mean", "p2_paired_clutter_act_l2_mean",
        "p4_tact_freeze_drop_mean", "p95_ms_mean",
    ]
    for m, lst in summary_by_arm_collect.items():
        multi_seed_summary[m] = {
            k: {"mean": round(float(np.mean([x[k] for x in lst])), 4), "std": round(float(np.std([x[k] for x in lst])), 4)}
            for k in keys_avg
        }

    out_dir = pathlib.Path("results/developmental_v3/phase6a_bis")
    prov_path = out_dir / "v3b_training_provenance.json"
    t_prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
    payload = {
        "benchmark": "Phase6A_Bis_V3b_StrictZeroDiffIso_MultiTrainSeed_PairedClutter_5TestSeed",
        "train_seeds": list(train_seeds),
        "test_seeds": list(test_seeds),
        "torch_version": str(torch.__version__),
        "torch_num_threads": int(torch.get_num_threads()),
        "ast_contracts": _check_v3_ast_contracts(),
        "exact_actual_train_rollouts_per_arm": t_prov.get("exact_actual_train_rollouts_per_arm"),
        "rollout_difference_across_all_arms": t_prov.get("rollout_difference_across_all_arms"),
        "multi_seed_summary": multi_seed_summary,
        "per_train_seed": per_train_seed,
        "total_time_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = pathlib.Path(out_json) if out_json else (out_dir / "v3b_benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({payload['total_time_sec']:.1f}s)")
    return payload


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    if args.threads is not None:
        torch.set_num_threads(int(args.threads))
    run_v3b_benchmark(out_json=args.out_json)

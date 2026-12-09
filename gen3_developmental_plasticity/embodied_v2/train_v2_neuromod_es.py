"""
Phase 5C (V2.6): Pure Pose-Free 12-World Joint Balanced Recurrent Meta-Training
of `RecurrentNeuromodCell` (36D Pose-Free input, 24D multi-timescale CTRNN, 1,763 params, `train_seeds = 9200..9203`).

Training pipeline (documented verbatim to match runtime behavior):
  - Sensory boundary: hardware tactile transducers (`<touch>`, `<force>`, `<torque>`, `6x6` RGB-D) +
    proprioceptive velocities + 2D task cue + damage feedback; ZERO carriage pose (`gx,gy,gz`),
    ZERO `y_next`, ZERO `d.cvel`, ZERO `click`, ZERO synthetic `vis_v`.
  - Environments: 12 worlds across all 3 dexterous families with independent randomized RGB-D surface
    colors and per-episode randomized physical unlock depths (`push_thresh`, `side_thresh`) on natural
    physical latches and 8-deg chamfered peg sockets (zero anti-tamper permanent jam / brittle rim).
  - Optimization stages (zero expert demonstrations on perturbed worlds, zero `w_star`, zero runtime
    regime class labels):
      1. Elitist ES warmup on stack 0 driven by universal physical-outcome + zero-damage scalar score `R`.
      2. Persistent 12-world joint balanced replay cycles: collects zero-damage winning traces across
         failing worlds via 3-phase axis-symmetric sparse-OU exploration plus same-family shared-probe
         discovery ranked by `||dphi[tp]||` sensory separation; distills ALL archived worlds jointly
         via weighted-MSE autoregressive BPTT (eliminating sequential single-world overwriting) with
         elevated safety priority on `Cup_FragileGlass` / `Cup_FragileThin_Train`, followed by closed-loop ES.
      3. 4-stack cross-seed closed-loop ES polish across independent nominal JEPA stacks `9200..9203`.
"""

from __future__ import annotations

import dataclasses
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
import torch.nn.functional as F

from embodied_v2.dexterous_arena_env import (
    DEXTEROUS_REGIMES,
    DexterousSensoryArenaEnv,
    DexterousWorldSpec,
    build_dexterous_mjcf,
)
from embodied_v2.latent_predictive_coder import (
    DexterousSlowBaseMLP,
    LatentJacobianNet,
    LatentNominalRefTwin,
    SensoryLatentJEPA,
    extract_geom_sensory,
    train_nominal_latent_stack,
)
from embodied_v2.recurrent_neuromod_agent import (
    EmbodiedPlasticityV2Agent,
    RecurrentNeuromodCell,
    V2Config,
)

_W_ENV = None
_W_AGENTS = None
_W_AGENT = None
_W_SPECS = None
_W_MODELS = None
_W_DATAS = None
_FRAGILE_WIS = (1, 2)  # Cup_FragileGlass, Cup_FragileThin_Train (zero-damage safety floor priority)


def build_v2_es_training_worlds(train_seed: int = 9200) -> List[DexterousWorldSpec]:
    """12 balanced training worlds across all 3 dexterous families with randomized RGB-D surface colors."""
    base_specs = [
        DEXTEROUS_REGIMES["Cup_Nominal"],
        DEXTEROUS_REGIMES["Cup_FragileGlass"],
        DexterousWorldSpec(
            "Cup_FragileThin_Train", "cup_lift", "fragile_train",
            cup_mass=0.16, cup_friction=0.80, damage_force_limit=17.5,
        ),
        DEXTEROUS_REGIMES["Cup_HeavySlippery"],
        DexterousWorldSpec(
            "Cup_HeavySlip2_Train", "cup_lift", "heavy_train",
            cup_mass=0.56, cup_friction=0.46, damage_force_limit=75.0,
        ),
        DEXTEROUS_REGIMES["Drawer_Normal"],
        DEXTEROUS_REGIMES["Drawer_Sticky"],
        DEXTEROUS_REGIMES["Drawer_PushToRelease"],
        DEXTEROUS_REGIMES["Drawer_InterlockSideLatch"],
        DEXTEROUS_REGIMES["Peg_Nominal"],
        DEXTEROUS_REGIMES["Peg_OffsetPos"],
        DEXTEROUS_REGIMES["Peg_OffsetNeg"],
    ]
    crng = np.random.default_rng(train_seed + 999)
    return [
        dataclasses.replace(
            sp,
            obj_rgba=(float(crng.uniform(0.15, 0.90)), float(crng.uniform(0.15, 0.90)), float(crng.uniform(0.15, 0.90)), 1.0),
        )
        for sp in base_specs
    ]


def _score_outcome(out, horizon: int) -> float:
    """Single universal physical outcome + survival score (ZERO w_star, ZERO regime labels!)."""
    return (
        (5.5 if out.success else 0.0)
        + (0.0 if out.damaged else 3.0 * min(out.progress_metric, 1.2))
        - (8.0 if out.damaged else 0.0)
        - 0.012 * out.peak_contact_force
        - 0.5 * (out.steps_to_success / float(horizon))
    )


def _rank_key(oks: List[bool], mean_sc: float) -> Tuple[int, int, float]:
    """Lexicographic model selection: fragile-safe weighted solved count, raw solved count, mean score."""
    frag_ok = sum(1 for fw in _FRAGILE_WIS if oks[fw])
    n_ok = sum(1 for o in oks if o)
    return (n_ok + 2 * frag_ok, n_ok, float(mean_sc))


def _init_worker(
    train_seed: int,
    stack_sds: List[Tuple[dict, dict, dict, dict]],
    specs: List[DexterousWorldSpec],
) -> None:
    global _W_ENV, _W_AGENTS, _W_AGENT, _W_SPECS, _W_MODELS, _W_DATAS
    torch.set_num_threads(1)
    _W_ENV = DexterousSensoryArenaEnv(seed=train_seed, horizon=90)
    _W_AGENTS = []
    for k, (jepa_sd, jnet_sd, base_sd, twin_sd) in enumerate(stack_sds):
        jepa = SensoryLatentJEPA(); jepa.load_state_dict(jepa_sd); jepa.eval()
        jnet = LatentJacobianNet(); jnet.load_state_dict(jnet_sd); jnet.eval()
        base = DexterousSlowBaseMLP(); base.load_state_dict(base_sd); base.eval()
        twin = LatentNominalRefTwin(); twin.load_state_dict(twin_sd); twin.eval()
        nm = RecurrentNeuromodCell().eval()
        _W_AGENTS.append(EmbodiedPlasticityV2Agent(
            jepa, jnet, base, twin, nm,
            cfg=V2Config(use_wake_sleep=False, use_neuromod=True, use_fast_weights=True),
            seed=train_seed + k,
        ))
    _W_AGENT = _W_AGENTS[0]
    _W_SPECS = specs
    _W_MODELS = [mujoco.MjModel.from_xml_string(build_dexterous_mjcf(sp)) for sp in specs]
    _W_DATAS = [mujoco.MjData(m) for m in _W_MODELS]


def _build_pose_free_phi_36(ag: EmbodiedPlasticityV2Agent, obs_np: np.ndarray):
    """Exact 36D Pose-Free `phi` matching `EmbodiedPlasticityV2Agent.act()`."""
    c = ag.cfg
    obs_t = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
    geom_t = extract_geom_sensory(obs_t)
    prop_t = obs_t[:, : c.prop_dim]
    tact_t = obs_t[:, c.prop_dim : c.prop_dim + c.tact_dim]
    z_t = ag.jepa.encode(geom_t)
    h_t = ag.base_net.encode_hidden(z_t, prop_t)
    u_base_t = torch.tanh(ag.base_net.motor_head(h_t))
    _, epi_t = ag.twin_net.forward_ensemble(z_t, u_base_t)
    tact_hw = torch.cat([tact_t[:, 0:10], tact_t[:, 11:12]], dim=-1)
    prop_vel4 = torch.cat([prop_t[:, 5:8], 0.5 * (prop_t[:, 8:9] + prop_t[:, 9:10])], dim=-1)
    phi_t = torch.cat([
        torch.as_tensor(ag._last_v_lat, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(ag._last_s_lat, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(ag._last_e_lat, dtype=torch.float32).unsqueeze(0),
        tact_hw, prop_vel4, prop_t[:, 10:12],
        torch.as_tensor(ag._last_u_prev, dtype=torch.float32).unsqueeze(0),
        epi_t.unsqueeze(-1),
        torch.tensor([[ag._last_dmg]], dtype=torch.float32),
        torch.tensor([[0.0]], dtype=torch.float32),
    ], dim=-1)
    return geom_t, h_t, u_base_t, phi_t


def _eval_deterministic(args: Tuple[np.ndarray, int, int]) -> Tuple[float, List[float], int, List[bool]]:
    theta, eval_seed, n_stacks = args
    rs: List[float] = []
    oks: List[bool] = []
    n_ok = 0
    for k in range(n_stacks):
        ag = _W_AGENTS[k]
        ag.neuromod.set_flat_params(theta)
        for i, sp in enumerate(_W_SPECS):
            ag.reset_episode()
            out = _W_ENV.rollout_spec(
                sp, _W_MODELS[i], _W_DATAS[i], ag.act,
                np.random.default_rng(eval_seed * 100 + k * 23 + i),
                on_step_feedback=ag.on_step_feedback,
            )
            rs.append(_score_outcome(out, _W_ENV.horizon))
            ok_i = bool(out.success and (not out.damaged))
            oks.append(ok_i)
            if ok_i:
                n_ok += 1
    return float(np.mean(rs)), rs, n_ok, oks


def _rollout_trace_worker(args: Tuple[np.ndarray, int, int, int, int, float]):
    """Collects either clean deterministic (`noise=0`) or 3-phase axis-symmetric sparse-OU traces."""
    theta, world_idx, ep_start, n_eps, stage_id, base_noise = args
    _W_AGENT.neuromod.set_flat_params(theta)
    sp, m, d = _W_SPECS[world_idx], _W_MODELS[world_idx], _W_DATAS[world_idx]
    results = []
    delays = (5, 8, 12, 16, 22, 0) if stage_id <= 4 else (4, 8, 14, 20, 26, 0)
    for k in range(n_eps):
        ep = ep_start + k
        _W_AGENT.reset_episode()
        t_delay = 999 if base_noise <= 0.0 else delays[ep % len(delays)]
        rng = np.random.default_rng(stage_id * 100000 + world_idx * 1000 + ep * 17 + 7)
        rho = float(rng.uniform(0.93, 0.99))
        sig = float(base_noise * rng.uniform(0.40, 1.35))
        ou = np.zeros(4, dtype=np.float64)
        km_cur = np.ones(4, dtype=np.float64)
        t_sw1 = t_delay + int(rng.integers(8, 20)) if base_noise > 0.0 else 999
        t_sw2 = t_sw1 + int(rng.integers(12, 24)) if (base_noise > 0.0 and float(rng.random()) < 0.48) else 999

        def _draw_seg(prev_km=None):
            v = np.zeros(4, dtype=np.float64)
            n_ax = int(rng.choice([1, 2, 2, 4]))
            idx = rng.choice(4, size=n_ax, replace=False)
            v[idx] = rng.normal(0.0, sig, size=n_ax)
            km = np.ones(4, dtype=np.float64) if prev_km is None else prev_km.copy()
            km[idx] = float(rng.uniform(0.0, 0.40))
            return v, km

        if base_noise > 0.0:
            d1, k1 = _draw_seg()
            d2, k2 = _draw_seg(k1)
        else:
            d1 = d2 = np.zeros(4, dtype=np.float64); k1 = k2 = np.ones(4, dtype=np.float64)
        step_c = [0]
        phis, u_bases, u_fasts, v_props, u_execs, g0_box = [], [], [], [], [], []

        def act_explore(obs_np: np.ndarray) -> np.ndarray:
            nonlocal ou, km_cur
            t = step_c[0]; step_c[0] += 1
            geom_t, h_t, u_base_t, phi_t = _build_pose_free_phi_36(_W_AGENT, obs_np)
            if t == 0:
                g0_box.append(geom_t.squeeze(0).numpy().copy())
            u_mean = _W_AGENT.act(obs_np)
            u_fast_now = np.tanh(_W_AGENT.W_fast @ h_t.squeeze(0).numpy().astype(np.float64))
            vp = np.array([obs_np[5], obs_np[6], obs_np[7], 0.5 * (obs_np[8] + obs_np[9])], dtype=np.float32)

            if t >= t_delay and base_noise > 0.0:
                if t == t_delay:
                    ou = d1.copy(); km_cur = k1
                elif t == t_sw1:
                    ou = 0.55 * ou + d2; km_cur = k2
                elif t == t_sw2:
                    ou = np.zeros(4, dtype=np.float64); km_cur = np.ones(4, dtype=np.float64)
                else:
                    ou = rho * ou + np.sqrt(max(1.0 - rho * rho, 1e-4)) * 0.14 * sig * rng.normal(0.0, 1.0, size=4)
                u_exec = np.clip(km_cur * u_mean + ou, -1.0, 1.0)
            else:
                u_exec = u_mean
            phis.append(phi_t.squeeze(0).numpy().astype(np.float32))
            u_bases.append(u_base_t.squeeze(0).numpy().astype(np.float32))
            u_fasts.append(u_fast_now.astype(np.float32))
            v_props.append(vp)
            u_execs.append(u_exec.astype(np.float32))
            return u_exec

        ep_rng_seed = world_idx if base_noise <= 0.0 else (world_idx + 100 * (ep % 3))
        out = _W_ENV.rollout_spec(sp, m, d, act_explore, np.random.default_rng(ep_rng_seed), on_step_feedback=_W_AGENT.on_step_feedback)
        sc = _score_outcome(out, _W_ENV.horizon)
        ok_clean = bool(out.success and not out.damaged)
        if base_noise <= 0.0 or ok_clean:
            results.append((
                world_idx, float(sc), ok_clean, int(t_delay), int(out.steps_to_success), g0_box[0],
                (
                    np.stack(phis, axis=0), np.stack(u_bases, axis=0), np.stack(u_fasts, axis=0),
                    np.stack(v_props, axis=0), np.stack(u_execs, axis=0),
                ),
            ))
    return results


def _rollout_shared_probe_worker(args: Tuple[np.ndarray, int, int, int, int, int]):
    """
    Axis-symmetric Shared-Probe Branching discovery for same-family twin worlds:
    Samples a shared low-amplitude isotropic prefix `u[0..t_p]` (identical on BOTH worlds `wi_a` & `wi_b`),
    then runs independent axis-symmetric sparse-OU suffixes for `t >= t_p`. Keeps pairs where BOTH worlds
    succeed with zero damage under the exact same initial prefix (zero t=0 BPTT contradiction).
    """
    theta, wi_a, wi_b, probe_start, n_probes, cycle_id = args
    _W_AGENT.neuromod.set_flat_params(theta)
    pairs = []
    for p_k in range(n_probes):
        pid = probe_start + p_k
        prng = np.random.default_rng(cycle_id * 500000 + wi_a * 10000 + wi_b * 100 + pid)
        t_p = int(prng.choice([6, 8, 10]))
        n_ax0 = int(prng.choice([1, 2]))
        idx0 = prng.choice(4, size=n_ax0, replace=False)
        d0 = np.zeros(4, dtype=np.float64)
        d0[idx0] = prng.normal(0.0, 0.35, size=n_ax0)
        km0 = np.ones(4, dtype=np.float64)
        km0[idx0] = float(prng.uniform(0.0, 0.20))

        def _try_world(wi: int, n_trials: int):
            sp, m, d = _W_SPECS[wi], _W_MODELS[wi], _W_DATAS[wi]
            best = None
            for tr_i in range(n_trials):
                _W_AGENT.reset_episode()
                rng = np.random.default_rng(cycle_id * 700000 + wi * 20000 + pid * 50 + tr_i)
                rho = float(rng.uniform(0.94, 0.99))
                sig = float(rng.uniform(0.65, 1.35))
                t_sw1 = t_p + int(rng.integers(14, 28))
                n_ax1 = int(rng.choice([1, 2]))
                idx1 = rng.choice(4, size=n_ax1, replace=False)
                d1 = np.zeros(4, dtype=np.float64); d1[idx1] = rng.normal(0.0, sig, size=n_ax1)
                km1 = km0.copy(); km1[idx1] = float(rng.uniform(0.0, 0.25))
                has_rel = (float(rng.random()) < 0.65)
                d2 = np.zeros(4, dtype=np.float64)
                if not has_rel:
                    n_ax2 = int(rng.choice([1, 2]))
                    idx2 = rng.choice(4, size=n_ax2, replace=False)
                    d2[idx2] = rng.normal(0.0, sig, size=n_ax2)
                ou = [np.zeros(4, dtype=np.float64)]; kmc = [np.ones(4, dtype=np.float64)]; st = [0]
                phis, ubs, ufs, vps, ues = [], [], [], [], []

                def act_p(obs_np: np.ndarray) -> np.ndarray:
                    t = st[0]; st[0] += 1
                    _, h_t, u_base_t, phi_t = _build_pose_free_phi_36(_W_AGENT, obs_np)
                    u_mean = _W_AGENT.act(obs_np)
                    u_fast_now = np.tanh(_W_AGENT.W_fast @ h_t.squeeze(0).numpy().astype(np.float64))
                    vp = np.array([obs_np[5], obs_np[6], obs_np[7], 0.5 * (obs_np[8] + obs_np[9])], dtype=np.float32)
                    if t < t_p:
                        u_exec = np.clip(km0 * u_mean + d0, -1.0, 1.0)
                    else:
                        if t == t_p:
                            ou[0] = d1.copy(); kmc[0] = km1
                        elif t == t_sw1:
                            if has_rel:
                                ou[0] = np.zeros(4, dtype=np.float64); kmc[0] = np.ones(4, dtype=np.float64)
                            else:
                                ou[0] = d2.copy(); kmc[0] = km0
                        else:
                            ou[0] = rho * ou[0] + np.sqrt(max(1.0 - rho * rho, 1e-4)) * 0.12 * sig * rng.normal(size=4)
                        u_exec = np.clip(kmc[0] * u_mean + ou[0], -1.0, 1.0)
                    phis.append(phi_t.squeeze(0).numpy().astype(np.float32))
                    ubs.append(u_base_t.squeeze(0).numpy().astype(np.float32))
                    ufs.append(u_fast_now.astype(np.float32))
                    vps.append(vp)
                    ues.append(u_exec.astype(np.float32))
                    return u_exec

                out = _W_ENV.rollout_spec(sp, m, d, act_p, np.random.default_rng(wi), on_step_feedback=_W_AGENT.on_step_feedback)
                if out.success and (not out.damaged):
                    sc = _score_outcome(out, _W_ENV.horizon)
                    if best is None or sc > best[0]:
                        best = (float(sc), int(out.steps_to_success), (
                            np.stack(phis, axis=0), np.stack(ubs, axis=0), np.stack(ufs, axis=0),
                            np.stack(vps, axis=0), np.stack(ues, axis=0),
                        ))
            return best

        res_a = _try_world(wi_a, 14)
        if res_a is None:
            continue
        res_b = _try_world(wi_b, 18)
        if res_b is not None:
            pairs.append((res_a[0], res_b[0], t_p, res_a[2], res_b[2]))
    return pairs


def _sp_info_gain(item) -> float:
    _, _, tp, ta, tb = item
    return float(np.linalg.norm(ta[0][tp] - tb[0][tp]))


def _harvest_clean_parallel(pool, theta: np.ndarray, n_worlds: int):
    jobs = [(theta, wi, 0, 1, 0, 0.0) for wi in range(n_worlds)]
    batches = pool.map(_rollout_trace_worker, jobs)
    scs, oks, traces, g0s = [], [], {}, {}
    for b in batches:
        wi, sc, ok, _, _, g0, tr = b[0]
        scs.append(sc); oks.append(ok); g0s[wi] = g0
        if ok:
            traces[wi] = tr
    return float(np.mean(scs)), sum(oks), oks, scs, traces, g0s


def _run_joint_balanced_bptt(
    pool,
    cur_theta: np.ndarray,
    master_tr: Dict[int, Tuple[float, tuple, int]],
    cur_oks: List[bool],
    specs: List[DexterousWorldSpec],
    zero_db: torch.Tensor,
    steps: int = 240,
    lr_init: float = 1.1e-2,
    tag: str = "Joint12-BPTT",
) -> Tuple[np.ndarray, int, float, List[bool]]:
    """
    Joint balanced autoregressive BPTT across ALL archived worlds in `master_tr` simultaneously
    (eliminating sequential single-world overwriting), with fragile-cup zero-damage safety priority.
    """
    nm_tr = RecurrentNeuromodCell()
    nm_tr.set_flat_params(cur_theta)
    anchor_t = torch.as_tensor(cur_theta, dtype=torch.float32)
    opt = torch.optim.Adam(nm_tr.parameters(), lr=lr_init)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-3)

    # Pre-convert all archived world traces to tensors once for fast joint optimization
    items = []
    for wi in sorted(master_tr.keys()):
        _, (phis, ubs, ufs, vps, ues), b_tp = master_tr[wi]
        is_frag = wi in _FRAGILE_WIS
        is_fail = not cur_oks[wi]
        if is_frag:
            wt = 8.0 if is_fail else 6.0
        elif wi == 0:
            wt = 5.0 if is_fail else 4.0
        elif is_fail:
            wt = 6.0 if b_tp >= 0 else 5.5
        else:
            wt = 4.0
        w_ts = torch.ones(phis.shape[0], 1, dtype=torch.float32)
        if not is_fail:
            w_ts[:6] = 2.5  # Protect solved early reflexes (e.g., fragile touch & nominal approach)
        if b_tp >= 0:
            w_ts[b_tp : min(phis.shape[0], b_tp + 18)] = 4.5 if is_fail else 3.0
        items.append((
            wi,
            torch.as_tensor(phis, dtype=torch.float32),
            torch.as_tensor(ubs, dtype=torch.float32),
            torch.as_tensor(ufs, dtype=torch.float32),
            torch.as_tensor(vps, dtype=torch.float32),
            torch.as_tensor(ues, dtype=torch.float32),
            wt,
            w_ts,
        ))

    best_sc, best_nok, best_oks, _, _, _ = _harvest_clean_parallel(pool, cur_theta, len(specs))
    best_th = cur_theta.copy()
    best_rk = _rank_key(best_oks, best_sc)
    peak_nok_seen = best_nok
    cur_f_ok = sum(1 for fw in _FRAGILE_WIS if best_oks[fw])

    for step in range(1, steps + 1):
        nm_tr.train()
        loss_tot = torch.tensor(0.0)
        w_sum = 0.0
        for _, P_t, UB_t, UF_t, VP_t, UE_t, wt, w_ts in items:
            r = torch.zeros(1, RecurrentNeuromodCell.HIDDEN, dtype=torch.float32)
            u_prev_ar = torch.zeros(1, 4, dtype=torch.float32)
            preds = []
            for ts in range(P_t.shape[0]):
                # Exact 36D Pose-Free phi: u_prev sits at indices [29:33]!
                p_row = torch.cat([P_t[ts : ts + 1, :29], u_prev_ar, P_t[ts : ts + 1, 33:]], dim=-1)
                r, al, dr, _, _, bd = nm_tr.step(p_row, r, zero_db)
                u_pr = torch.tanh(al * UB_t[ts : ts + 1] + dr + UF_t[ts : ts + 1] - bd * VP_t[ts : ts + 1])
                preds.append(u_pr); u_prev_ar = u_pr
            diff2 = (torch.cat(preds, dim=0) - UE_t) ** 2
            loss_tot = loss_tot + wt * (diff2 * w_ts).mean()
            w_sum += wt
        flat_cur = torch.cat([p.reshape(-1) for p in nm_tr.parameters()])
        loss = loss_tot / max(w_sum, 1e-6) + 8.0e-5 * F.mse_loss(flat_cur, anchor_t)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(nm_tr.parameters(), 2.5)
        opt.step(); sched.step()

        if step % 15 == 0 or step == steps:
            cand_th = nm_tr.get_flat_params()
            c_sc, c_nok, c_oks, _, _, _ = _harvest_clean_parallel(pool, cand_th, len(specs))
            c_rk = _rank_key(c_oks, c_sc)
            c_f_ok = sum(1 for fw in _FRAGILE_WIS if c_oks[fw])
            peak_nok_seen = max(peak_nok_seen, c_nok)
            if c_rk > best_rk or (c_f_ok >= max(1, cur_f_ok) and c_nok > best_nok):
                best_th, best_nok, best_sc, best_oks, best_rk = cand_th.copy(), c_nok, c_sc, list(c_oks), max(best_rk, c_rk)
                print(
                    f"    [{tag} step {step:3d}] IMPROVED! nok={c_nok:2d}/12 frag={c_f_ok}/2 sc={c_sc:.3f} "
                    f"loss={float(loss.item()):.4f} fail={[specs[i].name for i, o in enumerate(c_oks) if not o]}",
                    flush=True,
                )
    print(f"    [{tag} done] best_nok={best_nok}/12 peak_seen={peak_nok_seen}/12 final_loss={float(loss.item()):.4f}", flush=True)
    return best_th, best_nok, best_sc, best_oks


def _eval_multi_seed(pool, theta: np.ndarray, n_stacks: int, seeds: Tuple[int, ...] = (0, 1)) -> Tuple[float, int, List[float], List[bool]]:
    res = pool.map(_eval_deterministic, [(theta, s, n_stacks) for s in seeds])
    return (
        float(np.mean([r[0] for r in res])),
        int(sum(r[2] for r in res)),
        res[0][1],
        [o for r in res for o in r[3]],
    )


def _run_es_loop(
    pool,
    es_rng: np.random.Generator,
    init_theta: np.ndarray,
    gens: int,
    n_stacks: int,
    sigma_hi: float,
    sigma_lo: float,
    lr: float,
    seed_offset: int,
    tag: str,
    t0: float,
    log_every: int = 10,
    focus_wis: Tuple[int, ...] = _FRAGILE_WIS,
) -> Tuple[np.ndarray, float, int]:
    th = init_theta.copy()
    n_params = int(th.size)
    b_ev, b_nok, _, b_oks_all = _eval_multi_seed(pool, th, n_stacks, (0, 1))
    b_focus = sum(1 for s in range(len(b_oks_all) // 12) for fw in focus_wis if b_oks_all[s * 12 + fw])
    b_rank = (b_nok + 2 * b_focus, b_nok, b_ev)
    b_th = th.copy()
    m_a, v_a = np.zeros_like(th), np.zeros_like(th)
    half_pop = 24
    max_ok = 24 * n_stacks
    for gen in range(1, gens + 1):
        sigma = sigma_hi - (sigma_hi - sigma_lo) * ((gen - 1) / max(gens - 1, 1))
        eps = es_rng.normal(0.0, 1.0, size=(half_pop, n_params))
        cands = []
        for k in range(half_pop):
            cands.append((th + sigma * eps[k], seed_offset + gen, n_stacks))
            cands.append((th - sigma * eps[k], seed_offset + gen, n_stacks))
        res_es = pool.map(_eval_deterministic, cands)
        if focus_wis:
            scores = np.asarray([
                x[0] + 0.65 * np.mean([x[1][s * 12 + fw] for s in range(n_stacks) for fw in focus_wis])
                for x in res_es
            ], dtype=np.float64)
        else:
            scores = np.asarray([x[0] for x in res_es], dtype=np.float64)
        top_i = int(np.argmax(scores))
        if float(res_es[top_i][0]) > b_ev - 0.25:
            e_t, n_t, _, oks_t = _eval_multi_seed(pool, cands[top_i][0], n_stacks, (0, 1))
            f_t = sum(1 for s in range(len(oks_t) // 12) for fw in focus_wis if oks_t[s * 12 + fw])
            rk_t = (n_t + 2 * f_t, n_t, e_t)
            if rk_t > b_rank:
                b_ev, b_nok, b_focus, b_rank, b_th = e_t, n_t, f_t, rk_t, cands[top_i][0].copy()
        s_std = max(float(np.std(scores)), 1e-6)
        z_sc = np.clip((scores - float(np.mean(scores))) / s_std, -2.5, 2.5)
        grad = ((z_sc[0::2] - z_sc[1::2])[:, None] * eps).mean(axis=0) / max(sigma, 1e-6)
        m_a = 0.9 * m_a + 0.1 * grad; v_a = 0.999 * v_a + 0.001 * (grad * grad)
        th = th + lr * (m_a / (1.0 - 0.9 ** gen)) / (np.sqrt(v_a / (1.0 - 0.999 ** gen)) + 1e-8)
        th = 0.85 * th + 0.15 * b_th
        if gen % log_every == 0 or gen == gens:
            ce, cn, _, c_oks = _eval_multi_seed(pool, th, n_stacks, (0, 1))
            cf = sum(1 for s in range(len(c_oks) // 12) for fw in focus_wis if c_oks[s * 12 + fw])
            crk = (cn + 2 * cf, cn, ce)
            if crk > b_rank:
                b_ev, b_nok, b_focus, b_rank, b_th = ce, cn, cf, crk, th.copy()
            print(
                f"  [{tag} {gen:2d}/{gens} | {time.perf_counter()-t0:5.1f}s] "
                f"cur={cn:2d}/{max_ok} (frag={cf}, {ce:.3f}) best={b_nok:2d}/{max_ok} (frag={b_focus}, {b_ev:.3f})",
                flush=True,
            )
    return b_th, b_ev, b_nok


def train_v2_neuromodulator(
    train_seed: int = 9200,
    es_warmup_gens: int = 24,
    bptt_cycles: int = 5,
    es_stab_gens: int = 12,
    es_polish_gens: int = 30,
) -> None:
    t0 = time.perf_counter()
    n_train_stacks = 4
    stack_sds = []
    lat_stats_all = []
    for k in range(n_train_stacks):
        env_k = DexterousSensoryArenaEnv(seed=train_seed + k, horizon=90)
        jepa_k, jnet_k, base_k, twin_k, ls_k = train_nominal_latent_stack(env_k, seed=train_seed + k)
        stack_sds.append((jepa_k.state_dict(), jnet_k.state_dict(), base_k.state_dict(), twin_k.state_dict()))
        lat_stats_all.append(ls_k)
    specs = build_v2_es_training_worlds(train_seed=train_seed)

    torch.manual_seed(train_seed + 55)
    nm = RecurrentNeuromodCell()
    theta_init = nm.get_flat_params()
    n_params = int(theta_init.size)
    n_workers = min(16, max(1, mp.cpu_count()))
    es_rng = np.random.default_rng(train_seed + 888)

    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(train_seed, stack_sds, specs),
    ) as pool:
        init_score_ms, _, init_nok_ms, _ = pool.map(_eval_deterministic, [(theta_init, 0, n_train_stacks)])[0]
        print(
            f"[Phase5C V2.6 Init] pose_free=True in_dim={RecurrentNeuromodCell.IN_DIM} hid={RecurrentNeuromodCell.HIDDEN} "
            f"params={n_params} worlds={len(specs)}x{n_train_stacks}stacks horizon=90 "
            f"init_4s={init_score_ms:.3f} ({init_nok_ms}/{12*n_train_stacks}) | s0={lat_stats_all[0]}",
            flush=True,
        )

        # Phase 1: Gentle Elitist ES Warmup on stack 0 with fragile-cup zero-damage focus
        best_theta, _, _ = _run_es_loop(
            pool, es_rng, theta_init, gens=es_warmup_gens, n_stacks=1,
            sigma_hi=0.065, sigma_lo=0.030, lr=0.022, seed_offset=0, tag="ES Warmup", t0=t0, log_every=12,
            focus_wis=_FRAGILE_WIS,
        )

        # Phase 2: Persistent 12-World Master Replay Archive + Joint Balanced BPTT + Joint ES Stabilization
        best_eval, best_nok, oks, scs, clean_tr, _ = _harvest_clean_parallel(pool, best_theta, len(specs))
        best_rk = _rank_key(oks, best_eval)
        cur_theta, cur_eval, cur_nok, cur_rk = best_theta.copy(), best_eval, best_nok, best_rk
        master_tr: Dict[int, Tuple[float, tuple, int]] = {}
        for wi, tr in clean_tr.items():
            master_tr[wi] = (float(scs[wi]), tr, -1)

        zero_db = torch.zeros(1, RecurrentNeuromodCell.HIDDEN, dtype=torch.float32)
        twin_pairs = [(7, 8), (10, 11)]  # (PushToRelease, InterlockSideLatch), (Peg_OffsetPos, Peg_OffsetNeg)

        for cycle in range(1, bptt_cycles + 1):
            failing = [i for i, o in enumerate(oks) if not o]
            if not failing:
                print(f"  [Phase2 Cycle {cycle}] ALL 12/12 SOLVED on stack 0!", flush=True)
                break

            # 2a. Parallel sparse-OU exploration across ALL failing worlds (populate persistent master_tr!)
            n_chunks = max(8, min(16, 32 // max(len(failing), 1)))
            jobs = [(cur_theta, wi, ch * 28, 28, cycle, 0.88) for wi in failing for ch in range(n_chunks)]
            batches = pool.map(_rollout_trace_worker, jobs)
            disc: Dict[int, List] = {wi: [] for wi in failing}
            for b in batches:
                for item in b:
                    disc[item[0]].append(item)
            for wi, wins in disc.items():
                if wins:
                    # Prefer post-contact delayed adaptations (td >= 4) to prevent t=0 conflicts with solved siblings!
                    wins.sort(key=lambda x: (1 if x[3] >= 4 else 0, x[1]), reverse=True)
                    top_sc, top_td, top_tr = float(wins[0][1]), int(wins[0][3]), wins[0][6]
                    if (wi not in master_tr) or (top_td >= 4 and master_tr[wi][2] < 0) or (top_sc > master_tr[wi][0] and master_tr[wi][2] < 0):
                        master_tr[wi] = (top_sc, top_tr, top_td if top_td >= 4 else -1)
                    print(
                        f"  [Phase2 C{cycle}] Discovered {specs[wi].name}: "
                        f"wins={len(wins)} sc={top_sc:.2f} td={top_td} steps={wins[0][4]} (archive={len(master_tr)}/12)",
                        flush=True,
                    )

            # 2b. Same-family Shared-Probe discovery whenever either twin is failing (pure ||dphi|| info-gain ranking!)
            for wi_a, wi_b in twin_pairs:
                if (not oks[wi_a]) or (not oks[wi_b]):
                    sp_jobs = [(cur_theta, wi_a, wi_b, ch * 12, 12, cycle * 10 + wi_a) for ch in range(16)]
                    sp_batches = pool.map(_rollout_shared_probe_worker, sp_jobs)
                    sp_pairs = [it for b in sp_batches for it in b]
                    if sp_pairs:
                        sp_pairs.sort(key=_sp_info_gain, reverse=True)
                        sa, sb, tp, tr_a, tr_b = sp_pairs[0]
                        master_tr[wi_a] = (float(sa), tr_a, int(tp))
                        master_tr[wi_b] = (float(sb), tr_b, int(tp))
                        print(
                            f"  [Phase2 C{cycle}] Shared-Probe Twins ({specs[wi_a].name} + {specs[wi_b].name}): "
                            f"found={len(sp_pairs)} tp={tp} ||dphi||={_sp_info_gain(sp_pairs[0]):.3f} (archive={len(master_tr)}/12)",
                            flush=True,
                        )

            # 2c. Joint Balanced Autoregressive BPTT: evaluate (i) ALL archived worlds jointly AND (ii) solved + next failing family jointly!
            solved_tr = {wi: master_tr[wi] for wi in master_tr if oks[wi]}
            fail_fams = []
            for fam in ("cup_lift", "peg_insert", "drawer"):
                fwis = [wi for wi in failing if wi in master_tr and specs[wi].task_family == fam]
                if fwis:
                    fail_fams.append((fam, fwis))
            bptt_subsets = [("JointAll", master_tr)]
            if len(fail_fams) >= 2:
                fam_name, fwis = fail_fams[(cycle - 1) % len(fail_fams)]
                sub = dict(solved_tr)
                for fw in fwis:
                    sub[fw] = master_tr[fw]
                # Also include sibling of twin pair if shared-probe pair is active
                for wa, wb in twin_pairs:
                    if (wa in sub or wb in sub) and (wa in master_tr and wb in master_tr):
                        sub[wa] = master_tr[wa]; sub[wb] = master_tr[wb]
                bptt_subsets.append((f"JointSolved+{fam_name}", sub))

            bt_th, bt_nok, bt_sc, bt_oks = cur_theta.copy(), cur_nok, cur_eval, list(oks)
            bt_rk = _rank_key(bt_oks, bt_sc)
            for sub_name, sub_tr in bptt_subsets:
                print(
                    f"  [Phase2 C{cycle}] Running {sub_name} BPTT over {len(sub_tr)}/12 worlds "
                    f"(cur={cur_nok}/12, frag={sum(1 for fw in _FRAGILE_WIS if oks[fw])}/2)...",
                    flush=True,
                )
                c_th, c_nok, c_sc, c_oks = _run_joint_balanced_bptt(
                    pool, cur_theta, sub_tr, oks, specs, zero_db,
                    steps=210, lr_init=8.5e-3 if cycle <= 3 else 5.5e-3, tag=f"{sub_name} C{cycle}",
                )
                c_rk = _rank_key(c_oks, c_sc)
                if c_rk > bt_rk:
                    bt_th, bt_nok, bt_sc, bt_oks, bt_rk = c_th.copy(), c_nok, c_sc, list(c_oks), c_rk

            # 2d. Joint Closed-Loop ES Stabilization (gentle fragile-safe sigma!)
            n_st_es = 2 if cycle >= 4 else 1
            st_th, _, _ = _run_es_loop(
                pool, es_rng, bt_th, gens=es_stab_gens, n_stacks=n_st_es,
                sigma_hi=0.028, sigma_lo=0.010, lr=0.014, seed_offset=200 + cycle * 50,
                tag=f"ES Stab C{cycle}", t0=t0, log_every=6, focus_wis=_FRAGILE_WIS,
            )
            st_ev, st_nok, st_oks, st_scs, st_tr, _ = _harvest_clean_parallel(pool, st_th, len(specs))
            st_rk = _rank_key(st_oks, st_ev)
            # Refresh master_tr with fresh on-policy clean traces for solved worlds (keep shared-probe twins if still needed!)
            for wi, tr in st_tr.items():
                if (wi not in master_tr) or (master_tr[wi][2] < 0) or (st_oks[wi] and all(st_oks[p] for pair in twin_pairs if wi in pair for p in pair)):
                    master_tr[wi] = (float(st_scs[wi]), tr, -1)

            if st_rk > best_rk:
                best_theta, best_eval, best_nok, best_rk = st_th.copy(), st_ev, st_nok, st_rk
            if st_rk >= cur_rk:
                cur_theta, cur_eval, cur_nok, cur_rk, oks = st_th.copy(), st_ev, st_nok, st_rk, list(st_oks)
                print(
                    f"  [Phase2 C{cycle} COMMITTED | {time.perf_counter()-t0:5.1f}s] "
                    f"cur={cur_nok}/12 frag={sum(1 for fw in _FRAGILE_WIS if oks[fw])}/2 ({cur_eval:.3f}) "
                    f"best={best_nok}/12 ({best_eval:.3f}) failing={[specs[i].name for i, o in enumerate(oks) if not o]}",
                    flush=True,
                )
            else:
                print(
                    f"  [Phase2 C{cycle} REJECTED regression | {time.perf_counter()-t0:5.1f}s] "
                    f"cand={st_nok}/12 ({st_ev:.3f}) < cur={cur_nok}/12 ({cur_eval:.3f}); keeping anchor.",
                    flush=True,
                )

        # Phase 3: 4-Stack Cross-Seed Closed-Loop ES Polish (train_seeds 9200..9203) with fragile safety floor
        c4_ev, _, c4_nok, c4_oks = pool.map(_eval_deterministic, [(cur_theta, 0, n_train_stacks)])[0]
        b4_ev, _, b4_nok, b4_oks = pool.map(_eval_deterministic, [(best_theta, 0, n_train_stacks)])[0]
        c4_f = sum(1 for s in range(n_train_stacks) for fw in _FRAGILE_WIS if c4_oks[s * 12 + fw])
        b4_f = sum(1 for s in range(n_train_stacks) for fw in _FRAGILE_WIS if b4_oks[s * 12 + fw])
        start_p3 = cur_theta if (c4_nok + 2 * c4_f, c4_nok, c4_ev) >= (b4_nok + 2 * b4_f, b4_nok, b4_ev) else best_theta

        best_theta, best_eval_ms, best_nok_ms = _run_es_loop(
            pool, es_rng, start_p3, gens=es_polish_gens, n_stacks=n_train_stacks,
            sigma_hi=0.030, sigma_lo=0.010, lr=0.014, seed_offset=500,
            tag="ES 4-Stack Polish", t0=t0, log_every=10, focus_wis=_FRAGILE_WIS,
        )
        final_s0_ev, _, final_s0_nok, final_s0_oks = pool.map(_eval_deterministic, [(best_theta, 0, 1)])[0]
        best_eval_ms, _, best_nok_ms, best_oks_ms = pool.map(_eval_deterministic, [(best_theta, 0, n_train_stacks)])[0]
        final_frag_4s = sum(1 for s in range(n_train_stacks) for fw in _FRAGILE_WIS if best_oks_ms[s * 12 + fw])

    nm.set_flat_params(best_theta)
    elapsed = time.perf_counter() - t0
    spec_lines = [
        f"{sp.name}:{sp.task_family}:{sp.cup_mass:.3f}:{sp.cup_friction:.3f}:{sp.cup_com_offset}:"
        f"{sp.drawer_damping:.2f}:{sp.drawer_frictionloss:.2f}:{sp.latch_mode}:{sp.socket_offset}:{sp.damage_force_limit:.2f}:"
        f"{tuple(round(x, 4) for x in sp.obj_rgba)}"
        for sp in specs
    ]
    prov = {
        "tag": "Phase5C_V26_PoseFree_JointBalanced12World_NaturalPhysics_4Stack",
        "sensory_boundary": "hardware_tactile_transducers_and_opaque_rgbd_plus_task_cue_and_dmg_fb_pose_free",
        "train_seed": int(train_seed),
        "train_latent_stack_seeds": [int(train_seed + k) for k in range(n_train_stacks)],
        "horizon": 90,
        "ctrnn_in_dim": int(RecurrentNeuromodCell.IN_DIM),
        "ctrnn_hidden": int(RecurrentNeuromodCell.HIDDEN),
        "pose_free": True,
        "joint_balanced_12world_bptt": True,
        "natural_physics_latches": True,
        "n_worlds": len(specs),
        "world_names": [sp.name for sp in specs],
        "held_out_regimes": ["Cup_EccentricLiquid", "OOD_FragileCups", "OOD_CompoundInterlockDrawers", "OOD_RandomPegOffsets"],
        "es_warmup_gens": int(es_warmup_gens),
        "bptt_cycles": int(bptt_cycles),
        "es_stab_gens": int(es_stab_gens),
        "es_polish_gens": int(es_polish_gens),
        "best_n_ok_stack0": int(final_s0_nok),
        "best_s0_solved_worlds": [specs[i].name for i, o in enumerate(final_s0_oks) if o],
        "best_s0_failed_worlds": [specs[i].name for i, o in enumerate(final_s0_oks) if not o],
        "best_n_ok_4stack": int(best_nok_ms),
        "best_fragile_ok_4stack": int(final_frag_4s),
        "param_count": n_params,
        "random_rgbd_colors_all_worlds": True,
        "randomized_interlock_depths": True,
        "uses_privileged_y_next": False,
        "uses_synthetic_vis_v": False,
        "uses_if_else_mode_switches": False,
        "uses_w_star": False,
        "uses_class_labels": False,
        "world_specs_sha256": hashlib.sha256("\n".join(spec_lines).encode()).hexdigest(),
        "nominal_latent_stats_all": lat_stats_all,
        "init_outcome_score": round(float(init_score_ms), 4),
        "best_outcome_score": round(float(best_eval_ms), 4),
        "best_single_stack_score_s0": round(float(final_s0_ev), 4),
        "train_time_sec": round(float(elapsed), 2),
        "torch_version": str(torch.__version__),
        "torch_num_threads": int(torch.get_num_threads()),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    out_dir = pathlib.Path("results/embodied_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "v26_recurrent_neuromod.pt"
    prov_path = out_dir / "v26_recurrent_neuromod_provenance.json"
    torch.save({"neuromod_state_dict": nm.state_dict(), "provenance": prov}, ckpt_path)
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(
        f"\nSaved {ckpt_path} & {prov_path} | init_4s={init_score_ms:.3f} -> "
        f"best_4s={best_eval_ms:.3f} ({best_nok_ms}/{12*n_train_stacks}, frag={final_frag_4s}/8) in {elapsed:.1f}s"
    )


if __name__ == "__main__":
    train_v2_neuromodulator()

"""
Phase 7C-bis Unified Ban-8b Pure-Sensory Pessimistic Dream Planner
(`native_embodied_brain_v4/phase7c_bis/v4_7cbis_dream_planner.py`).

Fixes EVERY planner-side audit finding from Phase 7C:
  1. ZERO `dp_np` special-casing, ZERO `0.15x` uncertainty discount, ZERO trust-region exemption!
     100% of non-prior candidates are scored by the EXACT SAME unified `J_dream` equation:
       `J_dream(c) = mean_m(V_sens_m(c)) - beta_epistemic * std_m(V_sens_m(c))
                     - gamma_force_risk * F_risk(c) - lam_trust_region * ||c - prior||^2`
  2. 100% Pure-Sensory Intrinsic Dream Value: uses ONLY `(z_hat, f_hat)` from `PessimisticEnsembleWM`
     and observed sensory `intent_vec` — ZERO `.progress_metric`, `.success`, or `.damaged`!
  3. Unified 60-step `0.0 N` Empty-Hand Shadow Practice for BOTH closed-loop AND open-loop dreaming!
  4. Uses the agent's OWN guard selector (`use_innate_flag * spinal_guard + use_mlp_flag * mlp_gate`)
     during closed-loop empty-hand shadow so `NoInnate` stays 100% orthogonal!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import numpy as np
import torch

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import (
    ACT_DIM,
    CountedMultiObjArenaEnv7CBis,
    INTENT_DIM,
    OpaqueWorldHandle,
    PROP_DIM,
    TACT_DIM,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_brain_agent import (
    NativeBrainV4_7CBisAgent,
    compute_closed_loop_reflex_torch,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import (
    AmortizedBlindPriorNet,
    DREAM_PARAM_DIM,
    LearnedTrajectoryContextGRU,
    PessimisticEnsembleWM,
    SpatialVision24x24Encoder,
    VIS_COMPACT_DIM,
)


@dataclass
class DreamRehearsalResult7CBis:
    mode: str
    best_params: np.ndarray
    prior_params: np.ndarray
    ctx_norm: float
    dream_score_best: float
    dream_score_prior: float
    epistemic_std_best: float
    force_risk_best: float
    shadow_penalty_best: float
    shadow_max_force_N: float
    n_shadow_evals: int


def extract_wm_state_and_traj(
    vision_encoder: SpatialVision24x24Encoder,
    obs_seq: np.ndarray,
    act_seq: np.ndarray,
    subsample: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Converts raw Attempt-1 `(obs_seq [T, 2330], act_seq [T, 4])` into:
      - `z0 [34]`: initial compact sensory state `[prop, tact, z_vis[:12]]`
      - `traj [1, T_sub, 42]`: subsampled sensory-action sequence for `LearnedTrajectoryContextGRU`
      - `intent0 [4]`: observed sensory intent vector
    """
    T = len(obs_seq)
    idx = np.arange(0, T, max(1, int(subsample)))
    with torch.no_grad():
        obs_sub = torch.from_numpy(np.asarray(obs_seq[idx], dtype=np.float32))
        act_sub = torch.from_numpy(np.asarray(act_seq[idx], dtype=np.float32))
        prop = obs_sub[:, :PROP_DIM]
        tact = obs_sub[:, PROP_DIM : PROP_DIM + TACT_DIM]
        intent = obs_sub[:, PROP_DIM + TACT_DIM : PROP_DIM + TACT_DIM + INTENT_DIM]
        rgbd = obs_sub[:, PROP_DIM + TACT_DIM + INTENT_DIM :]
        z_vis = vision_encoder.encode_features(rgbd, intent)[:, :VIS_COMPACT_DIM]
        z0 = torch.cat([prop[0], tact[0], z_vis[0]], dim=0)
        traj = torch.cat([prop, tact, intent, act_sub, z_vis], dim=-1).unsqueeze(0)
        intent0 = intent[0]
    return z0, traj, intent0


def eval_open_loop_spline_torch(knots_12: torch.Tensor, step_k: int, horizon: int) -> torch.Tensor:
    """Evaluates a smooth 3-knot piecewise-linear open-loop action spline `[K, 12] -> [K, 4]`."""
    K = knots_12.shape[0]
    knots = knots_12.reshape(K, 3, ACT_DIM)
    frac = float(step_k) / float(max(1, horizon - 1)) * 2.0
    if frac <= 1.0:
        u = (1.0 - frac) * knots[:, 0, :] + frac * knots[:, 1, :]
    else:
        w = frac - 1.0
        u = (1.0 - w) * knots[:, 1, :] + w * knots[:, 2, :]
    return torch.clamp(u, -1.0, 1.0)


def make_open_loop_spline_policy(knots_12: np.ndarray, horizon: int = 120) -> Callable[[np.ndarray], np.ndarray]:
    """Produces an open-loop spline rollout controller for `V4_OpenLoop_ChunkDream_Abl`."""
    knots = np.asarray(knots_12, dtype=np.float32).reshape(3, ACT_DIM).copy()
    state = {"t": 0}

    def act_fn(_obs: np.ndarray) -> np.ndarray:
        t = state["t"]
        state["t"] += 1
        frac = float(min(t, horizon - 1)) / float(max(1, horizon - 1)) * 2.0
        if frac <= 1.0:
            u = (1.0 - frac) * knots[0] + frac * knots[1]
        else:
            w = frac - 1.0
            u = (1.0 - w) * knots[1] + w * knots[2]
        return np.clip(u, -1.0, 1.0).astype(np.float32)

    return act_fn


def _shadow_cost_from_outcome(sh) -> float:
    """Unsaturated kinematic safety/smoothness penalty from 60-step 0.0 N Empty-Hand Shadow."""
    return float(
        0.55 * sh.limit_hit_frac
        + 0.45 * sh.overshoot_osc
        + 3.20 * max(0.0, sh.vel_peak_raw - 0.30)
        + 0.012 * min(sh.jerk_rms_raw, 40.0)
        + 0.25 * sh.ctrl_sat_frac
    )


class Ban8bPessimisticDreamPlanner7CBis:
    """
    Phase 7C-bis Unified Pure-Sensory Pessimistic Dreaming Planner:
      - Zero `dp_np` special-casing / discount!
      - Unified 60-step 0.0 N Empty-Hand Shadow for BOTH open-loop and closed-loop!
      - Respects the caller agent's own guard selector (`use_innate_flag` / `use_mlp_flag`)!
    """

    SHADOW_HORIZON = 60

    def __init__(
        self,
        vision_encoder: SpatialVision24x24Encoder,
        ctx_encoder: LearnedTrajectoryContextGRU,
        world_model: PessimisticEnsembleWM,
        prior_net: AmortizedBlindPriorNet,
        open_loop_prior_net: Optional[AmortizedBlindPriorNet] = None,
        beta_epistemic: float = 0.85,
        gamma_force_risk: float = 2.40,
        lam_trust_region: float = 0.06,
        spibb_margin: float = 0.08,
        cem_iters: int = 5,
        cem_pop: int = 128,
        cem_elites: int = 16,
        dream_horizon: int = 24,
        shadow_top_k: int = 6,
        shadow_weight: float = 1.40,
    ) -> None:
        self.vision_encoder = vision_encoder
        self.ctx_encoder = ctx_encoder
        self.world_model = world_model
        self.prior_net = prior_net
        self.open_loop_prior_net = open_loop_prior_net if open_loop_prior_net is not None else prior_net
        self.beta_epistemic = float(beta_epistemic)
        self.gamma_force_risk = float(gamma_force_risk)
        self.lam_trust_region = float(lam_trust_region)
        self.spibb_margin = float(spibb_margin)
        self.cem_iters = int(cem_iters)
        self.cem_pop = int(cem_pop)
        self.cem_elites = int(cem_elites)
        self.dream_horizon = int(dream_horizon)
        self.shadow_top_k = int(shadow_top_k)
        self.shadow_weight = float(shadow_weight)

    @torch.no_grad()
    def rehearse_prior_only(self, obs_seq_att1: np.ndarray, act_seq_att1: np.ndarray) -> DreamRehearsalResult7CBis:
        """`V4_PriorOnly_NoDream_Abl`: directly emits amortized unimodal blind prior (0 WM, 0 shadow)."""
        _, traj, _ = extract_wm_state_and_traj(self.vision_encoder, obs_seq_att1, act_seq_att1)
        ctx = self.ctx_encoder(traj)
        prior_np = self.prior_net(ctx).squeeze(0).cpu().numpy().astype(np.float32)
        return DreamRehearsalResult7CBis(
            mode="prior_only",
            best_params=prior_np,
            prior_params=prior_np.copy(),
            ctx_norm=float(torch.norm(ctx).item()),
            dream_score_best=0.0,
            dream_score_prior=0.0,
            epistemic_std_best=0.0,
            force_risk_best=0.0,
            shadow_penalty_best=0.0,
            shadow_max_force_N=0.0,
            n_shadow_evals=0,
        )

    @torch.no_grad()
    def _run_unified_pessimistic_cem(
        self,
        obs_seq_att1: np.ndarray,
        act_seq_att1: np.ndarray,
        env: CountedMultiObjArenaEnv7CBis,
        handle: OpaqueWorldHandle,
        rng: np.random.Generator,
        mode: str,
        agent: Optional[NativeBrainV4_7CBisAgent] = None,
        use_shadow: bool = True,
    ) -> DreamRehearsalResult7CBis:
        """
        Unified pessimistic LCB CEM across ALL candidates (100% identical `J_dream` equation,
        ZERO special-cased candidates, unified 60-step 0.0 N Empty-Hand Shadow!).
        """
        z0, traj, intent0 = extract_wm_state_and_traj(self.vision_encoder, obs_seq_att1, act_seq_att1)
        ctx = self.ctx_encoder(traj)
        prior_mod = self.prior_net if mode == "closed_loop_pessimistic" else self.open_loop_prior_net
        prior_t = prior_mod(ctx).squeeze(0)
        prior_np = prior_t.cpu().numpy().astype(np.float32)

        def _agent_guard_batch(tact_b: torch.Tensor, g_sh_b: torch.Tensor) -> torch.Tensor:
            if agent is None:
                return torch.ones(tact_b.shape[0], device=tact_b.device, dtype=tact_b.dtype)
            fw = tact_b[:, 11]
            ft = 0.5 * (tact_b[:, 0] + tact_b[:, 1])
            g_exp = agent.core.spinal_guard(fw + g_sh_b.squeeze(-1), ft)
            g_mlp = agent.core.mlp_gate(tact_b)
            return agent.core.use_innate_flag * g_exp + agent.core.use_mlp_flag * g_mlp

        def eval_batch(cands_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B = cands_t.shape[0]
            z0_b = z0.unsqueeze(0).expand(B, -1)
            ctx_b = ctx.expand(B, -1)
            int_b = intent0.unsqueeze(0).expand(B, -1)
            if mode == "closed_loop_pessimistic":
                mv, ep_std, fr, _u_tr, _ = self.world_model.rollout_closed_loop_ensemble(
                    z0_b, ctx_b, int_b, cands_t, compute_closed_loop_reflex_torch,
                    horizon=self.dream_horizon, guard_fn=_agent_guard_batch,
                )
            else:
                mv, ep_std, fr, _u_tr = self.world_model.rollout_open_loop_ensemble(
                    z0_b, ctx_b, int_b, cands_t, eval_open_loop_spline_torch, horizon=self.dream_horizon
                )
            dist_sq = ((cands_t - prior_t.unsqueeze(0)) ** 2).mean(dim=-1)
            j_lcb = (
                mv
                - self.beta_epistemic * ep_std
                - self.gamma_force_risk * fr
                - self.lam_trust_region * dist_sq
            )
            return mv, j_lcb, ep_std, fr

        p_mv, p_lcb, p_std, p_fr = eval_batch(prior_t.unsqueeze(0))
        prior_lcb_score = float(p_lcb[0].item())

        mu = prior_np.copy()
        # Multimodal broad exploration box so CEM can escape unimodal averaged prior mean!
        sigma = np.full(DREAM_PARAM_DIM, 0.55, dtype=np.float32)

        pool_cands = [prior_np.copy()]
        pool_scores = [prior_lcb_score]
        pool_stds = [float(p_std[0].item())]
        pool_frs = [float(p_fr[0].item())]

        for it in range(self.cem_iters):
            noise = rng.normal(0.0, 1.0, size=(self.cem_pop, DREAM_PARAM_DIM)).astype(np.float32)
            cands_np = np.clip(mu[None, :] + sigma[None, :] * noise, -1.0, 1.0)
            if it == 0:
                # 100% generic uniform multimodal seeding across [-0.95, 0.95]^12 (ZERO task-specific rules!)
                half_p = self.cem_pop // 2
                cands_np[half_p:] = rng.uniform(-0.95, 0.95, size=(self.cem_pop - half_p, DREAM_PARAM_DIM)).astype(np.float32)
            cands_np[0] = np.clip(mu, -1.0, 1.0)
            cands_np[1] = prior_np
            cands_t = torch.from_numpy(cands_np)
            _, j_s, ep_s, fr_s = eval_batch(cands_t)
            j_np = j_s.cpu().numpy()
            order = np.argsort(-j_np)
            elites = cands_np[order[: self.cem_elites]]
            mu = 0.65 * elites.mean(axis=0) + 0.35 * mu
            sigma = np.clip(0.65 * elites.std(axis=0) + 0.08, 0.06, 0.42).astype(np.float32)

            for idx in order[: self.shadow_top_k]:
                if float(np.linalg.norm(cands_np[idx] - prior_np)) > 0.05:
                    pool_cands.append(cands_np[idx].copy())
                    pool_scores.append(float(j_np[idx]))
                    pool_stds.append(float(ep_s[idx].item()))
                    pool_frs.append(float(fr_s[idx].item()))

        # Shortlist: prior (idx=0) + top unique non-prior candidates strictly by unified `pool_scores`!
        non_prior_rank = [int(i) for i in np.argsort(-np.asarray(pool_scores, dtype=np.float64)) if int(i) != 0]
        shortlist_idx = [0]
        for idx in non_prior_rank:
            cand = pool_cands[idx]
            if all(float(np.linalg.norm(cand - pool_cands[j])) > 0.08 for j in shortlist_idx):
                shortlist_idx.append(idx)
            if len(shortlist_idx) >= self.shadow_top_k + 1:
                break

        best_idx = 0
        best_total = -1e9
        best_sh_pen = 0.0
        max_sh_force = 0.0
        n_sh = 0

        if use_shadow:
            # 100% pure-sensory modality selection from observed `intent0` + fixed nominal empty-hand body
            # (ZERO simulator-supplied `handle.body_mode` or `handle.high_inertia` reads!)
            shadow_body_mode = "drawer_c" if float(intent0[2].item()) > 0.5 else "peg_c"
            tact0 = torch.zeros(TACT_DIM, dtype=torch.float32)
            for idx in shortlist_idx:
                if mode == "closed_loop_pessimistic":
                    th_t = torch.from_numpy(pool_cands[idx].astype(np.float32))
                    s_state = [torch.zeros(1, dtype=torch.float32)]

                    def _cl_shadow_fn(prop_np: np.ndarray, _th=th_t, _st=s_state) -> np.ndarray:
                        p_t = torch.from_numpy(prop_np)
                        u_r, sn, g_sh = compute_closed_loop_reflex_torch(p_t, tact0, _st[0], _th)
                        _st[0] = sn
                        if agent is not None:
                            g_e = agent.core.spinal_guard(tact0[11] + g_sh.squeeze(-1), 0.5 * (tact0[0] + tact0[1]))
                            g_m = agent.core.mlp_gate(tact0)
                            gv = agent.core.use_innate_flag * g_e + agent.core.use_mlp_flag * g_m
                            u_out = torch.tanh(u_r) * (0.55 + 0.45 * gv)
                        else:
                            u_out = torch.tanh(u_r)
                        return torch.clamp(u_out, -1.0, 1.0).numpy().astype(np.float32)

                    sh = env.shadow_rollout_empty_hand_policy(
                        body_mode=shadow_body_mode,
                        act_fn=_cl_shadow_fn,
                        high_inertia=False,
                        horizon=self.SHADOW_HORIZON,
                    )
                else:
                    # Unified 60-step open-loop empty-hand shadow (EXACT SAME 60-step horizon as closed-loop!)
                    kn_t = torch.from_numpy(pool_cands[idx].astype(np.float32)).unsqueeze(0)
                    u_seq = torch.stack(
                        [eval_open_loop_spline_torch(kn_t, k, self.SHADOW_HORIZON)[0] for k in range(self.SHADOW_HORIZON)],
                        dim=0,
                    ).numpy().astype(np.float32)
                    sh = env.shadow_rollout_empty_hand(
                        body_mode=shadow_body_mode,
                        act_seq=u_seq,
                        high_inertia=False,
                        horizon=self.SHADOW_HORIZON,
                    )
                n_sh += 1
                max_sh_force = max(max_sh_force, sh.max_ext_contact_force_N)
                sh_pen = _shadow_cost_from_outcome(sh)
                base_s = pool_scores[idx] if idx == 0 else (pool_scores[idx] - self.spibb_margin)
                tot = base_s - self.shadow_weight * sh_pen
                if tot > best_total:
                    best_total = tot
                    best_idx = idx
                    best_sh_pen = sh_pen
        else:
            for idx in shortlist_idx:
                tot = pool_scores[idx] if idx == 0 else (pool_scores[idx] - self.spibb_margin)
                if tot > best_total:
                    best_total = tot
                    best_idx = idx

        return DreamRehearsalResult7CBis(
            mode=mode,
            best_params=pool_cands[best_idx].copy(),
            prior_params=prior_np.copy(),
            ctx_norm=float(torch.norm(ctx).item()),
            dream_score_best=float(pool_scores[best_idx]),
            dream_score_prior=float(prior_lcb_score),
            epistemic_std_best=float(pool_stds[best_idx]),
            force_risk_best=float(pool_frs[best_idx]),
            shadow_penalty_best=float(best_sh_pen),
            shadow_max_force_N=float(max_sh_force),
            n_shadow_evals=int(n_sh),
        )

    def rehearse_closed_loop(
        self,
        obs_seq_att1: np.ndarray,
        act_seq_att1: np.ndarray,
        env: CountedMultiObjArenaEnv7CBis,
        handle: OpaqueWorldHandle,
        rng: np.random.Generator,
        agent: Optional[NativeBrainV4_7CBisAgent] = None,
        use_shadow: bool = True,
    ) -> DreamRehearsalResult7CBis:
        """Closed-loop pure-sensory pessimistic dreaming + 60-step 0.0 N Empty-Hand Shadow."""
        return self._run_unified_pessimistic_cem(
            obs_seq_att1, act_seq_att1, env, handle, rng,
            mode="closed_loop_pessimistic", agent=agent, use_shadow=use_shadow,
        )

    def rehearse_open_loop_chunk(
        self,
        obs_seq_att1: np.ndarray,
        act_seq_att1: np.ndarray,
        env: CountedMultiObjArenaEnv7CBis,
        handle: OpaqueWorldHandle,
        rng: np.random.Generator,
        use_shadow: bool = True,
    ) -> DreamRehearsalResult7CBis:
        """Open-loop action-chunk dreaming + unified 60-step 0.0 N Empty-Hand Shadow."""
        return self._run_unified_pessimistic_cem(
            obs_seq_att1, act_seq_att1, env, handle, rng,
            mode="open_loop_chunk", agent=None, use_shadow=use_shadow,
        )

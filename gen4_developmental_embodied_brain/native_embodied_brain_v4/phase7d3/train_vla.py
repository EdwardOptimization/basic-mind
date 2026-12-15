"""Retrain the unchanged static baseline with its own 40 × (1 + 1 + 16 + 16) C episodes."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import ACT_DIM, CountedMultiObjArenaEnv7CBis
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_brain_agent import compute_closed_loop_reflex_torch
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_dream_planner import make_open_loop_spline_policy
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import InnateSpinalForceGuard
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_trainer import (
    _fit_vla_awr,
    _sample_blind_suite_c_theta,
    _sample_blind_suite_c_spline,
    make_blind_tactile_probe_policy,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vla_baseline import StaticActionChunkVLA7CBis
from .budget import backbone, calibrated, examples, protect_rng, state_copy
from .collect import CACHE, SEED, VLA, probe_handles, train_handles


def train_static(device="cuda", root=CACHE):
    ledger, (v_inf, v_a, v_b) = examples(VLA, root)
    env = CountedMultiObjArenaEnv7CBis(ledger, horizon=120)
    _, tr_a, tr_b = train_handles(env)
    tr_c_vla = probe_handles(env)
    n_suite_c_closed_per_w = n_suite_c_open_per_w = 16
    seed_pretrain, ep_stage2_refine, suite_c_budget = SEED, 48, len(tr_c_vla) * 34
    rng_vla = np.random.default_rng(seed_pretrain + 1004)
    vla_ag = StaticActionChunkVLA7CBis(
        backbone(root), chunk_len=8, hidden_dim=128, seed=seed_pretrain + 1004
    )
    # 100% World-, Modality-, AND Inertia-Matched Suite-C interaction budget for VLA (EXACTLY `suite_c_budget` = 1,360 eps):
    # Matches native collection 1-to-1 per world: 1 blind probe + 1 VLA Attempt-1 + 16 blind closed (320 lo + 320 hi)
    # + 16 blind open (320 lo + 320 hi), always conditioned on THAT SAME world's observed `intent_obs0`!
    v_c = []
    v_c_probes = []
    ref_guard_v = InnateSpinalForceGuard()
    for h_c in tr_c_vla:
        o_vp = env.rollout_opaque(
            h_c,
            make_blind_tactile_probe_policy(env.horizon),
            rng_vla,
            category="train:Static_ActionChunk_VLA_Baseline",
        )
        v_c.append(o_vp)
        v_c_probes.append(o_vp)
        vla_ag.reset_episode()
        o_va1 = env.rollout_opaque(
            h_c, vla_ag.act, rng_vla, category="train:Static_ActionChunk_VLA_Baseline"
        )
        v_c.append(o_va1)
        intent_v = o_va1.obs_seq[0, 22:26]
        for _ in range(int(n_suite_c_closed_per_w)):
            th = _sample_blind_suite_c_theta(rng_vla, intent_v)
            s_l = torch.zeros(1, dtype=torch.float32)
            th_t = torch.from_numpy(th)

            def pol_vc(obs: np.ndarray, _th=th_t, _sl=[s_l]) -> np.ndarray:
                with torch.no_grad():
                    o_t = torch.from_numpy(np.asarray(obs[:22], dtype=np.float32))
                    u_r, sn, g_sh = compute_closed_loop_reflex_torch(o_t[:10], o_t[10:22], _sl[0], _th)
                    _sl[0] = sn
                    gv = ref_guard_v(o_t[21] + g_sh.squeeze(-1), 0.5 * (o_t[10] + o_t[11]))
                    return np.clip((torch.tanh(u_r) * (0.55 + 0.45 * gv)).numpy(), -1.0, 1.0).astype(
                        np.float32
                    )

            v_c.append(
                env.rollout_opaque(
                    h_c, pol_vc, rng_vla, category="train:Static_ActionChunk_VLA_Baseline"
                )
            )
        for _ in range(int(n_suite_c_open_per_w)):
            kn = _sample_blind_suite_c_spline(rng_vla, intent_v)
            v_c.append(
                env.rollout_opaque(
                    h_c,
                    make_open_loop_spline_policy(kn, horizon=env.horizon),
                    rng_vla,
                    category="train:Static_ActionChunk_VLA_Baseline",
                )
            )
    if len(v_c) != suite_c_budget:
        raise AssertionError(f"VLA Suite-C matched budget mismatch: {len(v_c)} != {suite_c_budget}")

    calibration = calibrated(vla_ag.vision_encoder, v_inf + v_a, seed_pretrain + 1094, device)
    l_vla1 = _fit_vla_awr(
        vla_ag,
        v_inf + v_a + v_b + v_c,
        epochs=60,
        lr=2.5e-3,
        seed=seed_pretrain + 1104,
        device=device,
        extra_probe_outcomes=v_c_probes[:24],
    )

    v_ref = []
    ref_handles = tr_a + tr_b
    for ep in range(int(ep_stage2_refine)):
        h = ref_handles[ep % len(ref_handles)]
        vla_ag.reset_episode()
        ns = float(rng_vla.uniform(0.02, 0.07))

        def pol_v(obs: np.ndarray, _ag=vla_ag, _ns=ns) -> np.ndarray:
            return np.clip(
                _ag.act(obs) + rng_vla.normal(0.0, _ns, size=ACT_DIM).astype(np.float32), -1.0, 1.0
            )

        v_ref.append(
            env.rollout_opaque(h, pol_v, rng_vla, category="train:Static_ActionChunk_VLA_Baseline")
        )
    l_vla2 = _fit_vla_awr(
        vla_ag,
        v_inf[-96:] + v_a + v_b + v_c + v_ref,
        epochs=60,
        lr=2.0e-3,
        seed=seed_pretrain + 1204,
        device=device,
        extra_probe_outcomes=v_c_probes[:24],
    )

    # Hard assert 100% policy-relevant physical exposure parity across ALL 4 optimized arms!
    assert ledger.arm_train_episodes == {VLA: 3384}
    stats = dict(
        loss_s1=l_vla1,
        loss_s2=l_vla2,
        calibration=calibration,
        high_rew_A=sum(o.ep_reward >= 4.0 for o in v_a),
        high_rew_B=sum(o.ep_reward >= 8.0 for o in v_b),
        high_rew_C=int(sum(o.ep_reward >= 2.8 for o in v_c)),
    )
    print(stats, asdict(ledger), flush=True)
    return dict(model=state_copy(vla_ag), ledger=asdict(ledger), stats=stats)


if __name__ == "__main__":
    torch.set_num_threads(16)
    path = CACHE / VLA / "learner.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.save(protect_rng(train_static), path)

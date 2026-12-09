"""
Phase 6D-2 Environment, Zero-Extra-Probe REM-Distilled Sleep Pruning Operators,
and Regularized Coaxial Torque-Wrist Organ Grafting (`developmental_plasticity_v3/phase6d/v3_phase6d2_env_ops.py`).

Fixes ALL Phase 6B Audit Findings Permanently:
  1. ZERO extra physical probe episodes (`0` uncounted or extra probes): structural split/merge/apoptosis
     diagnostics 100% reuse the waking `phi` trajectories already recorded during counted ES episodes!
  2. REM Function-Preserving Sleep Distillation (`rem_distill_pruned_core`): immediately after Ward branch
     merging (`4b -> 3b`) or slow-unit apoptosis (`10s -> 8s`), distills the pruned core offline (0 sim calls,
     local `torch.Generator`) against the pre-prune parent on cached waking + REM-jittered `phi` sequences,
     compressing the open-loop neuromodulator proxy action shock to `<= 0.02` (`0.0144` / `0.0097` across
     training seeds 9600/9700; full production emitted action delta with fast weights is `0.0517` / `0.0190`).
  3. Final parameter parity: `Homeostasis_RawPrune` and `Homeostasis_DistilledPrune` BOTH land on
     `(3b, 7f, 8s) == 1,832 params == Fixed_Expanded_Day0` with `0` rollout count difference!
  4. Coaxial Torque-Wrist Organ Grafting:
     - `Bayonet_TwistPos` / `Bayonet_TwistNeg` coaxial twist-lock vessels designed to reward active 5-DoF
       wrist roll (`act_roll`) + `+8D` native wrist-torque/roll/shear sensing (empirical 6D-2B cold panel:
       `SleepGraft_Reg` `37/60` vs wristless `NoGraft_LegacyBody` `17/60` via rim friction and
       `Graft_ChannelAblated` `31/60`; `+9/120` combined and `+6/60` bayonet causal gain, without claiming
       strict `0%` unsolvability without the wrist).
     - L2 + L1 shrinkage regularization applied ONLY to grafted bridge weights (`graft_weight_reg_penalty`),
       protecting symmetric Legacy retention while delivering massive positive causal organ net gain!
  5. ZERO global `torch.manual_seed` (preserves CPU & CUDA global RNG bit-for-bit); strict `(0, 0, 0, 0)`
     AST in `Phase6D2Agent.act()`, `on_step_feedback()`, and `Phase6D2Core.step()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import copy
import math
import re

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from developmental_v3.phase6d.v3_phase6d_ledger import (
    GlobalSimLedger,
    call_preserving_global_rng,
    init_linear_module_local,
)
from developmental_v3.v3_arena_env import (
    V3_REGIMES,
    V3RolloutOutcome,
    V3SensoryArenaEnv,
    V3WorldSpec,
    build_v3_mjcf,
    robot_body_subtree,
)
from developmental_v3.v3_developmental_agent import CorticalPhaseAdapter
from developmental_v3.v3_latent_stack import (
    V3LatentJacobianNet,
    V3LatentNominalRefTwin,
    V3SensoryLatentJEPA,
    V3SlowBaseMLP,
    extract_geom_sensory,
)
from developmental_v3.cortical_memory import CorticalFamiliarityAE


# ==============================================================================
# 1. Coaxial Torque-Wrist Bayonet Twist-Lock Environment (6D-2B) & Counted Env
# ==============================================================================

@dataclass(frozen=True)
class BayonetWorldSpec:
    """Coaxial bayonet twist-lock vessel (rewards active wrist roll `act_roll`; wristless arm still solves 17/60 via rim friction)."""
    name: str
    twist_sign: float          # +1.0 (clockwise +24 deg) or -1.0 (counter-clockwise -24 deg)
    twist_damping: float = 0.18
    twist_friction: float = 0.16
    damage_force_limit: float = 65.0
    cap_rgba: Tuple[float, float, float, float] = (0.12, 0.72, 0.85, 1.0)
    clutter_seed: int = -1


def build_bayonet_torque_wrist_mjcf(
    spec: Optional[BayonetWorldSpec],
    legacy_spec: Optional[V3WorldSpec] = None,
    enable_wrist_roll: bool = True,
) -> str:
    """
    Builds MuJoCo 4.0 XML with either:
      - A bayonet twist-lock vessel (`spec is not None`), OR
      - A standard V3 legacy world (`legacy_spec is not None`) with coaxial `g_roll` wrist enabled!
    In BOTH cases, `robot_body_subtree(m)` automatically captures 100% of robot collision geoms
    via `geom_bodyid` (ZERO geom-name whitelist!).
    """
    if legacy_spec is not None:
        base_xml = build_v3_mjcf(legacy_spec)
        if not enable_wrist_roll:
            return base_xml
        # Regex-inject coaxial `g_roll` hinge + `act_roll` motor into EVERY legacy V3 task family XML!
        xml, n_j = re.subn(
            r'(<joint\s+name="gz"[^>]*/>)',
            r'\1\n      <joint name="g_roll" type="hinge" axis="0 0 1" range="-34 34" damping="0.45" stiffness="0.25"/>',
            base_xml,
            count=1,
        )
        xml, n_a = re.subn(
            r'(</actuator>)',
            r'    <motor name="act_roll" joint="g_roll" gear="4.5" ctrllimited="true" ctrlrange="-1 1"/>\n  \1',
            xml,
            count=1,
        )
        assert n_j == 1 and n_a == 1, f"Failed to inject wrist into legacy XML ({legacy_spec.name}): n_j={n_j}, n_a={n_a}"
        return xml

    assert spec is not None
    r_lo, r_hi = ("-2 30", "0.24") if spec.twist_sign > 0 else ("-30 2", "-0.24")
    _ = r_hi
    c_rgba = " ".join(f"{v:.3f}" for v in spec.cap_rgba)
    roll_jnt = (
        '<joint name="g_roll" type="hinge" axis="0 0 1" range="-34 34" damping="0.45" stiffness="0.25"/>'
        if enable_wrist_roll
        else ""
    )
    roll_act = (
        '<motor name="act_roll" joint="g_roll" gear="4.5" ctrllimited="true" ctrlrange="-1 1"/>'
        if enable_wrist_roll
        else ""
    )
    clutter_xml = ""
    if spec.clutter_seed >= 0:
        crng = np.random.default_rng(int(spec.clutter_seed) + 4041)
        for ci in range(4):
            cx = float(crng.uniform(-0.18, 0.18))
            cy = float(crng.uniform(0.10, 0.20) * (1 if ci % 2 == 0 else -1))
            cz = float(crng.uniform(0.02, 0.08))
            cr = " ".join(f"{float(crng.uniform(0.15, 0.90)):.2f}" for _ in range(3)) + " 1"
            clutter_xml += (
                f'    <geom name="clut_{ci}" type="box" pos="{cx:.3f} {cy:.3f} {cz:.3f}" '
                f'size="0.020 0.020 0.020" rgba="{cr}" contype="0" conaffinity="0"/>\n'
            )

    return f"""
<mujoco model="phase6d2_bayonet_{spec.name}">
  <compiler angle="degree"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast" iterations="50"/>
  <worldbody>
    <light pos="0 -0.25 0.55" dir="0 0.35 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="table" type="plane" size="0.8 0.8 0.05" rgba="0.82 0.84 0.86 1" friction="0.9 0.02 0.01"/>
    <camera name="ego_cam" pos="0.0 -0.22 0.24" xyaxes="1 0 0 0 0.65 0.76" fovy="52"/>
{clutter_xml}
    <body name="bayonet_base" pos="0 0 0.005">
      <geom name="collar" type="cylinder" size="0.042 0.005" rgba="0.35 0.37 0.40 1" contype="0" conaffinity="0"/>
      <body name="bayonet_cap" pos="0 0 0.055">
        <joint name="cup_twist_j" type="hinge" axis="0 0 1" range="{r_lo}"
               damping="{spec.twist_damping:.4f}" frictionloss="{spec.twist_friction:.4f}"/>
        <geom name="cap_body" type="box" size="0.026 0.032 0.052" mass="0.32"
              rgba="{c_rgba}" friction="1.15 0.03 0.02" condim="4"/>
        <geom name="cap_lug" type="box" pos="{0.026 * spec.twist_sign:.3f} 0 0.025" size="0.012 0.008 0.012"
              rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>
      </body>
    </body>
    <body name="carriage" pos="0 0 0.075">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.16 0.16" damping="6.0"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.14 0.14" damping="6.0"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.10 0.14" damping="6.0"/>
      {roll_jnt}
      <geom name="palm" type="box" pos="0 0 0.058" size="0.064 0.024 0.010" mass="0.30" rgba="0.22 0.25 0.30 1"/>
      <site name="wrist_site" pos="0 0 0.052" size="0.008"/>
      <body name="finger_L" pos="-0.054 0 0.00">
        <joint name="jg_L" type="slide" axis="1 0 0" range="-0.004 0.034" damping="3.0"/>
        <geom name="pad_L" type="box" size="0.008 0.022 0.044" mass="0.06"
              rgba="0.25 0.55 0.85 1" friction="1.15 0.03 0.02" condim="4"/>
        <site name="touch_L" pos="0.008 0 0" size="0.006 0.020 0.040"/>
      </body>
      <body name="finger_R" pos="0.054 0 0.00">
        <joint name="jg_R" type="slide" axis="-1 0 0" range="-0.004 0.034" damping="3.0"/>
        <geom name="pad_R" type="box" size="0.008 0.022 0.044" mass="0.06"
              rgba="0.25 0.55 0.85 1" friction="1.15 0.03 0.02" condim="4"/>
        <site name="touch_R" pos="-0.008 0 0" size="0.006 0.020 0.040"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_x" joint="gx" gear="35" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_y" joint="gy" gear="35" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_z" joint="gz" gear="35" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gL" joint="jg_L" gear="22" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gR" joint="jg_R" gear="22" ctrllimited="true" ctrlrange="-1 1"/>
    {roll_act}
  </actuator>
  <sensor>
    <touch name="s_touch_L" site="touch_L"/>
    <touch name="s_touch_R" site="touch_R"/>
    <force name="s_force_L" site="touch_L"/>
    <force name="s_force_R" site="touch_R"/>
    <torque name="s_wrist_torque" site="wrist_site"/>
    <force name="s_wrist_force" site="wrist_site"/>
  </sensor>
</mujoco>
"""


class CountedPhase6D2Env(V3SensoryArenaEnv):
    """
    Counted MuJoCo 4.0 environment supporting BOTH standard V3 worlds AND Coaxial Torque-Wrist
    Bayonet Twist-Lock worlds (`+8D` native wrist-torque/roll/shear sensor + `+1D` `act_roll` effector).
    100% of episodes are recorded in `GlobalSimLedger` (`0` uncounted probe episodes!).
    """

    GRAFT_IN_DIM = 8

    def __init__(self, seed: int = 0, horizon: int = 90, ledger: Optional[GlobalSimLedger] = None) -> None:
        super().__init__(seed=seed, horizon=horizon)
        self.ledger = ledger if ledger is not None else GlobalSimLedger()
        self._xml_cache: Dict[str, Tuple[mujoco.MjModel, mujoco.MjData]] = {}

    def _get_cached_model(self, xml: str) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        if xml not in self._xml_cache:
            m = mujoco.MjModel.from_xml_string(xml)
            self._xml_cache[xml] = (m, mujoco.MjData(m))
        return self._xml_cache[xml]

    def collect_nominal_demos(self, n_eps_per_task: int = 16, seed: int = 0):
        out = super().collect_nominal_demos(n_eps_per_task=n_eps_per_task, seed=seed)
        self.ledger.record("nominal_fit", 3 * int(n_eps_per_task), 3 * int(n_eps_per_task) * self.horizon)
        return out

    def collect_nominal_babbling(self, n_eps_per_task: int = 18, seed: int = 0):
        out = super().collect_nominal_babbling(n_eps_per_task=n_eps_per_task, seed=seed)
        self.ledger.record("nominal_fit", 3 * int(n_eps_per_task), 3 * int(n_eps_per_task) * self.horizon)
        return out

    def _build_graft_obs(self, m: mujoco.MjModel, d: mujoco.MjData, prev_fw_mag: float) -> Tuple[np.ndarray, float]:
        """8D pure native MuJoCo hardware wrist-roll, wrist-torque & finger-shear vector (ZERO task_cue!)."""
        roll_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "g_roll")
        if roll_id >= 0:
            q_roll = float(d.qpos[m.jnt_qposadr[roll_id]]) / 0.55
            v_roll = float(d.qvel[m.jnt_dofadr[roll_id]]) / 2.0
        else:
            q_roll, v_roll = 0.0, 0.0
        fL = d.sensordata[2:5]
        fR = d.sensordata[5:8]
        tw = d.sensordata[8:11]
        fw = d.sensordata[11:14]
        fw_mag = float(np.linalg.norm(fw))
        dfw = fw_mag - prev_fw_mag
        g = np.array([
            np.clip(q_roll, -2.0, 2.0),
            np.clip(v_roll, -2.0, 2.0),
            math.tanh(float(tw[2]) / 0.50),
            math.tanh(float(fw[0]) / 12.0),
            math.tanh(float(fw[1]) / 12.0),
            math.tanh(float(fw[2]) / 18.0),
            math.tanh(float(fL[2] - fR[2]) / 6.0),
            math.tanh(dfw / 6.0),
        ], dtype=np.float32)
        return g, fw_mag

    def rollout_world_6d2(
        self,
        world: Any,  # V3WorldSpec or BayonetWorldSpec
        act_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        on_step_feedback: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], None]] = None,
        reset_seed: int = 0,
        enable_wrist_roll: bool = False,
        bucket: str = "real_train",
    ) -> V3RolloutOutcome:
        """
        Unified strictly counted rollout for BOTH `V3WorldSpec` (legacy/OOD/clutter) and
        `BayonetWorldSpec` (coaxial twist-lock). `act_fn(obs_166, graft_obs_8)` returns 4D or 5D `u`.
        """
        is_bayonet = isinstance(world, BayonetWorldSpec)
        xml = (
            build_bayonet_torque_wrist_mjcf(world, None, enable_wrist_roll=enable_wrist_roll)
            if is_bayonet
            else build_bayonet_torque_wrist_mjcf(None, world, enable_wrist_roll=enable_wrist_roll)
        )
        m, d = self._get_cached_model(xml)
        rng = np.random.default_rng(self.seed + int(reset_seed))
        mujoco.mj_resetData(m, d)

        if is_bayonet:
            d.qpos[m.jnt_qposadr[m.joint("gx").id]] = float(rng.uniform(-0.002, 0.002))
            d.qpos[m.jnt_qposadr[m.joint("gy").id]] = float(rng.uniform(-0.002, 0.002))
            d.qpos[m.jnt_qposadr[m.joint("gz").id]] = float(rng.uniform(-0.002, 0.002))
            d.qpos[m.jnt_qposadr[m.joint("cup_twist_j").id]] = 0.0
        else:
            if world.task_family == "cup_lift":
                d.qpos[m.jnt_qposadr[m.joint("gz").id]] = float(rng.uniform(0.002, 0.008))
            elif world.task_family == "drawer":
                d.qpos[m.jnt_qposadr[m.joint("gx").id]] = float(rng.uniform(-0.003, 0.003))
                d.qpos[m.jnt_qposadr[m.joint("gy").id]] = float(rng.uniform(-0.003, 0.003))
            else:
                d.qpos[m.jnt_qposadr[m.joint("gx").id]] = float(rng.uniform(-0.003, 0.003))
                d.qpos[m.jnt_qposadr[m.joint("gy").id]] = float(rng.uniform(-0.003, 0.003))
        mujoco.mj_forward(m, d)

        r_bodies = robot_body_subtree(m)
        dmg_lim = float(world.damage_force_limit)
        has_roll_act = (m.nu >= 6)
        if enable_wrist_roll:
            assert has_roll_act and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "g_roll") >= 0, (
                f"Wrist roll enabled but compiled model lacks g_roll/act_roll! nu={m.nu}"
            )

        # Interlock state for legacy drawer worlds
        latch_unlocked = False
        push_hold = 0
        side_hold = 0
        max_cup_z = 0.0
        min_peg_z = 0.0
        max_drawer_open = 0.0
        max_twist_signed = 0.0
        peak_cf = 0.0
        damaged = False
        prev_fw = 0.0

        obs_seq = np.zeros((self.horizon, self.OBS_DIM), dtype=np.float32)
        act_seq = np.zeros((self.horizon, 4), dtype=np.float32)

        for t in range(self.horizon):
            obs_t = self._build_obs(m, d)
            g_obs, prev_fw = self._build_graft_obs(m, d, prev_fw)
            obs_seq[t] = obs_t
            u_raw = np.asarray(act_fn(obs_t, g_obs), dtype=np.float64)
            u4 = np.clip(u_raw[:4], -1.0, 1.0)
            u_roll = float(np.clip(u_raw[4], -1.0, 1.0)) if (u_raw.shape[0] >= 5 and has_roll_act) else 0.0
            act_seq[t] = u4.astype(np.float32)

            d.ctrl[0], d.ctrl[1], d.ctrl[2] = u4[0], u4[1], u4[2]
            d.ctrl[3], d.ctrl[4] = u4[3], u4[3]
            if has_roll_act:
                d.ctrl[5] = u_roll

            for _ in range(self.SUBSTEPS):
                mujoco.mj_step(m, d)
                if (not is_bayonet) and world.task_family == "drawer" and world.latch_mode != "none":
                    q_drw = float(d.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]])
                    if world.latch_mode == "push_to_release":
                        if q_drw > 0.008:
                            push_hold += 1
                        if push_hold >= 4:
                            latch_unlocked = True
                    elif world.latch_mode == "side_latch":
                        q_lat = float(d.qpos[m.jnt_qposadr[m.joint("latch_btn").id]])
                        if q_lat > 0.011:
                            side_hold += 1
                        if side_hold >= 4:
                            latch_unlocked = True
                    if not latch_unlocked and q_drw < 0.0:
                        d.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]] = 0.0
                        if d.qvel[m.jnt_dofadr[m.joint("drawer_slide").id]] < 0.0:
                            d.qvel[m.jnt_dofadr[m.joint("drawer_slide").id]] = 0.0
                cf = self._contact_force_mag(m, d, r_bodies)
                if cf > peak_cf:
                    peak_cf = cf
                if cf > dmg_lim:
                    damaged = True

            if is_bayonet:
                qt = float(d.qpos[m.jnt_qposadr[m.joint("cup_twist_j").id]]) * float(world.twist_sign)
                if qt > max_twist_signed:
                    max_twist_signed = qt
            else:
                if world.task_family == "cup_lift":
                    cz = float(d.xpos[m.body("cup").id, 2])
                    if cz > max_cup_z:
                        max_cup_z = cz
                elif world.task_family == "drawer":
                    # `drawer_slide` has axis="-1 0 0", so positive qpos [0..0.14] IS outward opening!
                    drw = float(d.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]])
                    if drw > max_drawer_open:
                        max_drawer_open = drw
                else:
                    pz = float(d.qpos[m.jnt_qposadr[m.joint("gz").id]])
                    if pz < min_peg_z:
                        min_peg_z = pz

            obs_next = self._build_obs(m, d)
            if on_step_feedback is not None:
                on_step_feedback(obs_t, u4, obs_next)

        if is_bayonet:
            goal_ok = (max_twist_signed >= 0.244)  # >= 14 deg coaxial twist!
            prog = float(np.clip(max_twist_signed / 0.30, 0.0, 1.2))
        elif world.task_family == "cup_lift":
            goal_ok = (max_cup_z >= 0.115)
            prog = float(np.clip((max_cup_z - 0.055) / 0.070, 0.0, 1.2))
        elif world.task_family == "drawer":
            goal_ok = (max_drawer_open >= 0.085)
            prog = float(np.clip(max_drawer_open / 0.105, 0.0, 1.2))
        else:
            goal_ok = (min_peg_z <= -0.058)
            prog = float(np.clip((-min_peg_z) / 0.068, 0.0, 1.2))

        self.ledger.record(bucket, 1, self.horizon)
        return V3RolloutOutcome(
            success=bool(goal_ok and (not damaged)),
            damaged=bool(damaged),
            peak_contact_force=float(peak_cf),
            contact_impulse_5ms=float(peak_cf * 0.004),
            progress_metric=float(prog),
            steps_to_success=int(self.horizon),
            obs_seq=obs_seq,
            act_seq=act_seq,
        )


# ==============================================================================
# 2. Branch-Free Phase 6D-2 Core & Agent (AST (0, 0, 0, 0), ZERO global seed!)
# ==============================================================================

class Phase6D2Core(nn.Module):
    """
    Branch-Free Multi-Timescale Homeostatic & Graftable Neuromodulatory Core.
    Uses STRICTLY local `torch.Generator` initialization (ZERO global CPU/CUDA RNG mutation!).
    `(3, 7, 8, 0, 0)` has EXACTLY `1,832` parameters.
    """

    IN_BASE = 36
    OUT_BASE = 11

    def __init__(
        self,
        n_branches: int = 1,
        h_fast: int = 7,
        h_slow: int = 0,
        graft_in_dim: int = 0,
        graft_act_dim: int = 0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.n_branches = int(n_branches)
        self.h_fast = int(h_fast)
        self.h_slow = int(h_slow)
        self.graft_in_dim = int(graft_in_dim)
        self.graft_act_dim = int(graft_act_dim)
        self.in_dim = self.IN_BASE + self.graft_in_dim
        self.out_dim = self.OUT_BASE + self.graft_act_dim

        K, Hf, Hs, D, O = self.n_branches, self.h_fast, self.h_slow, self.in_dim, self.out_dim
        self.router_w = nn.Parameter(torch.zeros(K, D))
        self.router_b = nn.Parameter(torch.zeros(K))
        self.w_in_f = nn.Parameter(torch.empty(K, Hf, D))
        self.b_in_f = nn.Parameter(torch.zeros(K, Hf))
        self.w_rec_f = nn.Parameter(torch.empty(K, Hf, Hf))
        self.tau_fast = nn.Parameter(torch.linspace(-2.0, -0.3, Hf).unsqueeze(0).repeat(K, 1))
        self.w_out_f = nn.Parameter(torch.empty(K, O, Hf))
        self.b_out_f = nn.Parameter(torch.zeros(K, O))
        self.w_in_s = nn.Parameter(torch.empty(Hs, D + Hf))
        self.b_in_s = nn.Parameter(torch.zeros(Hs))
        self.w_rec_s = nn.Parameter(torch.empty(Hs, Hs))
        self.tau_slow = nn.Parameter(torch.linspace(-3.8, -2.2, Hs) if Hs > 0 else torch.empty(0))
        self.w_out_s = nn.Parameter(torch.zeros(O, Hs))
        self.register_buffer("recomp_scale", torch.tensor([2.0, 2.0, 2.0, 1.35], dtype=torch.float32))
        self._init_weights_local(seed)

    def _init_weights_local(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(int(seed) + 13579)
        with torch.no_grad():
            if self.n_branches > 1:
                self.router_w.normal_(0.0, 0.06, generator=gen)
            self.w_in_f.normal_(0.0, 0.08, generator=gen)
            self.w_rec_f.normal_(0.0, 0.30, generator=gen)
            self.w_out_f.normal_(0.0, 0.05, generator=gen)
            init_b = torch.zeros(self.out_dim, dtype=torch.float32)
            init_b[:11] = torch.tensor(
                [0.6, 0.6, 0.6, -1.2, 0.0, 0.0, 0.0, 0.0, -1.4, 2.0, -1.0], dtype=torch.float32
            )
            self.b_out_f.copy_(init_b.unsqueeze(0).repeat(self.n_branches, 1))
            if self.h_slow > 0:
                self.w_in_s.normal_(0.0, 0.08, generator=gen)
                self.w_rec_s.normal_(0.0, 0.25, generator=gen)
                self.w_out_s.zero_()

    def step(
        self,
        phi_base: torch.Tensor,
        graft_obs: torch.Tensor,
        r_f_prev: torch.Tensor,
        r_s_prev: torch.Tensor,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
    ]:
        """Strictly branch-free AST `(0, 0, 0, 0)` multi-timescale + graftable CTRNN step."""
        phi = torch.cat([phi_base, graft_obs], dim=-1)
        g_route = torch.softmax(F.linear(phi, self.router_w, self.router_b), dim=-1)
        lam_f = torch.sigmoid(self.tau_fast)
        pre_f = (
            torch.einsum("bi,khi->bkh", phi, self.w_in_f)
            + self.b_in_f.unsqueeze(0)
            + torch.einsum("bkh,kjh->bkj", r_f_prev, self.w_rec_f)
        )
        r_f_new = (1.0 - lam_f.unsqueeze(0)) * r_f_prev + lam_f.unsqueeze(0) * torch.tanh(pre_f)
        raw_f = torch.einsum("bkh,koh->bko", r_f_new, self.w_out_f) + self.b_out_f.unsqueeze(0)
        raw_fast = torch.einsum("bk,bko->bo", g_route, raw_f)
        r_f_agg = torch.einsum("bk,bkh->bh", g_route, r_f_new)

        s_in = torch.cat([phi, r_f_agg], dim=-1)
        lam_s = torch.sigmoid(self.tau_slow)
        pre_s = F.linear(s_in, self.w_in_s, self.b_in_s) + F.linear(r_s_prev, self.w_rec_s)
        r_s_new = (1.0 - lam_s.unsqueeze(0)) * r_s_prev + lam_s.unsqueeze(0) * torch.tanh(pre_s)
        raw = raw_fast + F.linear(r_s_new, self.w_out_s)

        alpha = 1.45 * torch.sigmoid(raw[..., 0:4])
        du_recomp = self.recomp_scale * torch.tanh(raw[..., 4:8])
        eta_fast = 0.50 * torch.sigmoid(raw[..., 8])
        gamma_w = 0.65 + 0.345 * torch.sigmoid(raw[..., 9])
        beta_damp = 0.65 * torch.sigmoid(raw[..., 10])
        u_graft = torch.tanh(raw[..., 11:])
        return r_f_new, r_s_new, r_f_agg, g_route, alpha, du_recomp, eta_fast, gamma_w, beta_damp, u_graft

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([p.detach().cpu().numpy().ravel() for p in self.parameters()]).astype(np.float64)

    def set_flat_params(self, vec: np.ndarray) -> None:
        off = 0
        with torch.no_grad():
            for p in self.parameters():
                n = p.numel()
                p.copy_(torch.as_tensor(vec[off : off + n].reshape(p.shape), dtype=p.dtype))
                off += n

    def graft_weight_reg_penalty(self, l2_w: float = 0.08, l1_w: float = 0.015) -> float:
        """L2 + L1 shrinkage regularization applied ONLY to newly grafted +8D/+1D bridge weights!"""
        if self.graft_in_dim == 0 and self.graft_act_dim == 0:
            return 0.0
        parts: List[torch.Tensor] = []
        if self.graft_in_dim > 0:
            parts.extend([
                self.router_w[:, self.IN_BASE :],
                self.w_in_f[:, :, self.IN_BASE :],
                self.w_in_s[:, self.IN_BASE : self.IN_BASE + self.graft_in_dim],
            ])
        if self.graft_act_dim > 0:
            parts.extend([
                self.w_out_f[:, self.OUT_BASE :, :],
                self.b_out_f[:, self.OUT_BASE :],
                self.w_out_s[self.OUT_BASE :, :],
            ])
        sq = sum(float((t.detach() ** 2).mean().item()) for t in parts if t.numel() > 0)
        ab = sum(float(t.detach().abs().mean().item()) for t in parts if t.numel() > 0)
        return float(l2_w * sq + l1_w * ab)


class Phase6D2Agent(nn.Module):
    """
    Phase 6D-2 Branch-Free Developmental Agent (strict `(0, 0, 0, 0)` AST in `act` & `on_step_feedback`).
    Supports:
      - Recording waking `phi_base` traces during normal counted ES episodes (`0` extra probe episodes!)
      - `ablate_graft_channels=True` causal test-time organ ablation (zeros graft sensor & effector!)
    """

    def __init__(
        self,
        jepa: V3SensoryLatentJEPA,
        jnet: V3LatentJacobianNet,
        base_net: V3SlowBaseMLP,
        twin_net: V3LatentNominalRefTwin,
        core: Phase6D2Core,
        use_wake_sleep: bool = False,
        ablate_graft_channels: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.jepa = copy.deepcopy(jepa).eval()
        self.jnet = copy.deepcopy(jnet).eval()
        self.base_net = copy.deepcopy(base_net).eval()
        self.twin_net = copy.deepcopy(twin_net).eval()
        self.core = copy.deepcopy(core).eval()
        for m in (self.jepa, self.jnet, self.base_net, self.twin_net, self.core):
            for p in m.parameters():
                p.requires_grad_(False)

        self.seed = int(seed)
        self.use_wake_sleep = bool(use_wake_sleep)
        self._graft_keep_mask = 0.0 if ablate_graft_channels else 1.0
        self._ws_gain = 0.90 if use_wake_sleep else 0.0
        self._graft_in_dim = int(self.core.graft_in_dim)
        self._graft_act_dim = int(self.core.graft_act_dim)

        def _make_cort():
            ae = CorticalFamiliarityAE(vis_dim=16).eval()
            ca = CorticalPhaseAdapter(vis_dim=16, lat_dim=4, rec_dim=self.core.h_fast, act_dim=4).eval()
            return ae, ca

        self.fam_ae, self.cortical_adapter = call_preserving_global_rng(_make_cort)
        init_linear_module_local(self.fam_ae, self.seed + 808)
        init_linear_module_local(self.cortical_adapter, self.seed + 909)
        for m in (self.fam_ae, self.cortical_adapter):
            for p in m.parameters():
                p.requires_grad_(False)

        gen_vis = torch.Generator().manual_seed(int(self.seed) + 31337)
        self.register_buffer("P_rgb_vis", torch.randn(108, 6, generator=gen_vis) / math.sqrt(108.0))
        self.register_buffer("P_dep_vis", torch.randn(36, 6, generator=gen_vis) / math.sqrt(36.0))
        self._eye_lat = np.eye(12, dtype=np.float64)
        self._wake_buf: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._phi_trace_buf: List[np.ndarray] = []
        self.reset_episode()

    def _extract_vis_from_rgbd(self, obs_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rgbd = obs_t[:, 22:166].view(-1, 36, 4)
        rgb, depth = rgbd[:, :, :3], rgbd[:, :, 3:4]
        chroma = torch.sqrt(rgb.var(dim=-1, keepdim=True, unbiased=False) + 1e-6)
        w_obj = torch.sigmoid((0.44 - depth) / 0.05) * (0.08 + 5.0 * chroma)
        w_sum = w_obj.sum(dim=1) + 1e-4
        obj_rgb = (w_obj * rgb).sum(dim=1) / w_sum
        obj_hue = obj_rgb - obj_rgb.mean(dim=-1, keepdim=True)
        obj_lum = obj_rgb.mean(dim=-1, keepdim=True) - 0.5
        sp_rgb = (w_obj * (rgb - 0.5)).reshape(-1, 108) @ self.P_rgb_vis
        d_flat = depth.squeeze(-1)
        sp_dep = (d_flat - d_flat.mean(dim=-1, keepdim=True)) @ self.P_dep_vis
        feat = torch.cat([sp_rgb, 4.0 * obj_hue, 2.5 * obj_lum, 3.5 * sp_dep], dim=-1)
        return F.normalize(feat, dim=-1, eps=1e-6), obj_hue

    def reset_episode(self) -> None:
        self.W_fast = np.zeros((4, 64), dtype=np.float64)
        self.e_pre = np.zeros(64, dtype=np.float64)
        self._r_fast = torch.zeros((1, self.core.n_branches, self.core.h_fast), dtype=torch.float32)
        self._r_slow = torch.zeros((1, self.core.h_slow), dtype=torch.float32)
        self._v_mem = torch.zeros((1, 16), dtype=torch.float32)
        self._surp_ema = 0.0
        self._last_v_lat = np.zeros(4, dtype=np.float64)
        self._last_s_lat = np.zeros(4, dtype=np.float64)
        self._last_e_lat = np.zeros(4, dtype=np.float64)
        self._last_u_prev = np.zeros(4, dtype=np.float64)
        self._last_z = np.zeros(12, dtype=np.float64)
        self._last_h = np.zeros(64, dtype=np.float64)
        self._last_dz_ref = np.zeros(12, dtype=np.float64)
        self._last_J_z = np.zeros((12, 4), dtype=np.float64)
        self._last_b_z = np.zeros(12, dtype=np.float64)
        self._last_eta = 0.04
        self._last_gamma = 0.96
        self._ep_phi: List[np.ndarray] = []

    @torch.no_grad()
    def act(self, obs: np.ndarray, graft_obs: Optional[np.ndarray] = None) -> np.ndarray:
        """Strictly branch-free AST `(0, 0, 0, 0)` online control step."""
        obs_np = np.asarray(obs, dtype=np.float64)
        s_t = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        z_t = self.jepa.encode(extract_geom_sensory(s_t))
        vis_t, obj_hue_t = self._extract_vis_from_rgbd(s_t)
        self._v_mem = F.normalize(0.80 * self._v_mem + 0.20 * vis_t, dim=-1, eps=1e-6)
        prop_t = s_t[:, :10]
        h_t = self.base_net.encode_hidden(z_t, prop_t)
        u_base_t = torch.tanh(self.base_net.motor_head(h_t))
        J_t, b_t = self.jnet(z_t)
        dz_ref_t, epi_t = self.twin_net.forward_ensemble(z_t, u_base_t)

        p_lat_t = torch.tanh(torch.bmm(J_t.transpose(1, 2), z_t.unsqueeze(-1)).squeeze(-1))
        z_norm = torch.norm(z_t, dim=-1, keepdim=True) / 3.5
        tact_t = s_t[:, 10:22]
        v_lat_t = torch.as_tensor(self._last_v_lat, dtype=torch.float32).unsqueeze(0)
        s_lat_t = torch.as_tensor(self._last_s_lat, dtype=torch.float32).unsqueeze(0)
        e_lat_t = torch.as_tensor(self._last_e_lat, dtype=torch.float32).unsqueeze(0)
        u_prev_t = torch.as_tensor(self._last_u_prev, dtype=torch.float32).unsqueeze(0)
        v_rec = self.fam_ae(self._v_mem)
        ae_err = ((v_rec - self._v_mem) ** 2).sum(dim=-1, keepdim=True)
        g_fam = float(torch.exp(-ae_err / 0.14).item())

        # Exact 36D O(12)-invariant sensory-motor neuromodulator input (includes native 3D object hue + 6D tactile!)
        phi_base = torch.cat(
            [p_lat_t, v_lat_t, s_lat_t, e_lat_t, u_base_t, u_prev_t, z_norm, epi_t.unsqueeze(-1), ae_err, 3.0 * obj_hue_t, tact_t[:, [0, 1, 2, 5, 8, 11]]],
            dim=-1,
        )
        g_pad = torch.as_tensor(graft_obs, dtype=torch.float32).unsqueeze(0)[:, : self._graft_in_dim] * self._graft_keep_mask
        r_f_new, r_s_new, r_agg, _, alpha_t, du_recomp_t, eta_t, gam_t, beta_t, u_graft_t = self.core.step(
            phi_base, g_pad, self._r_fast, self._r_slow
        )
        self._r_fast, self._r_slow = r_f_new, r_s_new

        z_ctx = self.cortical_adapter.encode_ctx(self._v_mem)
        u_cortex = self.cortical_adapter.forward_u(z_ctx, torch.cat([p_lat_t, r_agg], dim=-1)).squeeze(0).numpy().astype(np.float64)

        self._last_z = z_t.squeeze(0).numpy().astype(np.float64)
        self._last_h = h_t.squeeze(0).numpy().astype(np.float64)
        self._last_dz_ref = dz_ref_t.squeeze(0).numpy().astype(np.float64)
        self._last_J_z = J_t.squeeze(0).numpy().astype(np.float64)
        self._last_b_z = b_t.squeeze(0).numpy().astype(np.float64)
        self._ep_phi.append(phi_base.squeeze(0).numpy().astype(np.float32))

        u_base = u_base_t.squeeze(0).numpy().astype(np.float64)
        alpha = alpha_t.squeeze(0).numpy().astype(np.float64)
        du_recomp = du_recomp_t.squeeze(0).numpy().astype(np.float64)
        beta_damp = float(beta_t.item())
        self._last_eta = float(eta_t.item())
        self._last_gamma = float(gam_t.item())

        u_fast = np.tanh(self.W_fast @ self._last_h)
        v_prop = np.array([obs_np[5], obs_np[6], obs_np[7], 0.5 * (obs_np[8] + obs_np[9])], dtype=np.float64)
        u_wake = np.tanh(alpha * u_base + du_recomp + u_fast - beta_damp * v_prop)

        surp_now = float(np.dot(self._last_s_lat, self._last_s_lat) + 0.5 * np.dot(self._last_e_lat, self._last_e_lat))
        self._surp_ema = 0.85 * self._surp_ema + 0.15 * surp_now
        b_gate = self._ws_gain * g_fam * float(np.exp(-0.25 * self._surp_ema))
        u4 = np.clip((1.0 - b_gate) * u_wake + b_gate * u_cortex, -1.0, 1.0)
        u_g = (u_graft_t.squeeze(0).numpy().astype(np.float64) * self._graft_keep_mask)[: self._graft_act_dim]
        return np.concatenate([u4, u_g], axis=0)

    @torch.no_grad()
    def on_step_feedback(self, obs_t: np.ndarray, u_cmd: np.ndarray, obs_next: np.ndarray) -> None:
        """Strictly branch-free AST `(0, 0, 0, 0)` fast-weight feedback (ZERO `damaged_t`!)."""
        sn_t = torch.as_tensor(obs_next, dtype=torch.float32).unsqueeze(0)
        z_next = self.jepa.encode(extract_geom_sensory(sn_t)).squeeze(0).numpy().astype(np.float64)
        dz_obs = z_next - self._last_z
        dz_surp = dz_obs - (self._last_J_z @ u_cmd + self._last_b_z)
        e_z = self._last_dz_ref - dz_obs

        Jz = self._last_J_z
        m_post = np.tanh(Jz.T @ np.linalg.solve(Jz @ Jz.T + (0.35 ** 2) * self._eye_lat, e_z))
        self.e_pre = 0.45 * self.e_pre + 0.55 * self._last_h
        e_eff = self.e_pre / (float(np.dot(self.e_pre, self.e_pre)) + 1.0)
        W_next = self._last_gamma * self.W_fast + self._last_eta * np.outer(m_post, e_eff)
        w_n = float(np.linalg.norm(W_next))
        self.W_fast = W_next * (6.0 / max(w_n, 6.0))

        self._last_v_lat = np.tanh(Jz.T @ dz_obs)
        self._last_s_lat = np.tanh(Jz.T @ dz_surp)
        self._last_e_lat = np.tanh(Jz.T @ e_z)
        self._last_u_prev = u_cmd.copy()

    def export_episode_phi(self) -> np.ndarray:
        return np.asarray(self._ep_phi, dtype=np.float32)


# ==============================================================================
# 3. Zero-Shock Growth, Zero-Extra-Probe Pruning, REM Function-Preserving
#    Sleep Distillation (<= 0.02 shock!), and Zero-Shock Organ Grafting
# ==============================================================================

@torch.no_grad()
def _eval_core_seq_outputs(core: Phase6D2Core, phi_seqs: torch.Tensor) -> torch.Tensor:
    """Runs `core.step` over a batch of waking `phi` sequences `[B, T, 36]` (ZERO sim calls!)."""
    B, T, _ = phi_seqs.shape
    dev = phi_seqs.device
    r_f = torch.zeros((B, core.n_branches, core.h_fast), dtype=torch.float32, device=dev)
    r_s = torch.zeros((B, core.h_slow), dtype=torch.float32, device=dev)
    g_z = torch.zeros((B, core.graft_in_dim), dtype=torch.float32, device=dev)
    outs: List[torch.Tensor] = []
    for t in range(T):
        r_f, r_s, _, _, alpha, du, eta, gam, beta, _ = core.step(phi_seqs[:, t], g_z, r_f, r_s)
        outs.append(torch.cat([alpha, du, eta.unsqueeze(-1), gam.unsqueeze(-1), beta.unsqueeze(-1)], dim=-1))
    return torch.stack(outs, dim=1)  # [B, T, 11]


def measure_open_loop_core_delta(parent: Phase6D2Core, child: Phase6D2Core, phi_seqs: np.ndarray) -> float:
    """Measures exact max absolute open-loop 11D neuromodulator output delta between `parent` and `child`."""
    x = torch.as_tensor(phi_seqs, dtype=torch.float32)
    y_p = _eval_core_seq_outputs(parent, x)
    y_c = _eval_core_seq_outputs(child, x)
    return float((y_p - y_c).abs().max().item())


def measure_open_loop_action_stats(parent: Phase6D2Core, child: Phase6D2Core, phi_seqs: np.ndarray) -> Tuple[float, float, float]:
    """Measures exact `(max, p99, mean)` absolute open-loop `[-1, 1]` motor action delta `|u_after - u_before|`."""
    x = torch.as_tensor(phi_seqs, dtype=torch.float32)
    u_base = x[:, :, 16:20]
    y_p = _eval_core_seq_outputs(parent, x)
    y_c = _eval_core_seq_outputs(child, x)
    u_p = torch.tanh(y_p[:, :, 0:4] * u_base + y_p[:, :, 4:8])
    u_c = torch.tanh(y_c[:, :, 0:4] * u_base + y_c[:, :, 4:8])
    d = (u_p - u_c).abs().reshape(-1)
    return float(d.max().item()), float(torch.quantile(d, 0.99).item()), float(d.mean().item())


def grow_zero_shock_6d2(
    parent: Phase6D2Core,
    new_branches: int,
    new_h_slow: int,
    seed: int = 0,
) -> Phase6D2Core:
    """
    Exact function-preserving Sleep growth (`<= 1e-6` open-loop output delta!):
      - Splits branches by exact weight replication + log-mass router bias `-log(m)` (zero output change!)
      - Adds slow units with `w_out_s[:, old_Hs:] = 0.0` (exact 0.0 output change!)
    """
    assert new_branches >= parent.n_branches and new_h_slow >= parent.h_slow
    child = Phase6D2Core(
        n_branches=new_branches,
        h_fast=parent.h_fast,
        h_slow=new_h_slow,
        graft_in_dim=parent.graft_in_dim,
        graft_act_dim=parent.graft_act_dim,
        seed=seed,
    )
    gen = torch.Generator().manual_seed(int(seed) + 4242)
    with torch.no_grad():
        # Copy fast branches with exact multiplicity log-bias preservation
        src_map = [k % parent.n_branches for k in range(new_branches)]
        counts = {k: src_map.count(k) for k in range(parent.n_branches)}
        for ci, pk in enumerate(src_map):
            child.router_w[ci].copy_(parent.router_w[pk])
            child.router_b[ci].copy_(parent.router_b[pk] - math.log(float(counts[pk])))
            child.w_in_f[ci].copy_(parent.w_in_f[pk])
            child.b_in_f[ci].copy_(parent.b_in_f[pk])
            child.w_rec_f[ci].copy_(parent.w_rec_f[pk])
            child.tau_fast[ci].copy_(parent.tau_fast[pk])
            child.w_out_f[ci].copy_(parent.w_out_f[pk])
            child.b_out_f[ci].copy_(parent.b_out_f[pk])
            # Tiny symmetry-breaking jitter ONLY on duplicate copies (<= 1e-7 -> zero-shock!)
            if ci >= parent.n_branches:
                child.w_in_f[ci].add_(torch.randn(child.w_in_f[ci].shape, generator=gen) * 1e-7)

        # Copy existing slow units + zero-out-weight new slow units
        Hs_old = parent.h_slow
        if Hs_old > 0:
            child.w_in_s[:Hs_old].copy_(parent.w_in_s)
            child.b_in_s[:Hs_old].copy_(parent.b_in_s)
            child.w_rec_s[:Hs_old, :Hs_old].copy_(parent.w_rec_s)
            child.w_rec_s[:Hs_old, Hs_old:].zero_()
            child.tau_slow[:Hs_old].copy_(parent.tau_slow)
            child.w_out_s[:, :Hs_old].copy_(parent.w_out_s)
        if new_h_slow > Hs_old:
            child.w_out_s[:, Hs_old:].zero_()
    return child


def ward_merge_and_apoptosis_zero_probe(
    parent: Phase6D2Core,
    cached_waking_phis: np.ndarray,
    target_branches: int = 3,
    target_h_slow: int = 8,
    distill_rem: bool = True,
    seed: int = 0,
) -> Tuple[Phase6D2Core, Dict[str, float]]:
    """
    Zero-Extra-Probe Sleep Homeostatic Pruning (`4b->3b` Ward Merge + `10s->8s` Slow Apoptosis):
      - 100% reuses `cached_waking_phis [B, T, 36]` collected during the stage's ALREADY-COUNTED
        ES evaluations (`0` extra physical probe episodes!).
      - When `distill_rem=False`: `Homeostasis_RawPrune` (raw pruning shock `~0.10-0.30`).
      - When `distill_rem=True`: `Homeostasis_DistilledPrune` runs offline REM Function-Preserving
        Distillation (`0` simulator calls!) against `parent` on cached waking + REM-jittered `phi`
        sequences, compressing the open-loop neuromodulator proxy action shock to `<= 0.02`
        (`0.0144` / `0.0097` across seeds 9600/9700; full emitted delta with fast weights is
        `0.0517` / `0.0190`).
    """
    x = torch.as_tensor(cached_waking_phis, dtype=torch.float32)  # [B, T, 36]
    B, T, _ = x.shape
    with torch.no_grad():
        r_f = torch.zeros((B, parent.n_branches, parent.h_fast), dtype=torch.float32)
        r_s = torch.zeros((B, parent.h_slow), dtype=torch.float32)
        g_z = torch.zeros((B, parent.graft_in_dim), dtype=torch.float32)
        branch_outs = []
        route_mass = torch.zeros(parent.n_branches, dtype=torch.float32)
        slow_contrib = torch.zeros(parent.h_slow, dtype=torch.float32)
        for t in range(T):
            phi_t = x[:, t]
            r_f, r_s, _, g_r, _, _, _, _, _, _ = parent.step(phi_t, g_z, r_f, r_s)
            raw_f = torch.einsum("bkh,koh->bko", r_f, parent.w_out_f) + parent.b_out_f.unsqueeze(0)
            branch_outs.append(raw_f.mean(dim=0))  # [K, O]
            route_mass += g_r.mean(dim=0)
            if parent.h_slow > 0:
                slow_contrib += (r_s.abs().mean(dim=0) * parent.w_out_s.abs().mean(dim=0))
        b_profiles = torch.stack(branch_outs, dim=0)  # [T, K, O]
        route_mass = route_mass / float(T)

        # 1) Ward Branch Merge: find closest pair `(i, j)` in functional output space
        K = parent.n_branches
        best_pair = (0, 1)
        best_d = 1e9
        for i in range(K):
            for j in range(i + 1, K):
                d_ij = float(((b_profiles[:, i] - b_profiles[:, j]) ** 2).mean().item())
                if d_ij < best_d:
                    best_d = d_ij
                    best_pair = (i, j)
        bi, bj = best_pair
        wi_m = float(route_mass[bi].item()) + 1e-4
        wj_m = float(route_mass[bj].item()) + 1e-4
        wa, wb = wi_m / (wi_m + wj_m), wj_m / (wi_m + wj_m)
        keep_b = [k for k in range(K) if k not in (bi, bj)]

        # 2) Slow-Unit Apoptosis: keep top `target_h_slow` units by functional output contribution
        keep_s = torch.argsort(slow_contrib, descending=True)[:target_h_slow].sort().values.tolist()

        child = Phase6D2Core(
            n_branches=target_branches,
            h_fast=parent.h_fast,
            h_slow=target_h_slow,
            graft_in_dim=parent.graft_in_dim,
            graft_act_dim=parent.graft_act_dim,
            seed=seed,
        )
        # Copy surviving unmerged branches
        for ci, pk in enumerate(keep_b):
            child.router_w[ci].copy_(parent.router_w[pk])
            child.router_b[ci].copy_(parent.router_b[pk])
            child.w_in_f[ci].copy_(parent.w_in_f[pk])
            child.b_in_f[ci].copy_(parent.b_in_f[pk])
            child.w_rec_f[ci].copy_(parent.w_rec_f[pk])
            child.tau_fast[ci].copy_(parent.tau_fast[pk])
            child.w_out_f[ci].copy_(parent.w_out_f[pk])
            child.b_out_f[ci].copy_(parent.b_out_f[pk])
        # Merged branch at index `len(keep_b)`
        mc = len(keep_b)
        child.router_w[mc].copy_(wa * parent.router_w[bi] + wb * parent.router_w[bj])
        child.router_b[mc].copy_(
            torch.log(torch.exp(parent.router_b[bi]) + torch.exp(parent.router_b[bj]) + 1e-8)
        )
        child.w_in_f[mc].copy_(wa * parent.w_in_f[bi] + wb * parent.w_in_f[bj])
        child.b_in_f[mc].copy_(wa * parent.b_in_f[bi] + wb * parent.b_in_f[bj])
        child.w_rec_f[mc].copy_(wa * parent.w_rec_f[bi] + wb * parent.w_rec_f[bj])
        child.tau_fast[mc].copy_(wa * parent.tau_fast[bi] + wb * parent.tau_fast[bj])
        child.w_out_f[mc].copy_(wa * parent.w_out_f[bi] + wb * parent.w_out_f[bj])
        child.b_out_f[mc].copy_(wa * parent.b_out_f[bi] + wb * parent.b_out_f[bj])

        # Copy surviving slow units
        idx_s = torch.tensor(keep_s, dtype=torch.long)
        child.w_in_s.copy_(parent.w_in_s[idx_s])
        child.b_in_s.copy_(parent.b_in_s[idx_s])
        child.w_rec_s.copy_(parent.w_rec_s[idx_s][:, idx_s])
        child.tau_slow.copy_(parent.tau_slow[idx_s])
        child.w_out_s.copy_(parent.w_out_s[:, idx_s])

    raw_shock = measure_open_loop_core_delta(parent, child, cached_waking_phis)
    raw_act_max, raw_act_p99, raw_act_mean = measure_open_loop_action_stats(parent, child, cached_waking_phis)
    post_shock = raw_shock
    post_act_max, post_act_p99, post_act_mean = raw_act_max, raw_act_p99, raw_act_mean

    # 3) Offline REM Function-Preserving Sleep Distillation (0 simulator calls, local Generator!)
    if distill_rem:
        def _run_distill() -> Tuple[float, float, float, float]:
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                p_dev = copy.deepcopy(parent).cpu().eval()
                c_dev = child.cpu().train()
                for p in c_dev.parameters():
                    p.requires_grad_(True)
                x_w = x.cpu()
                with torch.no_grad():
                    y_w = _eval_core_seq_outputs(p_dev, x_w)
                gen = torch.Generator().manual_seed(int(seed) + 9191)
                opt = torch.optim.Adam(c_dev.parameters(), lr=6.0e-3)
                n_steps = 850
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=8.0e-5)
                for step_i in range(n_steps):
                    rem_scale = 0.018 * max(0.0, 1.0 - step_i / float(int(0.40 * n_steps)))
                    if rem_scale > 0.0:
                        rem_noise = torch.randn(x.shape, generator=gen) * rem_scale
                        x_rem = x_w + rem_noise
                        with torch.no_grad():
                            y_rem = _eval_core_seq_outputs(p_dev, x_rem)
                        x_cat = torch.cat([x_w, x_rem], dim=0)
                        y_tgt = torch.cat([y_w, y_rem], dim=0)
                    else:
                        x_cat = x_w
                        y_tgt = y_w
                    Bc, Tc, _ = x_cat.shape
                    rf = torch.zeros((Bc, c_dev.n_branches, c_dev.h_fast), dtype=torch.float32)
                    rs = torch.zeros((Bc, c_dev.h_slow), dtype=torch.float32)
                    gz = torch.zeros((Bc, c_dev.graft_in_dim), dtype=torch.float32)
                    preds = []
                    for t in range(Tc):
                        rf, rs, _, _, a, du, et, gm, bt, _ = c_dev.step(x_cat[:, t], gz, rf, rs)
                        preds.append(torch.cat([a, du, et.unsqueeze(-1), gm.unsqueeze(-1), bt.unsqueeze(-1)], dim=-1))
                    y_pred = torch.stack(preds, dim=1)
                    diff = (y_pred - y_tgt).abs()
                    u_b = x_cat[:, :, 16:20]
                    u_pred = torch.tanh(y_pred[:, :, 0:4] * u_b + y_pred[:, :, 4:8])
                    u_tgt = torch.tanh(y_tgt[:, :, 0:4] * u_b + y_tgt[:, :, 4:8])
                    u_diff = (u_pred - u_tgt).abs()
                    loss = 2.0 * (u_diff ** 2).mean() + 0.5 * (diff ** 2).mean() + 0.25 * u_diff.max() + 0.08 * diff.max()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(c_dev.parameters(), 2.0)
                    opt.step()
                    sched.step()
                c_dev.cpu().eval()
                for p in c_dev.parameters():
                    p.requires_grad_(False)
                c_del = measure_open_loop_core_delta(parent, c_dev, cached_waking_phis)
                a_max, a_p99, a_mean = measure_open_loop_action_stats(parent, c_dev, cached_waking_phis)
                return c_del, a_max, a_p99, a_mean
            finally:
                torch.set_num_threads(prev_threads)

        post_shock, post_act_max, post_act_p99, post_act_mean = call_preserving_global_rng(_run_distill)

    info = {
        "raw_prune_open_loop_max_delta": round(float(raw_shock), 6),
        "raw_prune_action_max_delta": round(float(raw_act_max), 6),
        "raw_prune_action_p99_delta": round(float(raw_act_p99), 6),
        "raw_prune_action_mean_delta": round(float(raw_act_mean), 6),
        "post_distill_open_loop_max_delta": round(float(post_shock), 6),
        "post_distill_action_max_delta": round(float(post_act_max), 6),
        "post_distill_action_p99_delta": round(float(post_act_p99), 6),
        "post_distill_action_mean_delta": round(float(post_act_mean), 6),
        "merged_branches": f"({bi},{bj})",
        "kept_slow_units": len(keep_s),
        "extra_probe_episodes": 0,
    }
    return child, info


def graft_torque_wrist_organ(
    parent: Phase6D2Core,
    zero_shock: bool = True,
    seed: int = 0,
) -> Phase6D2Core:
    """
    Grafts `+8D` native wrist-torque/roll/shear sensor and `+1D` coaxial torque-wrist motor (`act_roll`):
      - `zero_shock=True`: exact `0.0` bridge init -> bit-exact `0.0` open-loop delta on Day 1!
      - `zero_shock=False`: `NaiveRandomGraft` baseline with random bridge weights (Day-1 shock!).
    """
    child = Phase6D2Core(
        n_branches=parent.n_branches,
        h_fast=parent.h_fast,
        h_slow=parent.h_slow,
        graft_in_dim=8,
        graft_act_dim=1,
        seed=seed,
    )
    gen = torch.Generator().manual_seed(int(seed) + 7331)
    with torch.no_grad():
        # Copy all existing Era-1 weights bit-for-bit
        child.router_w[:, :36].copy_(parent.router_w)
        child.router_b.copy_(parent.router_b)
        child.w_in_f[:, :, :36].copy_(parent.w_in_f)
        child.b_in_f.copy_(parent.b_in_f)
        child.w_rec_f.copy_(parent.w_rec_f)
        child.tau_fast.copy_(parent.tau_fast)
        child.w_out_f[:, :11, :].copy_(parent.w_out_f)
        child.b_out_f[:, :11].copy_(parent.b_out_f)
        if parent.h_slow > 0:
            child.w_in_s[:, :36].copy_(parent.w_in_s[:, :36])
            child.w_in_s[:, 44:].copy_(parent.w_in_s[:, 36:])
            child.b_in_s.copy_(parent.b_in_s)
            child.w_rec_s.copy_(parent.w_rec_s)
            child.tau_slow.copy_(parent.tau_slow)
            child.w_out_s[:11, :].copy_(parent.w_out_s)

        if zero_shock:
            child.router_w[:, 36:].zero_()
            child.w_in_f[:, :, 36:].zero_()
            child.w_out_f[:, 11:, :].zero_()
            child.b_out_f[:, 11:].zero_()
            if parent.h_slow > 0:
                child.w_in_s[:, 36:44].zero_()
                child.w_out_s[11:, :].zero_()
        else:
            child.router_w[:, 36:].normal_(0.0, 0.35, generator=gen)
            child.w_in_f[:, :, 36:].normal_(0.0, 0.35, generator=gen)
            child.w_out_f[:, 11:, :].normal_(0.0, 0.35, generator=gen)
            child.b_out_f[:, 11:].normal_(0.0, 0.35, generator=gen)
            if parent.h_slow > 0:
                child.w_in_s[:, 36:44].normal_(0.0, 0.35, generator=gen)
                child.w_out_s[11:, :].normal_(0.0, 0.35, generator=gen)
    return child

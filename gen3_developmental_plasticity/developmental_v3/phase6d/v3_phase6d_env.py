"""
Phase 6D Environment & Zero-Collision Empty-Hand Free-Space Shadow Simulator
(`developmental_plasticity_v3/phase6d/v3_phase6d_env.py`).

Fixes BOTH Phase 6C Empty-Hand Shadow Practice bugs permanently:
  1. Floor plane in ALL empty-hand free-space XMLs has `contype="0" conaffinity="0"`,
     and EVERY `mj_step` in `shadow_rollout_empty_hand` hard-asserts `ext_contact_force == 0.0 N`!
  2. Deletes the saturated `min(jerk_rms, 30.0)` cap; computes unsaturated, nominal-baseline-normalized
     physical executability metrics (`limit_hit_frac`, `overshoot_osc`, `jerk_norm`, `vel_peak_norm`).
  3. Every real & empty-hand rollout increments `GlobalSimLedger` (`0` uncounted episodes!).
  4. Adds Panel 4 (High-Inertia / Underdamped Near-Limit Fragile & Eccentric Panel) to test
     real-body anti-hallucination under genuine inertial overshoot & joint-stop risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import mujoco
import numpy as np

from developmental_v3.phase6d.v3_phase6d_ledger import GlobalSimLedger
from developmental_v3.v3_arena_env import (
    V3RolloutOutcome,
    V3SensoryArenaEnv,
    V3WorldSpec,
    V3_REGIMES,
    build_v3_mjcf,
    robot_body_subtree,
)


@dataclass
class ZeroCollisionShadowOutcome:
    """Unsaturated, zero-collision proprioceptive/kinematic telemetry from Empty-Hand Shadow Practice."""
    obs_seq: np.ndarray            # [T, 166]
    qpos_seq: np.ndarray           # [T, 5]
    qvel_seq: np.ndarray           # [T, 5]
    max_ext_contact_force_N: float # HARD-ASSERTED == 0.0 N!
    limit_hit_frac: float          # fraction of ticks within 4% of physical joint range stop
    overshoot_osc: float           # mean underdamped velocity sign-reversal / ringing energy
    jerk_rms_raw: float            # unsaturated RMS jerk
    vel_peak_raw: float            # peak velocity magnitude
    ctrl_sat_frac: float           # fraction of saturated commands >= 0.96
    smooth_energy: float           # mean squared action increment ||u_t - u_{t-1}||^2


def build_zero_collision_empty_hand_mjcf(body_mode: str = "cup_lift", high_inertia: bool = False) -> str:
    """
    Zero-collision MuJoCo 4.0 empty-hand free-space robot XML:
      - ZERO target objects (no cup, no drawer, no socket, no latch, no chamfers).
      - Floor plane explicitly has `contype="0" conaffinity="0"` (ZERO external collision possible!).
      - Exact same robot inertia, damping, joint ranges, and actuator gears as the real rig.
    """
    if body_mode == "drawer":
        damp = "3.0" if high_inertia else "8.0"
        mass = "0.55" if high_inertia else "0.30"
        return f"""
<mujoco model="v3_6d_empty_hand_drawer">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <worldbody>
    <light pos="-0.3 0.2 1.2" dir="0.2 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" contype="0" conaffinity="0" rgba="0.82 0.84 0.86 1"/>
    <body name="carriage" pos="-0.066 0.0 0.105" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.22 0.06" damping="{damp}"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.045 0.045" damping="{damp}"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.024 0.024" damping="{damp}"/>
      <inertial pos="-0.04 0 0" mass="{mass}" diaginertia="0.0015 0.0015 0.0015"/>
      <geom name="palm" type="box" pos="-0.055 0 0.036" size="0.010 0.025 0.008" contype="0" conaffinity="0" rgba="0.20 0.24 0.30 1"/>
      <site name="wrist_site" pos="-0.035 0 0" size="0.005"/>
      <body name="finger_L" pos="0.0 0.0 0.034" gravcomp="1">
        <joint name="jg_L" type="slide" axis="0 0 -1" range="-0.005 0.024" damping="4.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_L" type="box" size="0.008 0.014 0.004" contype="0" conaffinity="0" rgba="0.18 0.55 0.82 1"/>
        <site name="touch_L" type="box" pos="0 0 -0.0035" size="0.009 0.013 0.002"/>
        <site name="force_L" pos="0 0 -0.003" size="0.004"/>
      </body>
      <body name="finger_R" pos="0.0 0.0 -0.034" gravcomp="1">
        <joint name="jg_R" type="slide" axis="0 0 1" range="-0.005 0.020" damping="4.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_R" type="box" size="0.008 0.014 0.004" contype="0" conaffinity="0" rgba="0.18 0.55 0.82 1"/>
        <site name="touch_R" type="box" pos="0 0 0.0035" size="0.009 0.013 0.002"/>
        <site name="force_R" pos="0 0 0.003" size="0.004"/>
      </body>
      <geom name="pull_hook" type="box" pos="0.0 0.0 -0.012" size="0.009 0.007 0.006" contype="0" conaffinity="0" rgba="0.22 0.65 0.90 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_x" joint="gx" gear="30" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_y" joint="gy" gear="24" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_z" joint="gz" gear="24" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gL" joint="jg_L" gear="14" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gR" joint="jg_R" gear="14" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="s_touch_L" site="touch_L"/><touch name="s_touch_R" site="touch_R"/>
    <force name="s_force_L" site="force_L"/><force name="s_force_R" site="force_R"/>
    <torque name="s_wrist_torque" site="wrist_site"/><force name="s_wrist_force" site="wrist_site"/>
  </sensor>
</mujoco>
"""
    if body_mode == "peg_insert":
        damp = "3.5" if high_inertia else "10.0"
        mass = "0.55" if high_inertia else "0.30"
        return f"""
<mujoco model="v3_6d_empty_hand_peg">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <worldbody>
    <light pos="0.2 0.2 1.2" dir="-0.1 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" contype="0" conaffinity="0" rgba="0.82 0.84 0.86 1"/>
    <body name="carriage" pos="0.0 0.0 0.115" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.06 0.06" damping="{damp}"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.06 0.06" damping="{damp}"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.09 0.06" damping="{damp}"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="0.0015 0.0015 0.0015"/>
      <geom name="palm" type="box" pos="0 0 0.032" size="0.020 0.025 0.010" contype="0" conaffinity="0" rgba="0.20 0.24 0.30 1"/>
      <site name="wrist_site" pos="0 0 0.020" size="0.005"/>
      <geom name="peg_geom" type="cylinder" pos="0 0 -0.012" size="0.0125 0.032" contype="0" conaffinity="0" rgba="0.22 0.62 0.90 1"/>
      <site name="touch_L" type="box" pos="0.012 0 -0.042" size="0.003 0.010 0.004"/>
      <site name="touch_R" type="box" pos="-0.012 0 -0.042" size="0.003 0.010 0.004"/>
      <site name="force_L" pos="0.010 0 -0.038" size="0.004"/>
      <site name="force_R" pos="-0.010 0 -0.038" size="0.004"/>
      <body name="finger_L" pos="0 0.022 0.010" gravcomp="1">
        <joint name="jg_L" type="slide" axis="0 -1 0" range="-0.005 0.010" damping="3.0"/>
        <inertial pos="0 0 0" mass="0.02" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_L" type="box" size="0.006 0.003 0.010" contype="0" conaffinity="0" rgba="0.18 0.55 0.82 0.5"/>
      </body>
      <body name="finger_R" pos="0 -0.022 0.010" gravcomp="1">
        <joint name="jg_R" type="slide" axis="0 1 0" range="-0.005 0.010" damping="3.0"/>
        <inertial pos="0 0 0" mass="0.02" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_R" type="box" size="0.006 0.003 0.010" contype="0" conaffinity="0" rgba="0.18 0.55 0.82 0.5"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_x" joint="gx" gear="16" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_y" joint="gy" gear="16" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_z" joint="gz" gear="18" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gL" joint="jg_L" gear="10" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gR" joint="jg_R" gear="10" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="s_touch_L" site="touch_L"/><touch name="s_touch_R" site="touch_R"/>
    <force name="s_force_L" site="force_L"/><force name="s_force_R" site="force_R"/>
    <torque name="s_wrist_torque" site="wrist_site"/><force name="s_wrist_force" site="wrist_site"/>
  </sensor>
</mujoco>
"""
    damp_xy = "2.5" if high_inertia else "8.0"
    damp_z = "3.0" if high_inertia else "10.0"
    mass = "0.65" if high_inertia else "0.35"
    return f"""
<mujoco model="v3_6d_empty_hand_cup">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <worldbody>
    <light pos="0.3 0.2 1.2" dir="-0.2 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" contype="0" conaffinity="0" rgba="0.82 0.84 0.86 1"/>
    <body name="carriage" pos="0 0 0.055">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.25 0.25" damping="{damp_xy}"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.25 0.25" damping="{damp_xy}"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.03 0.26" damping="{damp_z}"/>
      <inertial pos="0 0 0.06" mass="{mass}" diaginertia="0.002 0.002 0.002"/>
      <geom name="palm" type="box" pos="0 0 0.075" size="0.022 0.065 0.012" contype="0" conaffinity="0" rgba="0.22 0.24 0.28 1"/>
      <site name="wrist_site" pos="0 0 0.065" size="0.005"/>
      <body name="finger_L" pos="0 0.038 0.015">
        <joint name="jg_L" type="slide" axis="0 -1 0" range="-0.008 0.022" damping="6.0"/>
        <inertial pos="0 0 0" mass="0.06" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="pad_L" type="box" size="0.016 0.006 0.026" contype="0" conaffinity="0" rgba="0.18 0.55 0.82 1"/>
        <site name="touch_L" type="box" pos="0 -0.0055 0" size="0.017 0.002 0.025"/>
        <site name="force_L" pos="0 -0.004 0" size="0.004"/>
      </body>
      <body name="finger_R" pos="0 -0.038 0.015">
        <joint name="jg_R" type="slide" axis="0 1 0" range="-0.008 0.022" damping="6.0"/>
        <inertial pos="0 0 0" mass="0.06" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="pad_R" type="box" size="0.016 0.006 0.026" contype="0" conaffinity="0" rgba="0.18 0.55 0.82 1"/>
        <site name="touch_R" type="box" pos="0 0.0055 0" size="0.017 0.002 0.025"/>
        <site name="force_R" pos="0 0.004 0" size="0.004"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_x" joint="gx" gear="20" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_y" joint="gy" gear="20" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_z" joint="gz" gear="34" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gL" joint="jg_L" gear="17" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gR" joint="jg_R" gear="17" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="s_touch_L" site="touch_L"/><touch name="s_touch_R" site="touch_R"/>
    <force name="s_force_L" site="force_L"/><force name="s_force_R" site="force_R"/>
    <torque name="s_wrist_torque" site="wrist_site"/><force name="s_wrist_force" site="wrist_site"/>
  </sensor>
</mujoco>
"""


def build_high_inertia_real_mjcf(spec: V3WorldSpec) -> str:
    """
    Real physical MuJoCo XML with underdamped high-inertia carriage (`mass=0.65`, `damping=2.5..3.5`)
    for Panel 4 (High-Inertia Near-Limit Shadow Practice test): aggressive high-gain or oscillatory
    counterfactual plans slam/ring into fragile limits, whereas smooth shadow-verified plans succeed!
    """
    xml = build_v3_mjcf(spec)
    if spec.task_family == "cup_lift":
        xml = xml.replace('mass="0.35"', 'mass="0.65"')
        xml = xml.replace('damping="8.0"', 'damping="2.5"').replace('damping="10.0"', 'damping="3.0"')
    elif spec.task_family == "drawer":
        xml = xml.replace('mass="0.30"', 'mass="0.55"').replace('damping="8.0"', 'damping="3.0"')
    else:
        xml = xml.replace('mass="0.30"', 'mass="0.55"').replace('damping="10.0"', 'damping="3.5"')
    return xml


@dataclass(frozen=True)
class Phase6D1WorldEntry:
    spec: V3WorldSpec
    panel: str               # "BlindInterlocks" | "ChamferPegs" | "DelicateVessels" | "HighInertiaNearLimit"
    high_inertia: bool = False


def build_phase6d1_suite(test_seed: int) -> List[Phase6D1WorldEntry]:
    """
    16 diverse physical regimes per test seed (x 5 seeds = 80 worlds total):
      - Panel 1 (4): Non-Monotonic Blind Interlocks (PushToRelease x2, InterlockSideLatch x2)
      - Panel 2 (4): Bidirectional 8-deg Chamfered Offset Pegs (Pos, Neg, DiagA, DiagB)
      - Panel 3 (4): Delicate Fragile & Sticky Vessels (FragileGlass, FragileThin, FragileEcc, StickyDrawer)
      - Panel 4 (4): High-Inertia / Underdamped Near-Limit Fragile & Sticky Regimes (Shadow Practice test)
    """
    rng = np.random.default_rng(int(test_seed) + 9100)
    return [
        # Panel 1: Non-Monotonic Blind Interlocks
        Phase6D1WorldEntry(V3_REGIMES["Drawer_PushToRelease"], "BlindInterlocks", False),
        Phase6D1WorldEntry(
            V3WorldSpec(
                "Drawer_PushToRelease_Stiff", "drawer", "push_release_stiff",
                drawer_damping=float(rng.uniform(4.8, 6.2)),
                drawer_frictionloss=float(rng.uniform(1.3, 2.0)),
                latch_mode="push_to_release", damage_force_limit=120.0,
                obj_rgba=(0.86, 0.28, 0.24, 1.0),
            ),
            "BlindInterlocks", False,
        ),
        Phase6D1WorldEntry(V3_REGIMES["Drawer_InterlockSideLatch"], "BlindInterlocks", False),
        Phase6D1WorldEntry(
            V3WorldSpec(
                "Drawer_SideLatch_Stiff", "drawer", "interlock_side_stiff",
                drawer_damping=float(rng.uniform(4.8, 6.2)),
                drawer_frictionloss=float(rng.uniform(1.3, 2.0)),
                latch_mode="interlock_side", damage_force_limit=120.0,
                obj_rgba=(0.74, 0.30, 0.80, 1.0),
            ),
            "BlindInterlocks", False,
        ),
        # Panel 2: Bidirectional Chamfered Offset Pegs
        Phase6D1WorldEntry(V3_REGIMES["Peg_OffsetPos"], "ChamferPegs", False),
        Phase6D1WorldEntry(V3_REGIMES["Peg_OffsetNeg"], "ChamferPegs", False),
        Phase6D1WorldEntry(
            V3WorldSpec(
                "Peg_DiagPosNeg_6D", "peg_insert", "peg_diag_a",
                socket_offset=(float(rng.uniform(0.010, 0.0135)), float(-rng.uniform(0.007, 0.010))),
                damage_force_limit=45.0, obj_rgba=(0.88, 0.56, 0.18, 1.0),
            ),
            "ChamferPegs", False,
        ),
        Phase6D1WorldEntry(
            V3WorldSpec(
                "Peg_DiagNegPos_6D", "peg_insert", "peg_diag_b",
                socket_offset=(float(-rng.uniform(0.010, 0.0135)), float(rng.uniform(0.007, 0.010))),
                damage_force_limit=45.0, obj_rgba=(0.38, 0.44, 0.88, 1.0),
            ),
            "ChamferPegs", False,
        ),
        # Panel 3: Delicate Fragile & Sticky Vessels
        Phase6D1WorldEntry(V3_REGIMES["Cup_FragileGlass"], "DelicateVessels", False),
        Phase6D1WorldEntry(
            V3WorldSpec(
                "Cup_FragileThin_6D", "cup_lift", "fragile_thin",
                cup_mass=float(rng.uniform(0.16, 0.20)),
                cup_friction=float(rng.uniform(0.80, 0.90)),
                damage_force_limit=float(rng.uniform(18.0, 19.5)),
                obj_rgba=(0.76, 0.95, 0.98, 1.0),
            ),
            "DelicateVessels", False,
        ),
        Phase6D1WorldEntry(
            V3WorldSpec(
                "Cup_FragileEcc_6D", "cup_lift", "fragile_ecc",
                cup_mass=float(rng.uniform(0.18, 0.22)),
                cup_friction=float(rng.uniform(0.78, 0.88)),
                cup_com_offset=(float(rng.uniform(-0.012, 0.012)), float(rng.uniform(-0.012, 0.012))),
                damage_force_limit=float(rng.uniform(18.5, 20.5)),
                obj_rgba=(0.88, 0.94, 0.72, 1.0),
            ),
            "DelicateVessels", False,
        ),
        Phase6D1WorldEntry(V3_REGIMES["Drawer_Sticky"], "DelicateVessels", False),
        # Panel 4: High-Inertia / Underdamped Near-Limit Shadow Stress Suite
        Phase6D1WorldEntry(
            V3WorldSpec(
                "HI_Cup_FragileGlass", "cup_lift", "hi_fragile",
                cup_mass=0.18, cup_friction=0.85, damage_force_limit=18.5,
                obj_rgba=(0.80, 0.96, 0.99, 1.0),
            ),
            "HighInertiaNearLimit", True,
        ),
        Phase6D1WorldEntry(
            V3WorldSpec(
                "HI_Cup_FragileEcc", "cup_lift", "hi_fragile_ecc",
                cup_mass=float(rng.uniform(0.19, 0.23)),
                cup_friction=float(rng.uniform(0.78, 0.88)),
                cup_com_offset=(float(rng.uniform(-0.013, 0.013)), float(rng.uniform(-0.013, 0.013))),
                damage_force_limit=19.5, obj_rgba=(0.84, 0.92, 0.68, 1.0),
            ),
            "HighInertiaNearLimit", True,
        ),
        Phase6D1WorldEntry(
            V3WorldSpec(
                "HI_Drawer_DelicateSticky", "drawer", "hi_delicate_sticky",
                drawer_damping=float(rng.uniform(15.0, 18.5)),
                drawer_frictionloss=float(rng.uniform(14.0, 17.0)),
                latch_mode="none", damage_force_limit=52.0,
                obj_rgba=(0.56, 0.38, 0.24, 1.0),
            ),
            "HighInertiaNearLimit", True,
        ),
        Phase6D1WorldEntry(
            V3WorldSpec(
                "HI_Drawer_PushToRelease", "drawer", "hi_push_release",
                drawer_damping=4.5, drawer_frictionloss=1.2,
                latch_mode="push_to_release", damage_force_limit=85.0,
                obj_rgba=(0.88, 0.22, 0.28, 1.0),
            ),
            "HighInertiaNearLimit", True,
        ),
    ]


class CountedPhase6DEnv(V3SensoryArenaEnv):
    """
    Strictly counted Phase 6D MuJoCo 4.0 arena (`0` uncounted episodes anywhere!).
    Enforces `max_ext_contact_force_N == 0.0` on EVERY empty-hand shadow rollout!
    """

    def __init__(self, seed: int = 0, horizon: int = 90, ledger: Optional[GlobalSimLedger] = None) -> None:
        super().__init__(seed=seed, horizon=horizon)
        self.ledger = ledger if ledger is not None else GlobalSimLedger()
        self._real_models: Dict[Tuple[str, bool], Tuple[mujoco.MjModel, mujoco.MjData]] = {}
        self._empty_models: Dict[Tuple[str, bool], mujoco.MjModel] = {}

    def _get_real_model(self, spec: V3WorldSpec, high_inertia: bool = False) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        xml = build_high_inertia_real_mjcf(spec) if high_inertia else build_v3_mjcf(spec)
        key = (xml, high_inertia)
        if key not in self._real_models:
            m = mujoco.MjModel.from_xml_string(xml)
            self._real_models[key] = (m, mujoco.MjData(m))
        return self._real_models[key]

    def _get_empty_model(self, body_mode: str, high_inertia: bool = False) -> mujoco.MjModel:
        key = (body_mode, bool(high_inertia))
        if key not in self._empty_models:
            xml = build_zero_collision_empty_hand_mjcf(body_mode, high_inertia=high_inertia)
            self._empty_models[key] = mujoco.MjModel.from_xml_string(xml)
        return self._empty_models[key]

    def collect_nominal_demos(self, n_eps_per_task: int = 16, seed: int = 0):
        out = super().collect_nominal_demos(n_eps_per_task=n_eps_per_task, seed=seed)
        self.ledger.record("nominal_fit", 3 * int(n_eps_per_task), 3 * int(n_eps_per_task) * self.horizon)
        return out

    def collect_nominal_babbling(self, n_eps_per_task: int = 18, seed: int = 0):
        out = super().collect_nominal_babbling(n_eps_per_task=n_eps_per_task, seed=seed)
        self.ledger.record("nominal_fit", 3 * int(n_eps_per_task), 3 * int(n_eps_per_task) * self.horizon)
        return out

    def rollout_counted(
        self,
        spec: V3WorldSpec,
        act_fn: Callable[[np.ndarray], np.ndarray],
        on_step_feedback: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], None]] = None,
        reset_seed: int = 0,
        high_inertia: bool = False,
        bucket: str = "real_eval",
    ) -> V3RolloutOutcome:
        m, d = self._get_real_model(spec, high_inertia=high_inertia)
        rng = np.random.default_rng(self.seed + int(reset_seed))
        out = self.rollout_spec(spec, m, d, act_fn, rng, on_step_feedback=on_step_feedback)
        self.ledger.record(bucket, 1, self.horizon)
        return out

    def shadow_rollout_empty_hand(
        self,
        act_seq: np.ndarray,
        body_mode: str = "cup_lift",
        high_inertia: bool = False,
    ) -> ZeroCollisionShadowOutcome:
        """
        Executes `act_seq [T, 4]` on the robot's REAL physical body in ZERO-COLLISION EMPTY SPACE.
        Hard-asserts `ext_contact_force == 0.0 N` on EVERY physics substep!
        """
        m = self._get_empty_model(body_mode, high_inertia=high_inertia)
        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        if body_mode == "cup_lift":
            d.qpos[m.jnt_qposadr[m.joint("gz").id]] = 0.005
        mujoco.mj_forward(m, d)
        r_bodies = robot_body_subtree(m)

        j_names = ("gx", "gy", "gz", "jg_L", "jg_R")
        q_adrs = [int(m.jnt_qposadr[m.joint(jn).id]) for jn in j_names]
        v_adrs = [int(m.jnt_dofadr[m.joint(jn).id]) for jn in j_names]
        j_lo = np.array([float(m.jnt_range[m.joint(jn).id, 0]) for jn in j_names], dtype=np.float64)
        j_hi = np.array([float(m.jnt_range[m.joint(jn).id, 1]) for jn in j_names], dtype=np.float64)
        j_span = np.maximum(j_hi - j_lo, 1e-6)

        T = min(int(act_seq.shape[0]), self.horizon)
        obs_seq = np.zeros((T, self.OBS_DIM), dtype=np.float32)
        qpos_seq = np.zeros((T, 5), dtype=np.float64)
        qvel_seq = np.zeros((T, 5), dtype=np.float64)
        limit_hits = 0
        sat_cnt = 0
        max_ext_cf = 0.0

        for t in range(T):
            obs_seq[t] = self._build_obs(m, d)
            q_now = np.array([float(d.qpos[a]) for a in q_adrs], dtype=np.float64)
            v_now = np.array([float(d.qvel[a]) for a in v_adrs], dtype=np.float64)
            qpos_seq[t] = q_now
            qvel_seq[t] = v_now
            margin_lo = (q_now - j_lo) / j_span
            margin_hi = (j_hi - q_now) / j_span
            if np.any(margin_lo < 0.04) or np.any(margin_hi < 0.04):
                limit_hits += 1

            u = np.clip(np.asarray(act_seq[t], dtype=np.float64), -1.0, 1.0)
            if np.any(np.abs(u) >= 0.96):
                sat_cnt += 1
            d.ctrl[0], d.ctrl[1], d.ctrl[2] = u[0], u[1], u[2]
            d.ctrl[3], d.ctrl[4] = u[3], u[3]
            for _ in range(self.SUBSTEPS):
                mujoco.mj_step(m, d)
                cf = self._contact_force_mag(m, d, r_bodies)
                if cf > max_ext_cf:
                    max_ext_cf = cf

        assert max_ext_cf == 0.0, f"Zero-collision shadow violated! ext_contact_force={max_ext_cf} N"
        self.ledger.record("empty_hand_shadow", 1, T, shadow_ext_force=max_ext_cf)

        dt = float(m.opt.timestep * self.SUBSTEPS)
        acc = np.diff(qvel_seq, axis=0) / max(dt, 1e-6)
        jerk = np.diff(acc, axis=0) / max(dt, 1e-6) if acc.shape[0] >= 2 else np.zeros((1, 5))
        jerk_rms_raw = float(np.sqrt(np.mean(jerk ** 2)))
        vel_peak_raw = float(np.max(np.abs(qvel_seq)))
        # Underdamped velocity sign-reversal / inertial ringing energy
        v_prod = qvel_seq[1:] * qvel_seq[:-1]
        overshoot_osc = float(np.mean(np.maximum(0.0, -v_prod)))
        du = np.diff(np.clip(act_seq[:T], -1.0, 1.0), axis=0) if T >= 2 else np.zeros((1, 4))
        smooth_energy = float(np.mean(np.sum(du ** 2, axis=-1)))
        return ZeroCollisionShadowOutcome(
            obs_seq=obs_seq,
            qpos_seq=qpos_seq,
            qvel_seq=qvel_seq,
            max_ext_contact_force_N=float(max_ext_cf),
            limit_hit_frac=float(limit_hits / max(1, T)),
            overshoot_osc=overshoot_osc,
            jerk_rms_raw=jerk_rms_raw,
            vel_peak_raw=vel_peak_raw,
            ctrl_sat_frac=float(sat_cnt / max(1, T)),
            smooth_energy=smooth_energy,
        )

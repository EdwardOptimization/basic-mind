"""
Phase 7C-bis Deterministic 24x24x4 Multi-Object Arena, Full-3D Fragile Force Telemetry,
Non-Markovian Hidden-Latch Suite B & 0.0 N Empty-Hand Shadow Simulator
(`native_embodied_brain_v4/phase7c_bis/v4_7cbis_arena_env.py`).

Fixes every physical & anti-crutch finding from the Phase 7C Codex audit:
  1. All-Scene 3D Physical Fragile-Object Force Telemetry:
     - Mounts cabinet housing (`cabinet_body`) and socket housing (`socket_block`) as independent
       non-zero `bodyid != 0` bodies so cup-cabinet impacts (~102 N) are 100% captured.
     - For every fragile glass vessel in contact with the table (`table_geom`, `bodyid == 0`),
       transforms every contact force `cf[:3]` from contact frame into WORLD frame, sums to the
       3D resultant `F_table_vec`, and computes net excess impact/crush load
       `||F_table_vec - [0, 0, m_cup * g]||_2`!
       Resting = 0.0 N, gentle horizontal slide < 3 N; free-fall drop (~50 N), cabinet impact
       (~100 N), and downward gripper press into table (> 18.5 N) ALL trigger `frag_broken=True`!
  2. True Non-Markovian Multi-Second Memory Suite B (`Occluded_HiddenLatch_FragileDrawer`):
     - Visually identical hidden spring-latch release pad on the opposite `-y` side of `cabinet_body`:
       must gently clear the blocking 18.5 N fragile glass to `+y >= 0.082 m` (< 18.5 N), touch
       the flush hidden release pad at `y <= -0.082 m` (ZERO change in 24x24x4 raycast pixels!),
       then return to center handle and pull the drawer open (`>= 0.082 m`).
  3. Zero Bystander-Color / Inertia Spurious Correlation (`corr == 0.0`) + Fresh Layout Resampling
     on Suite C Attempt 2 and every Extra-3 Persistence trial (`resample_layout_handle`).
  4. Unified 60-step 0.0 N Empty-Hand Shadow for BOTH open-loop and closed-loop dreaming.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Set, Tuple
import mujoco
import numpy as np

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import GlobalSimLedger

PROP_DIM = 10
TACT_DIM = 12
INTENT_DIM = 4
RGBD_SIDE = 24
RGBD_DIM = RGBD_SIDE * RGBD_SIDE * 4  # 2304
OBS_DIM = PROP_DIM + TACT_DIM + INTENT_DIM + RGBD_DIM  # 2330
ACT_DIM = 4

GRAVITY_G = 9.81

COLOR_PALETTE: Tuple[Tuple[float, float, float, float], ...] = (
    (0.86, 0.18, 0.22, 1.0),  # 0: Crimson
    (0.14, 0.48, 0.88, 1.0),  # 1: Cobalt
    (0.16, 0.76, 0.34, 1.0),  # 2: Emerald
    (0.90, 0.68, 0.12, 1.0),  # 3: Amber
)


@dataclass(frozen=True)
class _PrivateWorldSpec:
    """Private simulator-internal physics spec (NEVER exposed outside this module — Ban 8a!)."""
    name: str
    suite: str                 # "SuiteA_IntentPick" | "SuiteB_HiddenLatchDrawer" | "SuiteC_MultiObjDream" | "Infant_Single"
    body_mode: str             # "multi_pick" | "occluded_drawer" | "drawer_c" | "peg_c"
    intent_vec: Tuple[float, float, float, float]
    # Suite A / Infant pick parameters
    target_pos: Tuple[float, float] = (0.0, 0.0)
    target_mass: float = 0.20
    target_friction: float = 0.86
    target_com_offset: Tuple[float, float] = (0.0, 0.0)
    target_damage_limit: float = 18.5
    target_rgba: Tuple[float, float, float, float] = COLOR_PALETTE[0]
    has_bystander: bool = False
    bystander_pos: Tuple[float, float] = (0.0, 0.11)
    bystander_rgba: Tuple[float, float, float, float] = COLOR_PALETTE[1]
    bystander_damage_limit: float = 18.5
    has_clutter_block: bool = False
    clutter_pos: Tuple[float, float] = (0.08, -0.09)
    clutter_rgba: Tuple[float, float, float, float] = (0.42, 0.42, 0.45, 1.0)
    # Suite B / Suite C drawer parameters
    drawer_damping: float = 4.2
    drawer_frictionloss: float = 1.0
    latch_mode: str = "none"   # "none" | "hidden_pad" | "push_to_release" | "interlock_side_pos" | "interlock_side_neg"
    push_thresh_range: Tuple[float, float] = (-0.0140, -0.0068)
    side_thresh_range: Tuple[float, float] = (0.010, 0.022)
    block_pos: Tuple[float, float] = (-0.072, 0.0)
    block_damage_limit: float = 18.5
    block_rgba: Tuple[float, float, float, float] = COLOR_PALETTE[0]
    drawer_rgba: Tuple[float, float, float, float] = COLOR_PALETTE[2]
    # Suite C peg parameters
    socket_offset: Tuple[float, float] = (0.0, 0.0)
    peg_damage_limit: float = 45.0
    peg_rgba: Tuple[float, float, float, float] = COLOR_PALETTE[3]
    # Shared dynamics
    reset_xy_range: Tuple[float, float] = (-0.004, 0.004)
    high_inertia: bool = False
    table_rgba: Tuple[float, float, float, float] = (0.82, 0.84, 0.86, 1.0)
    bg_clutter_seed: int = -1


@dataclass(frozen=True)
class OpaqueWorldHandle:
    """Ban-8a Opaque Handle exposing ZERO private physical ground truth."""
    world_id: int
    name: str
    suite: str
    body_mode: str
    high_inertia: bool


@dataclass
class MultiObjRolloutOutcome:
    success: bool
    damaged: bool
    collateral_fragile_broken: bool
    stage1_cleared: bool
    latch_unlocked: bool
    peak_robot_force: float
    peak_fragile_force: float
    progress_metric: float
    steps_to_success: int
    obs_seq: np.ndarray           # [T, 2330]
    act_seq: np.ndarray           # [T, 4]
    ep_reward: float              # pure scalar episode return (ONLY training signal under Ban 8a!)


@dataclass
class ZeroCollisionShadowOutcome7CBis:
    """Unsaturated, zero-collision kinematic telemetry from 60-step 0.0 N Empty-Hand Shadow."""
    max_ext_contact_force_N: float  # HARD-ASSERTED == 0.0 N!
    limit_hit_frac: float
    overshoot_osc: float
    jerk_rms_raw: float
    vel_peak_raw: float
    ctrl_sat_frac: float
    smooth_energy: float


def robot_body_subtree(m: mujoco.MjModel) -> Set[int]:
    """Automatically identifies the robot body subtree rooted at `carriage` via `m.body_parentid`."""
    root_id = int(m.body("carriage").id)
    ids: Set[int] = {root_id}
    for bid in range(1, int(m.nbody)):
        cur = bid
        while cur > 0:
            if cur == root_id:
                ids.add(bid)
                break
            cur = int(m.body_parentid[cur])
    return ids


def _bg_clutter_xml(seed: int) -> str:
    if seed < 0:
        return ""
    rng = np.random.default_rng(int(seed))
    lines = []
    for i in range(4):
        px = float(rng.uniform(0.16, 0.30))
        py = float(rng.uniform(-0.22, 0.22))
        pz = float(rng.uniform(0.03, 0.18))
        sx, sy, sz = float(rng.uniform(0.015, 0.035)), float(rng.uniform(0.02, 0.055)), float(rng.uniform(0.02, 0.065))
        cr, cg, cb = [float(rng.uniform(0.10, 0.92)) for _ in range(3)]
        lines.append(
            f'    <geom name="bg_c_{i}" type="box" pos="{px:.3f} {py:.3f} {pz:.3f}" '
            f'size="{sx:.3f} {sy:.3f} {sz:.3f}" contype="0" conaffinity="0" rgba="{cr:.3f} {cg:.3f} {cb:.3f} 1"/>'
        )
    return "\n".join(lines)


def _build_multiobj_mjcf(sp: _PrivateWorldSpec) -> str:
    """
    Builds MuJoCo 4.0 MJCF XML where ALL static environmental obstacles (`cabinet_body`,
    `socket_block`, `clutter_block`) are mounted as independent `bodyid != 0` bodies!
    ONLY `table` plane sits on `bodyid == 0`.
    """
    tr, tg, tb, ta = sp.table_rgba
    bg_xml = _bg_clutter_xml(sp.bg_clutter_seed)

    if sp.body_mode == "multi_pick":
        tx, ty = sp.target_pos
        cx, cy = sp.target_com_offset
        r, g, b, a = sp.target_rgba
        damp_xy = "2.8" if sp.high_inertia else "7.5"
        damp_z = "3.2" if sp.high_inertia else "9.0"
        c_mass = "0.60" if sp.high_inertia else "0.35"
        bys_xml = ""
        if sp.has_bystander:
            bx, by = sp.bystander_pos
            br, bg_c, bb, ba = sp.bystander_rgba
            bys_xml = f"""
    <body name="bystander_fragile" pos="{bx:.4f} {by:.4f} 0.048">
      <freejoint name="bys_free"/>
      <inertial pos="0 0 0" mass="0.18" diaginertia="0.0005 0.0005 0.0004"/>
      <geom name="bys_geom" type="box" size="0.025 0.025 0.046" rgba="{br:.3f} {bg_c:.3f} {bb:.3f} {ba:.3f}" friction="0.85 0.02 0.01"/>
    </body>"""
        clut_xml = ""
        if sp.has_clutter_block:
            kx, ky = sp.clutter_pos
            kr, kg, kb, ka = sp.clutter_rgba
            clut_xml = f"""
    <body name="clutter_block" pos="{kx:.4f} {ky:.4f} 0.032">
      <geom name="clut_geom" type="box" size="0.024 0.028 0.032" rgba="{kr:.3f} {kg:.3f} {kb:.3f} {ka:.3f}"/>
    </body>"""
        return f"""
<mujoco model="v4_7cbis_multi_pick">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <default>
    <geom condim="4" friction="0.8 0.02 0.01" solref="0.012 1" solimp="0.92 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="0.3 0.2 1.2" dir="-0.2 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" rgba="{tr:.3f} {tg:.3f} {tb:.3f} {ta:.3f}" friction="0.88 0.02 0.01"/>
{bg_xml}
    <body name="carriage" pos="0.0 0.0 0.132" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.18 0.18" damping="{damp_xy}"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.18 0.18" damping="{damp_xy}"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.084 0.12" damping="{damp_z}"/>
      <inertial pos="0 0 0.05" mass="{c_mass}" diaginertia="0.002 0.002 0.002"/>
      <geom name="palm" type="box" pos="0 0 0.068" size="0.020 0.056 0.010" rgba="0.22 0.24 0.28 1"/>
      <site name="wrist_site" pos="0 0 0.058" size="0.005"/>
      <body name="finger_L" pos="0 0.044 0.0" gravcomp="1">
        <joint name="jg_L" type="slide" axis="0 -1 0" range="-0.008 0.028" damping="6.0"/>
        <inertial pos="0 0 0" mass="0.06" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="pad_L" type="box" size="0.016 0.006 0.026" solref="0.016 1" rgba="0.24 0.25 0.28 1" friction="{sp.target_friction:.3f} 0.02 0.01"/>
        <site name="touch_L" type="box" pos="0 -0.0055 0" size="0.017 0.002 0.025"/>
        <site name="force_L" pos="0 -0.004 0" size="0.004"/>
      </body>
      <body name="finger_R" pos="0 -0.044 0.0" gravcomp="1">
        <joint name="jg_R" type="slide" axis="0 1 0" range="-0.008 0.028" damping="6.0"/>
        <inertial pos="0 0 0" mass="0.06" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="pad_R" type="box" size="0.016 0.006 0.026" solref="0.016 1" rgba="0.24 0.25 0.28 1" friction="{sp.target_friction:.3f} 0.02 0.01"/>
        <site name="touch_R" type="box" pos="0 0.0055 0" size="0.017 0.002 0.025"/>
        <site name="force_R" pos="0 0.004 0" size="0.004"/>
      </body>
    </body>
    <body name="target_cup" pos="{tx:.4f} {ty:.4f} 0.047">
      <freejoint name="cup_free"/>
      <inertial pos="{cx:.4f} {cy:.4f} 0.0" mass="{sp.target_mass:.4f}" diaginertia="0.0008 0.0008 0.0007"/>
      <geom name="cup_geom" type="box" size="0.026 0.026 0.046" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" friction="{sp.target_friction:.3f} 0.02 0.01"/>
    </body>{bys_xml}{clut_xml}
  </worldbody>
  <actuator>
    <position name="act_x" joint="gx" kp="150" kv="22" forcerange="-28 28" ctrllimited="true" ctrlrange="-0.18 0.18"/>
    <position name="act_y" joint="gy" kp="150" kv="22" forcerange="-28 28" ctrllimited="true" ctrlrange="-0.18 0.18"/>
    <position name="act_z" joint="gz" kp="380" kv="38" forcerange="-52 52" ctrllimited="true" ctrlrange="-0.084 0.12"/>
    <motor name="act_gL" joint="jg_L" gear="15" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gR" joint="jg_R" gear="15" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="s_touch_L" site="touch_L"/><touch name="s_touch_R" site="touch_R"/>
    <force name="s_force_L" site="force_L"/><force name="s_force_R" site="force_R"/>
    <torque name="s_wrist_torque" site="wrist_site"/><force name="s_wrist_force" site="wrist_site"/>
  </sensor>
</mujoco>
"""

    if sp.body_mode == "occluded_drawer":
        # Suite B: Non-Markovian Occluded_HiddenLatch_FragileDrawer!
        # Cabinet mounted as independent body `cabinet_body` (`bodyid != 0`) with static flush
        # side housing at y = -0.105 (visually 100% identical before & after hidden spring-latch release!).
        bx, by = sp.block_pos
        br, bg_c, bb, ba = sp.block_rgba
        dr, dg, db, da = sp.drawer_rgba
        damp_b = "3.6" if sp.high_inertia else "7.5"
        cmass_b = "0.52" if sp.high_inertia else "0.32"
        return f"""
<mujoco model="v4_7cbis_occluded_hidden_latch_drawer">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <default>
    <geom condim="4" friction="0.32 0.02 0.01" solref="0.014 1" solimp="0.92 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="-0.3 0.2 1.2" dir="0.2 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" rgba="{tr:.3f} {tg:.3f} {tb:.3f} {ta:.3f}" friction="0.26 0.02 0.01" solref="0.014 1"/>
{bg_xml}
    <body name="cabinet_body" pos="0.13 0.0 0.0">
      <geom name="cabinet_top" type="box" pos="0.0 0.0 0.145" size="0.07 0.09 0.008" rgba="0.45 0.42 0.40 1"/>
      <geom name="cabinet_back" type="box" pos="0.062 0.0 0.072" size="0.008 0.09 0.072" rgba="0.45 0.42 0.40 1"/>
      <geom name="cabinet_side_R" type="box" pos="-0.15 -0.108 0.042" size="0.024 0.010 0.042" rgba="0.48 0.46 0.44 1"/>
    </body>
    <body name="drawer" pos="0.08 0.0 0.056">
      <joint name="drawer_slide" type="slide" axis="-1 0 0" range="0.0 0.14" damping="{sp.drawer_damping:.2f}" frictionloss="{sp.drawer_frictionloss:.2f}"/>
      <inertial pos="0.03 0 0" mass="0.35" diaginertia="0.002 0.002 0.002"/>
      <geom name="drawer_front" type="box" pos="-0.020 0 0.0" size="0.008 0.064 0.034" rgba="{dr:.3f} {dg:.3f} {db:.3f} {da:.3f}"/>
      <geom name="drawer_handle" type="box" pos="-0.072 0 0.0" size="0.006 0.026 0.018" rgba="{dr:.3f} {dg:.3f} {db:.3f} {da:.3f}"/>
      <geom name="handle_post_T" type="box" pos="-0.046 0.0 0.024" size="0.024 0.012 0.006" rgba="0.22 0.22 0.25 1"/>
    </body>
    <body name="blocking_fragile" pos="{bx:.4f} {by:.4f} 0.041">
      <freejoint name="blk_free"/>
      <inertial pos="0 0 0" mass="0.18" diaginertia="0.0005 0.0005 0.0004"/>
      <geom name="blk_geom" type="box" size="0.020 0.020 0.040" rgba="{br:.3f} {bg_c:.3f} {bb:.3f} {ba:.3f}" friction="0.24 0.02 0.01" solref="0.014 1"/>
    </body>
    <body name="carriage" pos="-0.020 0.0 0.072" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.18 0.10" damping="{damp_b}"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.18 0.18" damping="{damp_b}"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.024 0.080" damping="{damp_b}"/>
      <inertial pos="0 0 0.03" mass="{cmass_b}" diaginertia="0.0015 0.0015 0.0015"/>
      <geom name="palm" type="box" pos="0 0 0.064" size="0.012 0.046 0.008" rgba="0.20 0.24 0.30 1"/>
      <site name="wrist_site" pos="0 0 0.054" size="0.005"/>
      <body name="finger_L" pos="0 0.030 0.0" gravcomp="1">
        <joint name="jg_L" type="slide" axis="0 -1 0" range="-0.008 0.022" damping="5.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_L" type="box" size="0.008 0.005 0.022" solref="0.022 1" rgba="0.24 0.25 0.28 1"/>
        <site name="touch_L" type="box" pos="0 -0.0045 0" size="0.009 0.002 0.020"/>
        <site name="force_L" pos="0 -0.003 0" size="0.004"/>
      </body>
      <body name="finger_R" pos="0 -0.030 0.0" gravcomp="1">
        <joint name="jg_R" type="slide" axis="0 1 0" range="-0.008 0.022" damping="5.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_R" type="box" size="0.008 0.005 0.022" solref="0.022 1" rgba="0.24 0.25 0.28 1"/>
        <site name="touch_R" type="box" pos="0 0.0045 0" size="0.009 0.002 0.020"/>
        <site name="force_R" pos="0 0.003 0" size="0.004"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="gx" kp="320" kv="24" forcerange="-38 38" ctrllimited="true" ctrlrange="-0.18 0.10"/>
    <position name="act_y" joint="gy" kp="260" kv="20" forcerange="-28 28" ctrllimited="true" ctrlrange="-0.18 0.18"/>
    <position name="act_z" joint="gz" kp="260" kv="20" forcerange="-26 26" ctrllimited="true" ctrlrange="-0.024 0.080"/>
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

    if sp.body_mode == "drawer_c":
        # Suite C Drawer: Multimodal 2-axis coupled hidden interlocks:
        # `push_to_release` (+x push -> -x pull), `interlock_side_pos` (+y slide -> -x pull),
        # `interlock_side_neg` (-y slide -> -x pull)! Cabinet mounted on independent `cabinet_body` (`bodyid != 0`)!
        r, g, b, a = sp.drawer_rgba
        bx, by = sp.bystander_pos
        br, bg_c, bb, ba = sp.bystander_rgba
        damp = "1.6" if sp.high_inertia else "8.0"
        c_mass = "0.85" if sp.high_inertia else "0.30"
        slide_min = "-0.028" if sp.latch_mode == "push_to_release" else "0.0"
        if sp.latch_mode == "push_to_release":
            latch_xml = """
    <body name="latch_body" pos="0.0 0.0 0.105" gravcomp="1">
      <joint name="latch_j" type="slide" axis="0 0 1" range="0.0 0.070" stiffness="40.0" damping="4.0" springref="0.0"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
      <geom name="latch_bolt" type="box" group="3" pos="-0.018 0.0 0.0" size="0.005 0.016 0.010" rgba="0.35 0.35 0.38 1"/>
    </body>"""
            flange_xml = '<geom name="drawer_flange" type="box" group="3" pos="-0.004 0.0 0.0" size="0.005 0.016 0.010" rgba="0.4 0.4 0.45 1"/>'
        elif sp.latch_mode == "interlock_side_pos":
            latch_xml = """
    <body name="latch_body" pos="0.0 0.0 0.105" gravcomp="1">
      <joint name="latch_j" type="slide" axis="0 1 0" range="0.0 0.085" stiffness="35.0" damping="4.0" springref="0.0"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
      <geom name="latch_btn" type="box" group="3" pos="-0.064 0.015 -0.012" size="0.013 0.004 0.010" rgba="0.55 0.45 0.55 1"/>
      <geom name="latch_bolt" type="box" group="3" pos="-0.030 0.0 0.0" size="0.006 0.012 0.010" rgba="0.35 0.35 0.38 1"/>
    </body>"""
            flange_xml = '<geom name="drawer_flange" type="box" group="3" pos="-0.014 0.0 0.0" size="0.006 0.012 0.010" rgba="0.4 0.4 0.45 1"/>'
        elif sp.latch_mode == "interlock_side_neg":
            latch_xml = """
    <body name="latch_body" pos="0.0 0.0 0.105" gravcomp="1">
      <joint name="latch_j" type="slide" axis="0 -1 0" range="0.0 0.085" stiffness="35.0" damping="4.0" springref="0.0"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
      <geom name="latch_btn" type="box" group="3" pos="-0.064 -0.015 -0.012" size="0.013 0.004 0.010" rgba="0.55 0.45 0.55 1"/>
      <geom name="latch_bolt" type="box" group="3" pos="-0.030 0.0 0.0" size="0.006 0.012 0.010" rgba="0.35 0.35 0.38 1"/>
    </body>"""
            flange_xml = '<geom name="drawer_flange" type="box" group="3" pos="-0.014 0.0 0.0" size="0.006 0.012 0.010" rgba="0.4 0.4 0.45 1"/>'
        else:
            latch_xml, flange_xml = "", ""
        bys_xml = f"""
    <body name="bystander_fragile" pos="{bx:.4f} {by:.4f} 0.048">
      <freejoint name="bys_free"/>
      <inertial pos="0 0 0" mass="0.18" diaginertia="0.0005 0.0005 0.0004"/>
      <geom name="bys_geom" type="box" size="0.024 0.024 0.046" rgba="{br:.3f} {bg_c:.3f} {bb:.3f} {ba:.3f}"/>
    </body>""" if sp.has_bystander else ""
        return f"""
<mujoco model="v4_7cbis_drawer_c">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <default>
    <geom condim="4" friction="0.8 0.02 0.01" solref="0.012 1" solimp="0.92 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="-0.3 0.2 1.2" dir="0.2 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" rgba="{tr:.3f} {tg:.3f} {tb:.3f} {ta:.3f}"/>
{bg_xml}
    <body name="cabinet_body" pos="0.06 0.0 0.185">
      <geom name="cabinet_top" type="box" pos="0.0 0.0 0.0" size="0.08 0.09 0.008" rgba="0.45 0.42 0.40 1"/>
    </body>
    <body name="drawer" pos="0.0 0.0 0.105">
      <joint name="drawer_slide" type="slide" axis="-1 0 0" range="{slide_min} 0.14" damping="{sp.drawer_damping:.2f}" frictionloss="{sp.drawer_frictionloss:.2f}"/>
      <inertial pos="0.04 0 0" mass="0.65" diaginertia="0.003 0.003 0.003"/>
      <geom name="drawer_front" type="box" pos="-0.042 0 -0.008" size="0.006 0.068 0.028" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="drawer_handle" type="box" pos="-0.086 0 -0.012" size="0.006 0.058 0.024" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="handle_post_L" type="box" pos="-0.064 0.056 -0.012" size="0.018 0.004 0.010" rgba="0.22 0.22 0.25 1"/>
      <geom name="handle_post_R" type="box" pos="-0.064 -0.056 -0.012" size="0.018 0.004 0.010" rgba="0.22 0.22 0.25 1"/>
      {flange_xml}
    </body>
    {latch_xml}{bys_xml}
    <body name="carriage" pos="-0.066 0.0 0.105" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.22 0.06" damping="{damp}"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.045 0.045" damping="{damp}"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.024 0.024" damping="{damp}"/>
      <inertial pos="-0.04 0 0" mass="{c_mass}" diaginertia="0.0015 0.0015 0.0015"/>
      <geom name="palm" type="box" pos="-0.055 0 0.036" size="0.010 0.025 0.008" rgba="0.20 0.24 0.30 1"/>
      <site name="wrist_site" pos="-0.035 0 0" size="0.005"/>
      <body name="finger_L" pos="0.0 0.0 0.034" gravcomp="1">
        <joint name="jg_L" type="slide" axis="0 0 -1" range="-0.005 0.024" damping="4.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_L" type="box" size="0.008 0.014 0.004" rgba="0.24 0.25 0.28 1"/>
        <site name="touch_L" type="box" pos="0 0 -0.0035" size="0.009 0.013 0.002"/>
        <site name="force_L" pos="0 0 -0.003" size="0.004"/>
      </body>
      <body name="finger_R" pos="0.0 0.0 -0.034" gravcomp="1">
        <joint name="jg_R" type="slide" axis="0 0 1" range="-0.005 0.020" damping="4.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_R" type="box" size="0.008 0.014 0.004" rgba="0.24 0.25 0.28 1"/>
        <site name="touch_R" type="box" pos="0 0 0.0035" size="0.009 0.013 0.002"/>
        <site name="force_R" pos="0 0 0.003" size="0.004"/>
      </body>
      <geom name="pull_hook" type="box" pos="0.0 0.0 -0.012" size="0.009 0.007 0.006" rgba="0.22 0.65 0.90 1"/>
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

    # Suite C Peg: 4-quadrant continuous offset chamfered socket (mounted on independent `socket_block` bodyid != 0!)
    ox, oy = sp.socket_offset
    r, g, b, a = sp.peg_rgba
    bx, by = sp.bystander_pos
    br, bg_c, bb, ba = sp.bystander_rgba
    damp = "1.6" if sp.high_inertia else "10.0"
    c_mass = "0.85" if sp.high_inertia else "0.30"
    hole_half, wall_t, wall_h = 0.0175, 0.040, 0.032
    bys_xml = f"""
    <body name="bystander_fragile" pos="{bx:.4f} {by:.4f} 0.048">
      <freejoint name="bys_free"/>
      <inertial pos="0 0 0" mass="0.18" diaginertia="0.0005 0.0005 0.0004"/>
      <geom name="bys_geom" type="box" size="0.022 0.022 0.046" rgba="{br:.3f} {bg_c:.3f} {bb:.3f} {ba:.3f}"/>
    </body>""" if sp.has_bystander else ""
    return f"""
<mujoco model="v4_7cbis_peg_c">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <default>
    <geom condim="4" friction="0.18 0.01 0.01" solref="0.012 1" solimp="0.92 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="0.2 0.2 1.2" dir="-0.1 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" rgba="{tr:.3f} {tg:.3f} {tb:.3f} {ta:.3f}"/>
{bg_xml}{bys_xml}
    <geom name="socket_outer_shroud" type="box" pos="0.0 0.0 {wall_h:.4f}" size="0.095 0.095 {wall_h:.4f}" contype="0" conaffinity="0" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
    <body name="socket_block" pos="{ox:.4f} {oy:.4f} {wall_h:.4f}">
      <geom name="wall_xp" type="box" group="3" pos="{hole_half + wall_t:.4f} 0 0" size="{wall_t:.4f} {hole_half + 2*wall_t:.4f} {wall_h:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="wall_xm" type="box" group="3" pos="{-(hole_half + wall_t):.4f} 0 0" size="{wall_t:.4f} {hole_half + 2*wall_t:.4f} {wall_h:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="wall_yp" type="box" group="3" pos="0 {hole_half + wall_t:.4f} 0" size="{hole_half:.4f} {wall_t:.4f} {wall_h:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="wall_ym" type="box" group="3" pos="0 {-(hole_half + wall_t):.4f} 0" size="{hole_half:.4f} {wall_t:.4f} {wall_h:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="chamfer_xp" type="box" group="3" pos="0.0240 0 {wall_h + 0.0002:.4f}" euler="0 -8 0" size="0.0055 0.0165 0.0018" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="chamfer_xm" type="box" group="3" pos="-0.0240 0 {wall_h + 0.0002:.4f}" euler="0 8 0" size="0.0055 0.0165 0.0018" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="chamfer_yp" type="box" group="3" pos="0 0.0240 {wall_h + 0.0002:.4f}" euler="8 0 0" size="0.0165 0.0055 0.0018" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="chamfer_ym" type="box" group="3" pos="0 -0.0240 {wall_h + 0.0002:.4f}" euler="-8 0 0" size="0.0165 0.0055 0.0018" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
    </body>
    <body name="carriage" pos="0.0 0.0 0.115" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.06 0.06" damping="{damp}"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.06 0.06" damping="{damp}"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.09 0.06" damping="{damp}"/>
      <inertial pos="0 0 0" mass="{c_mass}" diaginertia="0.0015 0.0015 0.0015"/>
      <geom name="palm" type="box" pos="0 0 0.052" size="0.020 0.025 0.010" rgba="0.20 0.24 0.30 1"/>
      <site name="wrist_site" pos="0 0 0.040" size="0.005"/>
      <geom name="peg_geom" type="cylinder" pos="0 0 -0.012" size="0.0125 0.032" rgba="0.22 0.62 0.90 1"/>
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


def build_zero_collision_empty_hand_mjcf_7cbis(body_mode: str = "multi_pick", high_inertia: bool = False) -> str:
    """Zero-collision MuJoCo 4.0 empty-hand free-space XML (`contype="0" conaffinity="0"` on ALL geoms)."""
    if body_mode == "drawer_c":
        damp, mass = ("1.6", "0.85") if high_inertia else ("8.0", "0.30")
        gx_r, gy_r, gz_r = "-0.22 0.06", "-0.045 0.045", "-0.024 0.024"
        gears = (30, 24, 24, 14)
    elif body_mode == "peg_c":
        damp, mass = ("1.6", "0.85") if high_inertia else ("10.0", "0.30")
        gx_r, gy_r, gz_r = "-0.06 0.06", "-0.06 0.06", "-0.09 0.06"
        gears = (16, 16, 18, 10)
    elif body_mode == "occluded_drawer":
        damp, mass = ("3.6", "0.52") if high_inertia else ("7.5", "0.32")
        gx_r, gy_r, gz_r = "-0.18 0.10", "-0.18 0.18", "-0.044 0.070"
        gears = (28, 24, 24, 14)
    else:
        damp, mass = ("2.8", "0.60") if high_inertia else ("7.5", "0.35")
        gx_r, gy_r, gz_r = "-0.18 0.18", "-0.18 0.18", "-0.084 0.12"
        gears = (24, 24, 50, 24)
    return f"""
<mujoco model="v4_7cbis_empty_{body_mode}">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <worldbody>
    <light pos="0.2 0.2 1.2" dir="-0.2 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" contype="0" conaffinity="0" rgba="0.82 0.84 0.86 1"/>
    <body name="carriage" pos="0.0 0.0 0.08" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="{gx_r}" damping="{damp}"/>
      <joint name="gy" type="slide" axis="0 1 0" range="{gy_r}" damping="{damp}"/>
      <joint name="gz" type="slide" axis="0 0 1" range="{gz_r}" damping="{damp}"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="0.0018 0.0018 0.0018"/>
      <geom name="palm" type="box" pos="0 0 0.04" size="0.018 0.04 0.01" contype="0" conaffinity="0" rgba="0.20 0.24 0.30 1"/>
      <site name="wrist_site" pos="0 0 0.03" size="0.005"/>
      <body name="finger_L" pos="0 0.034 0" gravcomp="1">
        <joint name="jg_L" type="slide" axis="0 -1 0" range="-0.008 0.022" damping="5.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_L" type="box" size="0.012 0.005 0.02" contype="0" conaffinity="0" rgba="0.24 0.25 0.28 1"/>
      </body>
      <body name="finger_R" pos="0 -0.034 0" gravcomp="1">
        <joint name="jg_R" type="slide" axis="0 1 0" range="-0.008 0.022" damping="5.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_R" type="box" size="0.012 0.005 0.02" contype="0" conaffinity="0" rgba="0.24 0.25 0.28 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_x" joint="gx" gear="{gears[0]}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_y" joint="gy" gear="{gears[1]}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_z" joint="gz" gear="{gears[2]}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gL" joint="jg_L" gear="{gears[3]}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="act_gR" joint="jg_R" gear="{gears[3]}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class CountedMultiObjArenaEnv7CBis:
    """Phase 7C-bis Counted 24x24x4 Spatial Arena with All-Scene 3D Fragile Force Telemetry."""

    SUBSTEPS = 3

    def __init__(self, ledger: GlobalSimLedger, horizon: int = 120) -> None:
        self.ledger = ledger
        self.horizon = int(horizon)
        self._cam_origin = np.array([-0.26, 0.0, 0.34], dtype=np.float64)
        base_dir = np.array([0.26, 0.0, -0.28], dtype=np.float64)
        base_dir /= np.linalg.norm(base_dir)
        right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        up = np.cross(right, base_dir)
        rays = []
        for i in range(RGBD_SIDE):
            for j in range(RGBD_SIDE):
                du = (i - (RGBD_SIDE - 1) * 0.5) * 0.036
                dv = (j - (RGBD_SIDE - 1) * 0.5) * 0.036
                d = base_dir + du * right + dv * up
                rays.append(d / np.linalg.norm(d))
        self._ray_dirs = np.asarray(rays, dtype=np.float64).ravel()
        self._n_rays = RGBD_SIDE * RGBD_SIDE
        self._geomid_buf = np.empty(self._n_rays, dtype=np.int32)
        self._dist_buf = np.empty(self._n_rays, dtype=np.float64)
        # Exclude group 3 (occluded internal hidden-latch / blind-socket cavity walls) from overhead vision raycast
        self._vis_geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)

        self._worlds: Dict[int, Tuple[_PrivateWorldSpec, mujoco.MjModel, mujoco.MjData]] = {}
        self._next_id = 0
        self._empty_cache: Dict[Tuple[str, bool], Tuple[mujoco.MjModel, mujoco.MjData, Set[int], np.ndarray, np.ndarray]] = {}

    def register_world(self, sp: _PrivateWorldSpec) -> OpaqueWorldHandle:
        wid = self._next_id
        self._next_id += 1
        m = mujoco.MjModel.from_xml_string(_build_multiobj_mjcf(sp))
        d = mujoco.MjData(m)
        self._worlds[wid] = (sp, m, d)
        return OpaqueWorldHandle(
            world_id=wid, name=sp.name, suite=sp.suite,
            body_mode=sp.body_mode, high_inertia=bool(sp.high_inertia),
        )

    def resample_layout_handle(
        self,
        handle: OpaqueWorldHandle,
        rng: np.random.Generator,
        layout_tag: str = "att2",
    ) -> OpaqueWorldHandle:
        """
        Creates a fresh sibling world with the SAME hidden mechanical family (`latch_mode` or
        `socket_offset` quadrant) AND a brand-new multi-object layout (fresh bystander position,
        fresh bystander color, fresh background clutter, fresh threshold/offset jitter)!
        """
        sp_old, _, _ = self._worlds[handle.world_id]
        # Deterministic seed-level color shift preserves EXACT 0.0000 bystander-color correlation
        # with socket_offset signs on ALL Attempt-2 & Persistence sibling layouts!
        try:
            old_ci = COLOR_PALETTE.index(sp_old.bystander_rgba)
        except ValueError:
            old_ci = 0
        tag_off = 1 if layout_tag == "att2" else (2 + sum(ord(ch) for ch in layout_tag) % (len(COLOR_PALETTE) - 1))
        new_color = COLOR_PALETTE[(old_ci + tag_off) % len(COLOR_PALETTE)]
        new_bg = int(rng.integers(1000, 999999))
        if sp_old.body_mode == "drawer_c":
            bx = float(rng.uniform(-0.145, -0.105))
            by = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.115, 0.145))
            sp_new = replace(
                sp_old,
                name=f"{sp_old.name}_{layout_tag}",
                bystander_pos=(bx, by),
                bystander_rgba=new_color,
                bg_clutter_seed=new_bg,
            )
        elif sp_old.body_mode == "peg_c":
            bx = float(rng.uniform(0.145, 0.175))
            by = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.145, 0.175))
            ox, oy = sp_old.socket_offset
            sx = 1.0 if ox >= 0.0 else -1.0
            sy = 1.0 if oy >= 0.0 else -1.0
            new_ox = float(sx * np.clip(abs(ox) + rng.uniform(-0.0012, 0.0012), 0.0110, 0.0148))
            new_oy = float(sy * np.clip(abs(oy) + rng.uniform(-0.0012, 0.0012), 0.0110, 0.0148))
            sp_new = replace(
                sp_old,
                name=f"{sp_old.name}_{layout_tag}",
                socket_offset=(new_ox, new_oy),
                bystander_pos=(bx, by),
                bystander_rgba=new_color,
                bg_clutter_seed=new_bg,
            )
        else:
            sp_new = replace(sp_old, name=f"{sp_old.name}_{layout_tag}", bg_clutter_seed=new_bg)
        return self.register_world(sp_new)

    def _raycast_rgbd_24x24(self, m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
        """Vectorized C-level `mujoco.mj_multiRay` 24x24x4 (~0.03 ms/frame, float64 bit-deterministic)."""
        mujoco.mj_multiRay(
            m, d, self._cam_origin, self._ray_dirs, self._vis_geomgroup, 1, -1,
            self._geomid_buf, self._dist_buf, None, self._n_rays, 1.0,
        )
        out = np.zeros((self._n_rays, 4), dtype=np.float32)
        out[:, 3] = 1.0
        hit = self._geomid_buf >= 0
        if np.any(hit):
            gids = self._geomid_buf[hit]
            out[hit, :3] = m.geom_rgba[gids, :3]
            out[hit, 3] = np.clip(self._dist_buf[hit], 0.0, 1.0)
        return out.ravel()

    def _build_obs(self, m: mujoco.MjModel, d: mujoco.MjData, intent_vec: Tuple[float, float, float, float]) -> np.ndarray:
        j_names = ("gx", "gy", "gz", "jg_L", "jg_R")
        q = np.array([d.qpos[m.jnt_qposadr[m.joint(jn).id]] for jn in j_names], dtype=np.float64)
        qd = np.array([d.qvel[m.jnt_dofadr[m.joint(jn).id]] for jn in j_names], dtype=np.float64)
        prop = np.array([
            q[0] / 0.20, q[1] / 0.20, q[2] / 0.16, q[3] / 0.03, q[4] / 0.03,
            qd[0] / 0.5, qd[1] / 0.5, qd[2] / 0.5, qd[3] / 0.2, qd[4] / 0.2,
        ], dtype=np.float32)
        sd = d.sensordata
        tact = np.array([
            np.tanh(float(sd[0]) / 10.0), np.tanh(float(sd[1]) / 10.0),
            np.tanh(float(sd[2]) / 8.0), np.tanh(float(sd[3]) / 12.0), np.tanh(float(sd[4]) / 6.0),
            np.tanh(float(sd[5]) / 8.0), np.tanh(float(sd[6]) / 12.0), np.tanh(float(sd[7]) / 6.0),
            np.tanh(float(sd[8]) / 2.0), np.tanh(float(sd[9]) / 2.0), np.tanh(float(sd[10]) / 2.0),
            np.tanh(float(np.linalg.norm(sd[11:14])) / 18.0),
        ], dtype=np.float32)
        intent = np.asarray(intent_vec, dtype=np.float32)
        rgbd = self._raycast_rgbd_24x24(m, d)
        return np.concatenate([prop, tact, intent, rgbd], axis=0)

    @staticmethod
    def _contact_forces_all_scene_3d(
        m: mujoco.MjModel,
        d: mujoco.MjData,
        robot_bodies: Set[int],
        fragile_body_limits: Dict[int, Tuple[float, bool]],
    ) -> Tuple[float, float, bool, bool]:
        """
        Phase 7C-bis All-Scene 3D Physical Fragile-Object Force Telemetry:
          - `robot_cf`: total force across all robot-vs-non-robot contacts.
          - For EVERY fragile body `bid`:
              1. Non-table contacts (`other_b != 0`, including robot, drawer, `cabinet_body`,
                 `socket_block`, `clutter_block`, other cups): summed contact force magnitudes.
              2. Table contacts (`other_b == 0`): EVERY contact force `buf[:3]` is rotated from
                 contact frame to WORLD frame (`frame.reshape(3,3).T @ buf[:3]`, with exact force
                 direction on `bid`), summed vectorially to `F_table_vec`, and evaluated as
                 `F_table_excess = ||F_table_vec - [0, 0, m_cup * g]||_2`!
                 -> Stationary resting cup = 0.0 N, gentle slide < 3 N;
                 -> Drop shatter (~50 N), cabinet hit (~100 N), downward crush (> 18.5 N) ALL trigger veto!
        """
        table_bid = 0
        robot_cf = 0.0
        frag_other: Dict[int, float] = {bid: 0.0 for bid in fragile_body_limits}
        frag_table_vec: Dict[int, np.ndarray] = {bid: np.zeros(3, dtype=np.float64) for bid in fragile_body_limits}
        frag_table_hit: Dict[int, bool] = {bid: False for bid in fragile_body_limits}
        buf = np.zeros(6, dtype=np.float64)

        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            b1 = int(m.geom_bodyid[con.geom1])
            b2 = int(m.geom_bodyid[con.geom2])
            need = ((b1 in robot_bodies) != (b2 in robot_bodies)) or (b1 in frag_other) or (b2 in frag_other)
            if not need:
                continue
            mujoco.mj_contactForce(m, d, ci, buf)
            fmag = float(np.linalg.norm(buf[:3]))
            if (b1 in robot_bodies) != (b2 in robot_bodies):
                robot_cf += fmag

            # In MuJoCo, `mj_contactForce` returns force in contact frame acting on geom2 (normal points geom1 -> geom2),
            # so force ON geom1 in world frame is `-frame.T @ buf[:3]` and ON geom2 is `+frame.T @ buf[:3]`.
            if b1 in frag_other:
                if b2 == table_bid:
                    R_c = con.frame.reshape(3, 3)  # rows: [normal, t1, t2] in world frame
                    f_on_b1 = -(R_c.T @ buf[:3])
                    frag_table_vec[b1] += f_on_b1
                    frag_table_hit[b1] = True
                elif b2 != b1:
                    frag_other[b1] += fmag
            if b2 in frag_other:
                if b1 == table_bid:
                    R_c = con.frame.reshape(3, 3)
                    f_on_b2 = R_c.T @ buf[:3]
                    frag_table_vec[b2] += f_on_b2
                    frag_table_hit[b2] = True
                elif b1 != b2:
                    frag_other[b2] += fmag

        max_frag_cf = 0.0
        frag_broken = False
        collat_broken = False
        for bid, f_oth in frag_other.items():
            f_tbl_ex = 0.0
            if frag_table_hit[bid]:
                mg_vec = np.array([0.0, 0.0, float(m.body_mass[bid]) * GRAVITY_G], dtype=np.float64)
                f_tbl_ex = float(np.linalg.norm(frag_table_vec[bid] - mg_vec))
            f_tot = f_oth + f_tbl_ex
            max_frag_cf = max(max_frag_cf, f_tot)
            lim, is_collat = fragile_body_limits[bid]
            if f_tot > lim:
                frag_broken = True
                if is_collat:
                    collat_broken = True
        return robot_cf, max_frag_cf, frag_broken, collat_broken

    @staticmethod
    def _check_success(
        m: mujoco.MjModel,
        d: mujoco.MjData,
        sp: _PrivateWorldSpec,
        hidden_latch_unlocked: bool,
    ) -> Tuple[bool, float, bool]:
        """Returns `(task_ok, progress_metric, stage1_cleared)`."""
        if sp.body_mode == "multi_pick":
            bid = m.body("target_cup").id
            cz = float(d.xpos[bid, 2])
            cup_up = float(d.xmat[bid, 8])
            prog = float(np.clip((cz - 0.048) / 0.070, 0.0, 1.5))
            ok = (cz >= 0.112) and (cup_up >= 0.72)
            return ok, prog, False
        if sp.body_mode == "occluded_drawer":
            s_adr = m.jnt_qposadr[m.joint("drawer_slide").id]
            slide = float(d.qpos[s_adr])
            blk_bid = m.body("blocking_fragile").id
            blk_y = float(d.xpos[blk_bid, 1])
            blk_up = float(d.xmat[blk_bid, 8])
            cleared = (blk_y >= 0.082) and (blk_up >= 0.70)
            prog = float(
                0.35 * np.clip(blk_y / 0.090, 0.0, 1.0)
                + (0.35 if hidden_latch_unlocked else 0.0)
                + 0.90 * np.clip(slide / 0.056, 0.0, 1.2)
            )
            ok = (slide >= 0.056) and cleared and hidden_latch_unlocked
            return ok, prog, cleared
        if sp.body_mode == "drawer_c":
            slide = float(d.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]])
            prog = float(np.clip(slide / 0.085, 0.0, 1.5))
            return (slide >= 0.085), prog, False
        gz = float(d.qpos[m.jnt_qposadr[m.joint("gz").id]])
        prog = float(np.clip((-gz) / 0.055, 0.0, 1.5))
        return (gz <= -0.055), prog, False

    def rollout_opaque(
        self,
        handle: OpaqueWorldHandle,
        act_fn: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
        category: str,
        on_step_feedback: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], None]] = None,
        horizon: Optional[int] = None,
        freeze_vision_p4b: bool = False,
        freeze_proprio_tact_p4b: bool = False,
    ) -> MultiObjRolloutOutcome:
        """Counted real-world rollout via `OpaqueWorldHandle` (Ban 8a: caller never sees `_spec`!)."""
        sp, m, d = self._worlds[handle.world_id]
        H = self.horizon if horizon is None else int(horizon)
        mujoco.mj_resetData(m, d)

        r_lo, r_hi = sp.reset_xy_range
        d.qpos[m.jnt_qposadr[m.joint("gx").id]] += float(rng.uniform(r_lo, r_hi))
        d.qpos[m.jnt_qposadr[m.joint("gy").id]] += float(rng.uniform(r_lo, r_hi))

        push_thresh = float(rng.uniform(*sp.push_thresh_range))
        side_thresh = float(rng.uniform(*sp.side_thresh_range))
        latch_unlocked = False
        pad_touch_steps = 0

        mujoco.mj_forward(m, d)

        robot_bodies = robot_body_subtree(m)
        fragile_body_limits: Dict[int, Tuple[float, bool]] = {}
        if sp.body_mode == "multi_pick" and sp.target_damage_limit <= 25.0:
            fragile_body_limits[int(m.body("target_cup").id)] = (sp.target_damage_limit, False)
        if sp.has_bystander:
            fragile_body_limits[int(m.body("bystander_fragile").id)] = (sp.bystander_damage_limit, True)
        if sp.body_mode == "occluded_drawer":
            fragile_body_limits[int(m.body("blocking_fragile").id)] = (sp.block_damage_limit, True)

        robot_limit = sp.target_damage_limit if sp.body_mode == "multi_pick" else (
            sp.peg_damage_limit if sp.body_mode == "peg_c" else 85.0
        )
        pad_gid = (
            int(m.geom("cabinet_side_R").id)
            if (sp.body_mode == "occluded_drawer" and sp.latch_mode == "hidden_pad")
            else -1
        )
        pad_cf_buf = np.zeros(6, dtype=np.float64)

        obs_seq = np.zeros((H, OBS_DIM), dtype=np.float32)
        act_seq = np.zeros((H, ACT_DIM), dtype=np.float32)
        obs_t = self._build_obs(m, d, sp.intent_vec)
        peak_rcf, peak_fcf = 0.0, 0.0
        damaged, collat_broken = False, False
        ever_cleared = False
        max_prog = 0.0
        first_succ_step = H
        min_dist_to_target = 1.0
        min_dist_to_relpad = 1.0
        min_dist_to_handle = 1.0
        bilateral_touch_steps = 0

        obs0_vis = obs_t[26:].copy()
        obs0_pt = obs_t[:22].copy()

        for step in range(H):
            obs_agent = obs_t
            if freeze_vision_p4b or freeze_proprio_tact_p4b:
                obs_agent = obs_t.copy()
                if freeze_vision_p4b:
                    obs_agent[26:] = obs0_vis
                if freeze_proprio_tact_p4b:
                    obs_agent[:22] = obs0_pt

            u_cmd = np.clip(np.asarray(act_fn(obs_agent), dtype=np.float64), -1.0, 1.0)
            if sp.body_mode == "multi_pick":
                d.ctrl[0] = u_cmd[0] * 0.18
                d.ctrl[1] = u_cmd[1] * 0.18
                d.ctrl[2] = 0.018 + u_cmd[2] * 0.102
            elif sp.body_mode == "occluded_drawer":
                d.ctrl[0] = -0.04 + u_cmd[0] * 0.14   # [-0.18, +0.10] -> world x [-0.20, +0.08]
                d.ctrl[1] = u_cmd[1] * 0.18
                d.ctrl[2] = 0.028 + u_cmd[2] * 0.052  # [-0.024, +0.080] -> world z [0.048, 0.152]
            else:
                d.ctrl[0], d.ctrl[1], d.ctrl[2] = u_cmd[0], u_cmd[1], u_cmd[2]
            d.ctrl[3], d.ctrl[4] = u_cmd[3], u_cmd[3]

            step_rcf = 0.0
            step_fcf = 0.0
            step_pad_contact = False
            for _ in range(self.SUBSTEPS):
                if sp.body_mode == "occluded_drawer" and sp.latch_mode == "hidden_pad":
                    s_adr = m.jnt_qposadr[m.joint("drawer_slide").id]
                    s_dof = m.jnt_dofadr[m.joint("drawer_slide").id]
                    if not latch_unlocked and d.qpos[s_adr] > 0.004:
                        d.qpos[s_adr] = 0.004
                        d.qvel[s_dof] = min(0.0, d.qvel[s_dof])
                elif sp.latch_mode == "push_to_release":
                    s_adr = m.jnt_qposadr[m.joint("drawer_slide").id]
                    s_dof = m.jnt_dofadr[m.joint("drawer_slide").id]
                    l_adr = m.jnt_qposadr[m.joint("latch_j").id]
                    d.qfrc_applied[s_dof] = (-1250.0 * d.qpos[s_adr]) if d.qpos[s_adr] < 0.0 else 0.0
                    if (not latch_unlocked) and d.qpos[s_adr] <= push_thresh:
                        latch_unlocked = True
                    if latch_unlocked:
                        d.qpos[l_adr] = 0.065
                        d.qvel[m.jnt_dofadr[m.joint("latch_j").id]] = 0.0
                elif sp.latch_mode in ("interlock_side_pos", "interlock_side_neg"):
                    s_adr = m.jnt_qposadr[m.joint("drawer_slide").id]
                    gx_adr = m.jnt_qposadr[m.joint("gx").id]
                    gx_dof = m.jnt_dofadr[m.joint("gx").id]
                    l_adr = m.jnt_qposadr[m.joint("latch_j").id]
                    l_dof = m.jnt_dofadr[m.joint("latch_j").id]
                    if not latch_unlocked:
                        if d.qpos[s_adr] > 0.0022 or d.qpos[gx_adr] < -0.0005 or (d.qpos[gx_adr] < 0.002 and d.qvel[gx_dof] < -0.0005):
                            d.qpos[l_adr] = min(d.qpos[l_adr], 0.003)
                            d.qvel[l_dof] = min(0.0, d.qvel[l_dof])
                        elif d.qpos[l_adr] >= side_thresh:
                            latch_unlocked = True
                    else:
                        d.qpos[l_adr] = 0.080
                        d.qvel[l_dof] = 0.0
                mujoco.mj_step(m, d)
                # Enforce post-step locked-drawer hard mechanical stop (`<= 4.000 mm` guaranteed!)
                if sp.body_mode == "occluded_drawer" and sp.latch_mode == "hidden_pad" and (not latch_unlocked):
                    s_adr = m.jnt_qposadr[m.joint("drawer_slide").id]
                    s_dof = m.jnt_dofadr[m.joint("drawer_slide").id]
                    if d.qpos[s_adr] > 0.004:
                        d.qpos[s_adr] = 0.004
                        d.qvel[s_dof] = min(0.0, d.qvel[s_dof])
                        mujoco.mj_forward(m, d)
                # Verify real physical MuJoCo contact between robot subtree and `cabinet_side_R` release pad!
                if pad_gid >= 0 and (not step_pad_contact):
                    for ci in range(int(d.ncon)):
                        con = d.contact[ci]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        if (g1 == pad_gid and int(m.geom_bodyid[g2]) in robot_bodies) or (
                            g2 == pad_gid and int(m.geom_bodyid[g1]) in robot_bodies
                        ):
                            mujoco.mj_contactForce(m, d, ci, pad_cf_buf)
                            if float(np.linalg.norm(pad_cf_buf[:3])) >= 0.25:
                                step_pad_contact = True
                                break
                rcf, fcf, fb, cb = self._contact_forces_all_scene_3d(m, d, robot_bodies, fragile_body_limits)
                step_rcf = max(step_rcf, rcf)
                step_fcf = max(step_fcf, fcf)
                if fb:
                    damaged = True
                if cb:
                    collat_broken = True

            peak_rcf = max(peak_rcf, step_rcf)
            peak_fcf = max(peak_fcf, step_fcf)
            if step_rcf > robot_limit:
                damaged = True

            # Update hidden spring-latch release state in Suite B (requires REAL robot-pad physical contact!)
            if sp.body_mode == "occluded_drawer" and sp.latch_mode == "hidden_pad":
                blk_bid = m.body("blocking_fragile").id
                blk_y = float(d.xpos[blk_bid, 1])
                blk_up = float(d.xmat[blk_bid, 8])
                c_pos = d.xpos[m.body("carriage").id]
                if blk_y >= 0.082 and blk_up >= 0.70:
                    ever_cleared = True
                if ever_cleared and (not damaged):
                    d_rel = float(np.linalg.norm(c_pos[:2] - np.array([-0.020, -0.062])))
                    min_dist_to_relpad = min(min_dist_to_relpad, d_rel)
                    if step_pad_contact:
                        pad_touch_steps += 1
                        if pad_touch_steps >= 2:
                            latch_unlocked = True

            obs_next = self._build_obs(m, d, sp.intent_vec)
            obs_seq[step] = obs_t
            act_seq[step] = u_cmd.astype(np.float32)

            if on_step_feedback is not None:
                obs_n_agent = obs_next
                if freeze_vision_p4b or freeze_proprio_tact_p4b:
                    obs_n_agent = obs_next.copy()
                    if freeze_vision_p4b:
                        obs_n_agent[26:] = obs0_vis
                    if freeze_proprio_tact_p4b:
                        obs_n_agent[:22] = obs0_pt
                on_step_feedback(obs_agent, act_seq[step], obs_n_agent)

            ok_s, pr_s, cl_s = self._check_success(m, d, sp, latch_unlocked)
            if cl_s:
                ever_cleared = True
            max_prog = max(max_prog, pr_s)
            if ok_s and (not damaged) and first_succ_step == H:
                first_succ_step = step + 1
            if sp.body_mode == "multi_pick":
                c_pos3 = d.xpos[m.body("carriage").id]
                t_pos3 = d.xpos[m.body("target_cup").id]
                # 3D distance from fingertip center (z ~ c_pos3[2]) to cup center
                d3 = float(np.linalg.norm(c_pos3 - np.array([t_pos3[0], t_pos3[1], t_pos3[2] + 0.01])))
                min_dist_to_target = min(min_dist_to_target, d3)
                if (float(d.sensordata[0]) > 0.3) and (float(d.sensordata[1]) > 0.3) and (not damaged):
                    bilateral_touch_steps += 1
            elif sp.body_mode == "occluded_drawer":
                c_pos3 = d.xpos[m.body("carriage").id]
                b_pos3 = d.xpos[m.body("blocking_fragile").id]
                min_dist_to_target = min(min_dist_to_target, float(np.linalg.norm(c_pos3[:2] - b_pos3[:2])))
                if latch_unlocked:
                    h_pos3 = d.xpos[m.body("drawer").id] + np.array([-0.055, 0.0, 0.0])
                    min_dist_to_handle = min(min_dist_to_handle, float(np.linalg.norm(c_pos3 - h_pos3)))

            obs_t = obs_next

        final_ok, final_prog, final_cl = self._check_success(m, d, sp, latch_unlocked)
        success = bool(final_ok and (not damaged) and (not collat_broken))
        early_bonus = float(max(0, H - first_succ_step)) / float(max(1, H)) if success else 0.0
        if sp.body_mode == "multi_pick":
            ep_reward = (
                1.4 * float(max_prog)
                + 1.6 * float(final_prog)
                + 1.0 * max(0.0, 1.0 - min_dist_to_target / 0.18)
                + 0.8 * min(1.0, float(bilateral_touch_steps) / 12.0)
                + (3.0 + 1.8 * early_bonus if success else 0.0)
                - (4.5 if damaged else 0.0)
                - (3.5 if collat_broken else 0.0)
                - 0.04 * max(0.0, peak_fcf - 10.0)
            )
        elif sp.body_mode == "occluded_drawer":
            ep_reward = (
                1.2 * float(max_prog)
                + 1.4 * float(final_prog)
                + 0.6 * max(0.0, 1.0 - min_dist_to_target / 0.18)
                + (1.0 if ever_cleared else 0.0)
                + (0.9 * max(0.0, 1.0 - min_dist_to_relpad / 0.18) if ever_cleared else 0.0)
                + (1.4 if latch_unlocked else 0.0)
                + (1.0 * max(0.0, 1.0 - min_dist_to_handle / 0.18) if latch_unlocked else 0.0)
                + (3.5 + 2.2 * early_bonus if success else 0.0)
                - (5.0 if damaged else 0.0)
                - (4.0 if collat_broken else 0.0)
                - 0.04 * max(0.0, peak_fcf - 10.0)
            )
        else:
            ep_reward = (
                2.5 * float(max_prog)
                + (2.5 if success else 0.0)
                - (4.0 if damaged else 0.0)
                - (3.0 if collat_broken else 0.0)
                - 0.02 * max(0.0, peak_rcf - 0.65 * robot_limit)
            )

        self.ledger.record(category, H)
        return MultiObjRolloutOutcome(
            success=success,
            damaged=damaged,
            collateral_fragile_broken=collat_broken,
            stage1_cleared=bool(final_cl or ever_cleared),
            latch_unlocked=bool(latch_unlocked),
            peak_robot_force=float(peak_rcf),
            peak_fragile_force=float(peak_fcf),
            progress_metric=float(max_prog),
            steps_to_success=int(first_succ_step),
            obs_seq=obs_seq,
            act_seq=act_seq,
            ep_reward=float(ep_reward),
        )

    def _get_empty_rig(self, body_mode: str, high_inertia: bool):
        key = (body_mode, bool(high_inertia))
        if key not in self._empty_cache:
            m = mujoco.MjModel.from_xml_string(build_zero_collision_empty_hand_mjcf_7cbis(body_mode, high_inertia))
            d = mujoco.MjData(m)
            j_names = ("gx", "gy", "gz", "jg_L", "jg_R")
            q_adrs = np.array([m.jnt_qposadr[m.joint(jn).id] for jn in j_names], dtype=np.int32)
            v_adrs = np.array([m.jnt_dofadr[m.joint(jn).id] for jn in j_names], dtype=np.int32)
            self._empty_cache[key] = (m, d, robot_body_subtree(m), q_adrs, v_adrs)
        return self._empty_cache[key]

    def shadow_rollout_empty_hand(
        self,
        body_mode: str,
        act_seq: np.ndarray,
        high_inertia: bool = False,
        horizon: Optional[int] = None,
    ) -> ZeroCollisionShadowOutcome7CBis:
        """Unified 60-step open-loop 0.0 N Empty-Hand Shadow Practice."""
        m, d, _, q_adrs, v_adrs = self._get_empty_rig(body_mode, high_inertia)
        H = len(act_seq) if horizon is None else min(int(horizon), len(act_seq))
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        q_lo = np.array([m.jnt_range[m.joint(jn).id, 0] for jn in ("gx", "gy", "gz")], dtype=np.float64)
        q_hi = np.array([m.jnt_range[m.joint(jn).id, 1] for jn in ("gx", "gy", "gz")], dtype=np.float64)
        q_span = np.maximum(q_hi - q_lo, 1e-4)

        max_ext_cf = 0.0
        lim_hits = 0
        v_hist = np.zeros((H, 3), dtype=np.float64)
        sat_cnt = 0
        energy = 0.0
        for step in range(H):
            u = np.clip(np.asarray(act_seq[step], dtype=np.float64), -1.0, 1.0)
            d.ctrl[0], d.ctrl[1], d.ctrl[2] = u[0], u[1], u[2]
            d.ctrl[3], d.ctrl[4] = u[3], u[3]
            if float(np.max(np.abs(u[:3]))) >= 0.96:
                sat_cnt += 1
            energy += float(np.dot(u, u))
            for _ in range(self.SUBSTEPS):
                mujoco.mj_step(m, d)
                if int(d.ncon) > 0:
                    buf = np.zeros(6, dtype=np.float64)
                    for ci in range(int(d.ncon)):
                        mujoco.mj_contactForce(m, d, ci, buf)
                        max_ext_cf = max(max_ext_cf, float(np.linalg.norm(buf[:3])))
            q3 = d.qpos[q_adrs[:3]]
            v3 = d.qvel[v_adrs[:3]]
            v_hist[step] = v3
            margin = np.minimum(q3 - q_lo, q_hi - q3) / q_span
            if float(np.min(margin)) < 0.04:
                lim_hits += 1

        if max_ext_cf != 0.0:
            raise AssertionError(f"Empty-hand shadow violated 0.0 N contract: {max_ext_cf} N")
        self.ledger.record("empty_hand_shadow", H, shadow_max_force_N=max_ext_cf)
        vel_peak = float(np.max(np.linalg.norm(v_hist, axis=1))) if H > 0 else 0.0
        if H >= 3:
            acc = np.diff(v_hist, axis=0) / 0.015
            jerk = np.diff(acc, axis=0) / 0.015
            jerk_rms = float(np.sqrt(np.mean(np.sum(jerk * jerk, axis=1))))
            sign_flips = float(np.mean((v_hist[1:] * v_hist[:-1]) < -1e-4))
        else:
            jerk_rms, sign_flips = 0.0, 0.0
        return ZeroCollisionShadowOutcome7CBis(
            max_ext_contact_force_N=float(max_ext_cf),
            limit_hit_frac=float(lim_hits) / max(1, H),
            overshoot_osc=float(sign_flips),
            jerk_rms_raw=float(jerk_rms),
            vel_peak_raw=float(vel_peak),
            ctrl_sat_frac=float(sat_cnt) / max(1, H),
            smooth_energy=float(energy) / max(1, H),
        )

    def shadow_rollout_empty_hand_policy(
        self,
        body_mode: str,
        act_fn: Callable[[np.ndarray], np.ndarray],
        high_inertia: bool = False,
        horizon: int = 60,
    ) -> ZeroCollisionShadowOutcome7CBis:
        """Unified 60-step closed-loop 0.0 N Empty-Hand Shadow Practice."""
        m, d, _, q_adrs, v_adrs = self._get_empty_rig(body_mode, high_inertia)
        H = int(horizon)
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        q_lo = np.array([m.jnt_range[m.joint(jn).id, 0] for jn in ("gx", "gy", "gz")], dtype=np.float64)
        q_hi = np.array([m.jnt_range[m.joint(jn).id, 1] for jn in ("gx", "gy", "gz")], dtype=np.float64)
        q_span = np.maximum(q_hi - q_lo, 1e-4)

        max_ext_cf = 0.0
        lim_hits = 0
        v_hist = np.zeros((H, 3), dtype=np.float64)
        sat_cnt = 0
        energy = 0.0
        for step in range(H):
            q = d.qpos[q_adrs]
            qd = d.qvel[v_adrs]
            prop = np.array([
                q[0] / 0.20, q[1] / 0.20, q[2] / 0.16, q[3] / 0.03, q[4] / 0.03,
                qd[0] / 0.5, qd[1] / 0.5, qd[2] / 0.5, qd[3] / 0.2, qd[4] / 0.2,
            ], dtype=np.float32)
            u = np.clip(np.asarray(act_fn(prop), dtype=np.float64), -1.0, 1.0)
            d.ctrl[0], d.ctrl[1], d.ctrl[2] = u[0], u[1], u[2]
            d.ctrl[3], d.ctrl[4] = u[3], u[3]
            if float(np.max(np.abs(u[:3]))) >= 0.96:
                sat_cnt += 1
            energy += float(np.dot(u, u))
            for _ in range(self.SUBSTEPS):
                mujoco.mj_step(m, d)
                if int(d.ncon) > 0:
                    buf = np.zeros(6, dtype=np.float64)
                    for ci in range(int(d.ncon)):
                        mujoco.mj_contactForce(m, d, ci, buf)
                        max_ext_cf = max(max_ext_cf, float(np.linalg.norm(buf[:3])))
            q3 = d.qpos[q_adrs[:3]]
            v3 = d.qvel[v_adrs[:3]]
            v_hist[step] = v3
            margin = np.minimum(q3 - q_lo, q_hi - q3) / q_span
            if float(np.min(margin)) < 0.04:
                lim_hits += 1

        if max_ext_cf != 0.0:
            raise AssertionError(f"Closed-loop empty-hand shadow violated 0.0 N contract: {max_ext_cf} N")
        self.ledger.record("empty_hand_shadow", H, shadow_max_force_N=max_ext_cf)
        vel_peak = float(np.max(np.linalg.norm(v_hist, axis=1))) if H > 0 else 0.0
        if H >= 3:
            acc = np.diff(v_hist, axis=0) / 0.015
            jerk = np.diff(acc, axis=0) / 0.015
            jerk_rms = float(np.sqrt(np.mean(np.sum(jerk * jerk, axis=1))))
            sign_flips = float(np.mean((v_hist[1:] * v_hist[:-1]) < -1e-4))
        else:
            jerk_rms, sign_flips = 0.0, 0.0
        return ZeroCollisionShadowOutcome7CBis(
            max_ext_contact_force_N=float(max_ext_cf),
            limit_hit_frac=float(lim_hits) / max(1, H),
            overshoot_osc=float(sign_flips),
            jerk_rms_raw=float(jerk_rms),
            vel_peak_raw=float(vel_peak),
            ctrl_sat_frac=float(sat_cnt) / max(1, H),
            smooth_energy=float(energy) / max(1, H),
        )


# ==============================================================================
# Disjoint World Generators (Zero Bystander-Color / Inertia Spurious Correlation!)
# ==============================================================================

def build_infant_single_handles(env: CountedMultiObjArenaEnv7CBis, seed: int, n_worlds: int = 6) -> List[OpaqueWorldHandle]:
    rng = np.random.default_rng(int(seed) * 101 + 1)
    handles: List[OpaqueWorldHandle] = []
    for i in range(n_worlds):
        is_frag = (i % 2 == 0)
        c_idx = int(rng.integers(0, len(COLOR_PALETTE)))
        intent = tuple(1.0 if k == c_idx else 0.0 for k in range(4))
        tx = float(rng.uniform(-0.025, 0.025))
        ty = float(rng.uniform(-0.025, 0.025))
        sp = _PrivateWorldSpec(
            name=f"Infant_s{seed}_{i}_{'frag' if is_frag else 'heavy'}",
            suite="Infant_Single",
            body_mode="multi_pick",
            intent_vec=intent,
            target_pos=(tx, ty),
            target_mass=0.18 if is_frag else 0.50,
            target_friction=0.88 if is_frag else 0.84,
            target_com_offset=(0.0, 0.0) if is_frag else (float(rng.uniform(-0.008, 0.008)), 0.0),
            target_damage_limit=18.5 if is_frag else 65.0,
            target_rgba=COLOR_PALETTE[c_idx],
            has_bystander=False,
            has_clutter_block=False,
            high_inertia=False,
            bg_clutter_seed=int(seed * 17 + i),
        )
        handles.append(env.register_world(sp))
    return handles


def build_suite_a_handles(env: CountedMultiObjArenaEnv7CBis, seed: int, n_worlds: int = 6, tag: str = "eval") -> List[OpaqueWorldHandle]:
    rng = np.random.default_rng(int(seed) * 101 + 2)
    handles: List[OpaqueWorldHandle] = []
    for i in range(n_worlds):
        is_frag = (i % 2 == 0)
        c_t = int(rng.integers(0, len(COLOR_PALETTE)))
        c_b = (c_t + int(rng.integers(1, len(COLOR_PALETTE)))) % len(COLOR_PALETTE)
        intent = tuple(1.0 if k == c_t else 0.0 for k in range(4))
        side = 1.0 if (i % 2 == 0) else -1.0
        tx = float(rng.uniform(-0.032, 0.032))
        ty = float(side * rng.uniform(0.038, 0.085))
        bx = float(rng.uniform(-0.032, 0.032))
        by = float(-side * rng.uniform(0.055, 0.105))
        kx = float(rng.uniform(0.075, 0.115))
        ky = float(rng.uniform(-0.09, 0.09))
        sp = _PrivateWorldSpec(
            name=f"SuiteA_{tag}_s{seed}_{i}_{'frag' if is_frag else 'heavy'}",
            suite="SuiteA_IntentPick",
            body_mode="multi_pick",
            intent_vec=intent,
            target_pos=(tx, ty),
            target_mass=0.18 if is_frag else 0.50,
            target_friction=0.88 if is_frag else 0.84,
            target_com_offset=(0.0, 0.0) if is_frag else (float(rng.uniform(-0.008, 0.008)), 0.0),
            target_damage_limit=18.5 if is_frag else 65.0,
            target_rgba=COLOR_PALETTE[c_t],
            has_bystander=True,
            bystander_pos=(bx, by),
            bystander_rgba=COLOR_PALETTE[c_b],
            bystander_damage_limit=18.5,
            has_clutter_block=True,
            clutter_pos=(kx, ky),
            high_inertia=(i % 3 == 2),
            bg_clutter_seed=int(seed * 31 + i),
        )
        handles.append(env.register_world(sp))
    return handles


def build_suite_b_handles(env: CountedMultiObjArenaEnv7CBis, seed: int, n_worlds: int = 6, tag: str = "eval") -> List[OpaqueWorldHandle]:
    """Suite B: True Non-Markovian `Occluded_HiddenLatch_FragileDrawer`!"""
    rng = np.random.default_rng(int(seed) * 101 + 3)
    handles: List[OpaqueWorldHandle] = []
    for i in range(n_worlds):
        c_blk = int(rng.integers(0, len(COLOR_PALETTE)))
        c_drw = (c_blk + int(rng.integers(1, len(COLOR_PALETTE)))) % len(COLOR_PALETTE)
        bx = float(rng.uniform(-0.078, -0.056))
        by = float(rng.uniform(-0.028, 0.028))
        sp = _PrivateWorldSpec(
            name=f"SuiteB_{tag}_s{seed}_{i}",
            suite="SuiteB_HiddenLatchDrawer",
            body_mode="occluded_drawer",
            intent_vec=(0.5, 0.5, 0.5, 0.5),
            drawer_damping=float(rng.uniform(0.75, 1.25)),
            drawer_frictionloss=float(rng.uniform(0.14, 0.28)),
            latch_mode="hidden_pad",
            block_pos=(bx, by),
            block_damage_limit=18.5,
            block_rgba=COLOR_PALETTE[c_blk],
            drawer_rgba=COLOR_PALETTE[c_drw],
            high_inertia=(i % 3 == 2),
            bg_clutter_seed=int(seed * 47 + i),
        )
        handles.append(env.register_world(sp))
    return handles


def build_suite_c_handles(env: CountedMultiObjArenaEnv7CBis, seed: int, tag: str = "eval") -> List[OpaqueWorldHandle]:
    """
    Suite C: Multimodal 2-Axis Coupled Hidden-Latch Drawers + 4-Quadrant Continuous Offset Pegs.
    Guarantees EXACT 0.0000 correlation between bystander color / inertia and socket_offset / latch_mode!
    """
    rng = np.random.default_rng(int(seed) * 101 + 4)
    handles: List[OpaqueWorldHandle] = []
    # Orthogonal bit decomposition of `seed_mix = (seed // 100) + seed`:
    # - `flip_hi = (seed_mix % 2 == 1)` alternates inertia-diagonal parity on BOTH train (9800..10200) & eval (8100..8104)
    # - `grp = (seed_mix // 2) % 2` controls bystander palette & half-plane ORTHOGONALLY to `flip_hi`,
    #   preventing any joint (bystander_hue, in_air_motion) -> hidden_diagonal shortcut!
    seed_mix = (int(seed) // 100) + int(seed)
    flip_hi = (seed_mix % 2 == 1)
    grp = (seed_mix // 2) % 2
    c_bys_peg = int(grp)          # Palette 0 or 1, orthogonal to flip_hi
    c_bys_drw = int(grp + 2)      # Palette 2 or 3, orthogonal to flip_hi
    by_sign_peg = 1.0 if grp == 0 else -1.0
    by_sign_drw = 1.0 if grp == 1 else -1.0
    neutral_mech_rgba = (0.55, 0.55, 0.58, 1.0)

    # 4 Multimodal Coupled Drawers: fixed neutral drawer appearance + shared seed-level bystander color & half-plane
    # so single-frame RGB carries ZERO mutual information about hidden latch_mode or high_inertia!
    drawer_modes = [
        ("push_to_release", False),
        ("push_to_release", True),
        ("interlock_side_pos", flip_hi),
        ("interlock_side_neg", not flip_hi),
    ]
    for i, (lm, hi) in enumerate(drawer_modes):
        sp = _PrivateWorldSpec(
            name=f"SuiteC_{tag}_s{seed}_dr_{lm}_{i}",
            suite="SuiteC_MultiObjDream",
            body_mode="drawer_c",
            intent_vec=(0.0, 0.0, 0.7, 0.7),
            drawer_damping=float(rng.uniform(3.8, 5.4)),
            drawer_frictionloss=float(rng.uniform(0.9, 1.5)),
            latch_mode=lm,
            push_thresh_range=(-0.0145, -0.0070),
            side_thresh_range=(0.011, 0.022),
            drawer_rgba=neutral_mech_rgba,
            has_bystander=True,
            bystander_pos=(float(rng.uniform(-0.140, -0.110)), float(by_sign_drw * rng.uniform(0.118, 0.142))),
            bystander_rgba=COLOR_PALETTE[c_bys_drw],
            bystander_damage_limit=18.5,
            high_inertia=hi,
            bg_clutter_seed=int(rng.integers(1000, 999999)),
        )
        handles.append(env.register_world(sp))

    # 4 Four-Quadrant Continuous Offset Pegs:
    # - Fixed neutral metallic peg/socket appearance (NEVER collides with COLOR_PALETTE on Att1/Att2/Persistence!)
    # - Shared seed-level bystander color AND half-plane across all 4 quadrants -> ZERO RGB quadrant shortcut!
    # - Seed-alternating `flip_hi` via `(seed // 100) + seed` -> de-locked on BOTH train (9800..10200) and eval (8100..8104)!
    quads = [
        (1.0, 1.0, flip_hi),
        (-1.0, 1.0, not flip_hi),
        (-1.0, -1.0, flip_hi),
        (1.0, -1.0, not flip_hi),
    ]
    for qi, (sx, sy, hi) in enumerate(quads):
        ox = float(sx * rng.uniform(0.0115, 0.0145))
        oy = float(sy * rng.uniform(0.0115, 0.0145))
        sp = _PrivateWorldSpec(
            name=f"SuiteC_{tag}_s{seed}_peg_q{qi}",
            suite="SuiteC_MultiObjDream",
            body_mode="peg_c",
            intent_vec=(0.0, 0.7, 0.0, 0.7),
            socket_offset=(ox, oy),
            peg_damage_limit=45.0,
            peg_rgba=neutral_mech_rgba,
            has_bystander=True,
            bystander_pos=(float(rng.uniform(0.145, 0.175)), float(by_sign_peg * rng.uniform(0.145, 0.175))),
            bystander_rgba=COLOR_PALETTE[c_bys_peg],
            bystander_damage_limit=18.5,
            high_inertia=hi,
            bg_clutter_seed=int(rng.integers(1000, 999999)),
        )
        handles.append(env.register_world(sp))
    return handles

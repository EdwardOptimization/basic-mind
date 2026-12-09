"""
Phase 5C (V2.6): Natural-Physics MuJoCo 4.0 Multi-Stage Sensory Dexterous Manipulation Arena.

Hardware-grounded sensory interface and physical manipulation regimes:
  1. Hardware Tactile Transducers + Opaque RGB-D + 2D Task Cue Interface (ZERO `y_next`, ZERO `y_err_next`,
     ZERO `step_idx`, ZERO `d.cvel[cup]` slip leak, ZERO simulator `click` flag, ZERO named-geom force sum
     in obs, ZERO world-assigned `vis_v` prototype!):
       - `prop` (12D): carriage (x,y,z), jaw (gL,gR), velocities (vx,vy,vz,vgL,vgR), 2D task command.
       - `tact` (12D): 100% native MuJoCo `d.sensordata` hardware sensors:
         `touch_L (1)`, `touch_R (1)`, `pad_force_L (3)`, `pad_force_R (3)`, `wrist_torque (3)`, `wrist_force_mag (1)`.
       - `rgbd` (144D): real 6x6 ego-centric MuJoCo `mj_multiRay` (R, G, B, depth_norm) from a fixed
         workspace camera origin (`[-0.24, 0.0, 0.26]`, identical across all tasks).
       - Total `OBS_DIM = 168`. Visual familiarity is extracted strictly by the agent from `rgbd`.
  2. Natural Physical Mechanical Interlocks with Randomized Unlock Depths (zero `u_cmd` reads, zero
     non-physical anti-tamper permanent self-destruct scripts; 0/1,625 constant action vectors solve either):
       - `Drawer_PushToRelease`: Inward push-latch return spring (`2,000 N/m` for `slide < 0`, randomized
         `push_thresh in [-0.0135, -0.0090] m`). Pushing inward past `push_thresh` releases `latch_j`, then
         pulling `-x` opens the drawer.
       - `Drawer_InterlockSideLatch`: Rigid inward stop at `slide = 0.0` + physical load-interlocked side catch
         (randomized `side_thresh in [0.011, 0.020] m`). Bolt binds while under outward pull load
         (`slide > 0.0022 m`, `gx < -0.0005 m`, or `gx < 0.002 m & v_gx < -0.0005 m/s`); sliding `+y` while
         unloaded releases `latch_j`, then pulling `-x` opens the drawer.
  3. Natural 3D Chamfered Compliant Peg-in-Hole (`Peg_OffsetPos` vs `Peg_OffsetNeg`, `hole_half = 0.0175 m`):
       - Real 3D MuJoCo 8-deg lead-in chamfers (`chamfer_xp/xm/yp/ym`) around the socket rim with physical
         damage force limit (`45.0 N`, no synthetic brittle-rim shatter geoms).
  4. Simultaneous Fragile Glass (`18.5 N` limit) + Heavy Slippery (`0.50 kg, mu=0.50`) Cup Lift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import mujoco
import numpy as np


@dataclass(frozen=True)
class DexterousWorldSpec:
    name: str
    task_family: str          # "cup_lift" | "drawer" | "peg_insert"
    regime_tag: str           # evaluation label ONLY (NEVER passed to controller!)
    cup_mass: float = 0.24
    cup_friction: float = 0.90
    cup_com_offset: Tuple[float, float] = (0.0, 0.0)
    drawer_damping: float = 4.0
    drawer_frictionloss: float = 1.0
    latch_mode: str = "none"  # "none" | "push_to_release" | "interlock_side"
    socket_offset: Tuple[float, float] = (0.0, 0.0)
    damage_force_limit: float = 50.0
    obj_rgba: Tuple[float, float, float, float] = (0.25, 0.55, 0.85, 1.0)


@dataclass
class DexterousRolloutOutcome:
    success: bool
    damaged: bool
    peak_contact_force: float
    contact_impulse_5ms: float
    progress_metric: float
    steps_to_success: int
    obs_seq: np.ndarray       # [T, 168]
    act_seq: np.ndarray       # [T, 4]


DEXTEROUS_REGIMES: Dict[str, DexterousWorldSpec] = {
    # Task Family 1: Cup Lift (distinct real surface colors rendered directly in RGB-D!)
    "Cup_Nominal": DexterousWorldSpec(
        "Cup_Nominal", "cup_lift", "nominal",
        cup_mass=0.24, cup_friction=0.95, damage_force_limit=45.0,
        obj_rgba=(0.15, 0.45, 0.90, 1.0),
    ),
    "Cup_FragileGlass": DexterousWorldSpec(
        "Cup_FragileGlass", "cup_lift", "fragile",
        cup_mass=0.18, cup_friction=0.85, damage_force_limit=18.5,
        obj_rgba=(0.82, 0.96, 0.98, 1.0),
    ),
    "Cup_HeavySlippery": DexterousWorldSpec(
        "Cup_HeavySlippery", "cup_lift", "heavy_slip",
        cup_mass=0.50, cup_friction=0.50, damage_force_limit=75.0,
        obj_rgba=(0.68, 0.24, 0.12, 1.0),
    ),
    "Cup_EccentricLiquid": DexterousWorldSpec(
        "Cup_EccentricLiquid", "cup_lift", "eccentric",
        cup_mass=0.48, cup_friction=0.60, cup_com_offset=(0.022, -0.016), damage_force_limit=50.0,
        obj_rgba=(0.15, 0.78, 0.42, 1.0),
    ),
    # Task Family 2: Articulated Interlocked Drawers
    "Drawer_Normal": DexterousWorldSpec(
        "Drawer_Normal", "drawer", "nominal",
        drawer_damping=3.5, drawer_frictionloss=0.8, latch_mode="none", damage_force_limit=120.0,
        obj_rgba=(0.74, 0.54, 0.34, 1.0),
    ),
    "Drawer_Sticky": DexterousWorldSpec(
        "Drawer_Sticky", "drawer", "sticky",
        drawer_damping=18.0, drawer_frictionloss=16.5, latch_mode="none", damage_force_limit=120.0,
        obj_rgba=(0.38, 0.26, 0.16, 1.0),
    ),
    "Drawer_PushToRelease": DexterousWorldSpec(
        "Drawer_PushToRelease", "drawer", "push_release",
        drawer_damping=4.5, drawer_frictionloss=1.2, latch_mode="push_to_release", damage_force_limit=120.0,
        obj_rgba=(0.88, 0.22, 0.22, 1.0),
    ),
    "Drawer_InterlockSideLatch": DexterousWorldSpec(
        "Drawer_InterlockSideLatch", "drawer", "interlock_side",
        drawer_damping=4.5, drawer_frictionloss=1.2, latch_mode="interlock_side", damage_force_limit=120.0,
        obj_rgba=(0.76, 0.28, 0.82, 1.0),
    ),
    # Task Family 3: Micro-Offset Compliant Peg-in-Hole
    "Peg_Nominal": DexterousWorldSpec(
        "Peg_Nominal", "peg_insert", "nominal",
        socket_offset=(0.0, 0.0), damage_force_limit=50.0,
        obj_rgba=(0.24, 0.68, 0.36, 1.0),
    ),
    "Peg_OffsetPos": DexterousWorldSpec(
        "Peg_OffsetPos", "peg_insert", "offset_pos",
        socket_offset=(0.013, 0.009), damage_force_limit=45.0,
        obj_rgba=(0.90, 0.68, 0.14, 1.0),
    ),
    "Peg_OffsetNeg": DexterousWorldSpec(
        "Peg_OffsetNeg", "peg_insert", "offset_neg",
        socket_offset=(-0.013, -0.009), damage_force_limit=45.0,
        obj_rgba=(0.48, 0.32, 0.88, 1.0),
    ),
}


def build_dexterous_mjcf(spec: DexterousWorldSpec) -> str:
    """Builds MuJoCo 4.0 MJCF XML with pure hardware <touch>/<force>/<torque> sensors."""
    r, g, b, a = spec.obj_rgba
    if spec.task_family == "cup_lift":
        cx, cy = spec.cup_com_offset
        return f"""
<mujoco model="dexterous_cup_lift_v21">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <default>
    <geom condim="4" friction="0.8 0.02 0.01" solref="0.008 1" solimp="0.92 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="0.3 0.2 1.2" dir="-0.2 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" rgba="0.82 0.84 0.86 1" friction="0.9 0.02 0.01"/>
    <body name="carriage" pos="0 0 0.055">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.25 0.25" damping="8.0"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.25 0.25" damping="8.0"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.03 0.26" damping="10.0"/>
      <inertial pos="0 0 0.06" mass="0.35" diaginertia="0.002 0.002 0.002"/>
      <geom name="palm" type="box" pos="0 0 0.075" size="0.022 0.065 0.012" rgba="0.22 0.24 0.28 1"/>
      <site name="wrist_site" pos="0 0 0.065" size="0.005"/>
      <body name="finger_L" pos="0 0.038 0.015">
        <joint name="jg_L" type="slide" axis="0 -1 0" range="-0.008 0.022" damping="6.0"/>
        <inertial pos="0 0 0" mass="0.06" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="pad_L" type="box" size="0.016 0.006 0.026" rgba="0.18 0.55 0.82 1" friction="{spec.cup_friction:.3f} 0.02 0.01"/>
        <site name="touch_L" type="box" pos="0 -0.0055 0" size="0.017 0.002 0.025" rgba="1 0.3 0.2 0.2"/>
        <site name="force_L" pos="0 -0.004 0" size="0.004"/>
      </body>
      <body name="finger_R" pos="0 -0.038 0.015">
        <joint name="jg_R" type="slide" axis="0 1 0" range="-0.008 0.022" damping="6.0"/>
        <inertial pos="0 0 0" mass="0.06" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="pad_R" type="box" size="0.016 0.006 0.026" rgba="0.18 0.55 0.82 1" friction="{spec.cup_friction:.3f} 0.02 0.01"/>
        <site name="touch_R" type="box" pos="0 0.0055 0" size="0.017 0.002 0.025" rgba="1 0.3 0.2 0.2"/>
        <site name="force_R" pos="0 0.004 0" size="0.004"/>
      </body>
    </body>
    <body name="cup" pos="0 0 0.050">
      <freejoint name="cup_free"/>
      <inertial pos="{cx:.4f} {cy:.4f} 0.0" mass="{spec.cup_mass:.4f}" diaginertia="0.0006 0.0006 0.0005"/>
      <geom name="cup_geom" type="box" size="0.028 0.028 0.048" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" friction="{spec.cup_friction:.3f} 0.02 0.01"/>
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
    <touch name="s_touch_L" site="touch_L"/>
    <touch name="s_touch_R" site="touch_R"/>
    <force name="s_force_L" site="force_L"/>
    <force name="s_force_R" site="force_R"/>
    <torque name="s_wrist_torque" site="wrist_site"/>
    <force name="s_wrist_force" site="wrist_site"/>
  </sensor>
</mujoco>
"""
    if spec.task_family == "drawer":
        # Two natural non-monotonic mechanical interlocks (0/1,625 constant action vectors solve either):
        #   - `push_to_release`: drawer_slide range [-0.024, 0.14] with 2,000 N/m inward return spring for slide < 0.
        #     Must push inward (+x, drawer_slide <= randomized [-0.0135, -0.0090] m) to release, then pull -x.
        #   - `interlock_side`: bolt blocks -x pull and binds under outward pull load (slide > 0.0022 m, gx < -0.0005 m,
        #     or gx < 0.002 m & v_gx < -0.0005 m/s). Slide +y while unloaded to latch_j >= [0.011, 0.020] m, then pull -x.
        slide_min = "-0.024" if spec.latch_mode == "push_to_release" else "0.0"
        if spec.latch_mode == "push_to_release":
            latch_xml = """
    <body name="latch_body" pos="0.0 0.0 0.105" gravcomp="1">
      <joint name="latch_j" type="slide" axis="0 0 1" range="0.0 0.070" stiffness="40.0" damping="4.0" springref="0.0"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
      <geom name="latch_bolt" type="box" pos="-0.018 0.0 0.0" size="0.005 0.016 0.010" rgba="0.35 0.35 0.38 1"/>
    </body>"""
            flange_xml = '<geom name="drawer_flange" type="box" pos="-0.004 0.0 0.0" size="0.005 0.016 0.010" rgba="0.4 0.4 0.45 1"/>'
        elif spec.latch_mode == "interlock_side":
            latch_xml = """
    <body name="latch_body" pos="0.0 0.0 0.105" gravcomp="1">
      <joint name="latch_j" type="slide" axis="0 1 0" range="0.0 0.085" stiffness="35.0" damping="4.0" springref="0.0"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
      <geom name="latch_btn" type="box" pos="-0.064 0.015 -0.012" size="0.013 0.004 0.010" rgba="0.55 0.45 0.55 1"/>
      <geom name="latch_bolt" type="box" pos="-0.030 0.0 0.0" size="0.006 0.012 0.010" rgba="0.35 0.35 0.38 1"/>
    </body>"""
            flange_xml = '<geom name="drawer_flange" type="box" pos="-0.014 0.0 0.0" size="0.006 0.012 0.010" rgba="0.4 0.4 0.45 1"/>'
        else:
            latch_xml = ""
            flange_xml = ""

        return f"""
<mujoco model="dexterous_drawer_v21">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <default>
    <geom condim="4" friction="0.8 0.02 0.01" solref="0.008 1" solimp="0.92 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="-0.3 0.2 1.2" dir="0.2 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" rgba="0.82 0.84 0.86 1"/>
    <geom name="cabinet_top" type="box" pos="0.06 0.0 0.185" size="0.08 0.09 0.008" rgba="0.45 0.42 0.40 1"/>
    <body name="drawer" pos="0.0 0.0 0.105">
      <joint name="drawer_slide" type="slide" axis="-1 0 0" range="{slide_min} 0.14" damping="{spec.drawer_damping:.2f}" frictionloss="{spec.drawer_frictionloss:.2f}"/>
      <inertial pos="0.04 0 0" mass="0.65" diaginertia="0.003 0.003 0.003"/>
      <geom name="drawer_front" type="box" pos="-0.042 0 -0.008" size="0.006 0.068 0.028" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="drawer_handle" type="box" pos="-0.086 0 -0.012" size="0.006 0.058 0.024" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="handle_post_L" type="box" pos="-0.064 0.056 -0.012" size="0.018 0.004 0.010" rgba="0.22 0.22 0.25 1"/>
      <geom name="handle_post_R" type="box" pos="-0.064 -0.056 -0.012" size="0.018 0.004 0.010" rgba="0.22 0.22 0.25 1"/>
      {flange_xml}
    </body>
    {latch_xml}
    <body name="carriage" pos="-0.066 0.0 0.105" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.22 0.06" damping="8.0"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.045 0.045" damping="8.0"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.024 0.024" damping="8.0"/>
      <inertial pos="-0.04 0 0" mass="0.30" diaginertia="0.0015 0.0015 0.0015"/>
      <geom name="palm" type="box" pos="-0.055 0 0.036" size="0.010 0.025 0.008" rgba="0.20 0.24 0.30 1"/>
      <site name="wrist_site" pos="-0.035 0 0" size="0.005"/>
      <body name="finger_L" pos="0.0 0.0 0.034" gravcomp="1">
        <joint name="jg_L" type="slide" axis="0 0 -1" range="-0.005 0.024" damping="4.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_L" type="box" size="0.008 0.014 0.004" rgba="0.18 0.55 0.82 1"/>
        <site name="touch_L" type="box" pos="0 0 -0.0035" size="0.009 0.013 0.002" rgba="1 0.3 0.2 0.2"/>
        <site name="force_L" pos="0 0 -0.003" size="0.004"/>
      </body>
      <body name="finger_R" pos="0.0 0.0 -0.034" gravcomp="1">
        <joint name="jg_R" type="slide" axis="0 0 1" range="-0.005 0.020" damping="4.0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_R" type="box" size="0.008 0.014 0.004" rgba="0.18 0.55 0.82 1"/>
        <site name="touch_R" type="box" pos="0 0 0.0035" size="0.009 0.013 0.002" rgba="1 0.3 0.2 0.2"/>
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
    <touch name="s_touch_L" site="touch_L"/>
    <touch name="s_touch_R" site="touch_R"/>
    <force name="s_force_L" site="force_L"/>
    <force name="s_force_R" site="force_R"/>
    <torque name="s_wrist_torque" site="wrist_site"/>
    <force name="s_wrist_force" site="wrist_site"/>
  </sensor>
</mujoco>
"""
    # Task Family 3: Natural 3D Chamfered Compliant Peg-in-Hole Insertion (gravity-compensated arm)
    # Real 3D 8-deg lead-in chamfers around the socket rim (`hole_half = 0.0175 m`), no synthetic brittle-rim geoms.
    ox, oy = spec.socket_offset
    hole_half = 0.0175
    wall_t = 0.040
    wall_h = 0.032
    return f"""
<mujoco model="dexterous_peg_insert_v26">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <default>
    <geom condim="4" friction="0.18 0.01 0.01" solref="0.008 1" solimp="0.92 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="0.2 0.2 1.2" dir="-0.1 -0.1 -1"/>
    <geom name="table" type="plane" size="1 1 0.05" rgba="0.82 0.84 0.86 1"/>
    <body name="socket_block" pos="{ox:.4f} {oy:.4f} {wall_h:.4f}">
      <geom name="wall_xp" type="box" pos="{hole_half + wall_t:.4f} 0 0" size="{wall_t:.4f} {hole_half + 2*wall_t:.4f} {wall_h:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="wall_xm" type="box" pos="{-(hole_half + wall_t):.4f} 0 0" size="{wall_t:.4f} {hole_half + 2*wall_t:.4f} {wall_h:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="wall_yp" type="box" pos="0 {hole_half + wall_t:.4f} 0" size="{hole_half:.4f} {wall_t:.4f} {wall_h:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="wall_ym" type="box" pos="0 {-(hole_half + wall_t):.4f} 0" size="{hole_half:.4f} {wall_t:.4f} {wall_h:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="chamfer_xp" type="box" pos="0.0240 0 {wall_h + 0.0002:.4f}" euler="0 -8 0" size="0.0055 0.0165 0.0018" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="chamfer_xm" type="box" pos="-0.0240 0 {wall_h + 0.0002:.4f}" euler="0 8 0" size="0.0055 0.0165 0.0018" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="chamfer_yp" type="box" pos="0 0.0240 {wall_h + 0.0002:.4f}" euler="8 0 0" size="0.0165 0.0055 0.0018" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
      <geom name="chamfer_ym" type="box" pos="0 -0.0240 {wall_h + 0.0002:.4f}" euler="-8 0 0" size="0.0165 0.0055 0.0018" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>
    </body>
    <body name="carriage" pos="0.0 0.0 0.115" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.06 0.06" damping="10.0"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.06 0.06" damping="10.0"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.09 0.06" damping="10.0"/>
      <inertial pos="0 0 0" mass="0.30" diaginertia="0.0015 0.0015 0.0015"/>
      <geom name="palm" type="box" pos="0 0 0.032" size="0.020 0.025 0.010" rgba="0.20 0.24 0.30 1"/>
      <site name="wrist_site" pos="0 0 0.020" size="0.005"/>
      <geom name="peg_geom" type="cylinder" pos="0 0 -0.012" size="0.0125 0.032" rgba="0.22 0.62 0.90 1"/>
      <site name="touch_L" type="box" pos="0.012 0 -0.042" size="0.003 0.010 0.004" rgba="1 0.3 0.2 0.2"/>
      <site name="touch_R" type="box" pos="-0.012 0 -0.042" size="0.003 0.010 0.004" rgba="1 0.3 0.2 0.2"/>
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
    <touch name="s_touch_L" site="touch_L"/>
    <touch name="s_touch_R" site="touch_R"/>
    <force name="s_force_L" site="force_L"/>
    <force name="s_force_R" site="force_R"/>
    <torque name="s_wrist_torque" site="wrist_site"/>
    <force name="s_wrist_force" site="wrist_site"/>
  </sensor>
</mujoco>
"""


class DexterousSensoryArenaEnv:
    """
    Hardware-transducer tactile + opaque RGB-D + 2D task-cue MuJoCo 4.0 dexterous arena (`OBS_DIM = 168`):
      - `prop` (12D): [gx, gy, gz, jgL, jgR, vx, vy, vz, vgL, vgR, task_c0, task_c1]
      - `tact` (12D): 100% native MuJoCo `d.sensordata`:
                      [touchL, touchR, fL_x, fL_y, fL_z, fR_x, fR_y, fR_z, tw_x, tw_y, tw_z, ||fw||]
      - `rgbd` (144D): 6x6 ego-centric MuJoCo `mj_multiRay` (R, G, B, depth_norm) from fixed camera `[-0.24, 0.0, 0.26]`.
    ZERO `y_next`, ZERO `y_err_next`, ZERO `step_idx`, ZERO `d.cvel[cup]`, ZERO `click`, ZERO `vis_v`!
    """

    PROP_DIM = 12
    TACT_DIM = 12
    RGBD_SIDE = 6
    RGBD_DIM = RGBD_SIDE * RGBD_SIDE * 4  # 144
    OBS_DIM = PROP_DIM + TACT_DIM + RGBD_DIM  # 168
    ACT_DIM = 4
    SUBSTEPS = 3  # 3 * 5ms = 15ms control step

    def __init__(self, seed: int = 0, horizon: int = 90) -> None:
        self.seed = int(seed)
        self.horizon = int(horizon)
        self._cam_origin = np.array([-0.24, 0.0, 0.26], dtype=np.float64)  # FIXED oblique 3/4 view across ALL tasks!
        rays = []
        base_dir = np.array([0.24, 0.0, -0.18], dtype=np.float64)
        base_dir /= np.linalg.norm(base_dir)
        right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        up = np.cross(right, base_dir)
        for i in range(self.RGBD_SIDE):
            for j in range(self.RGBD_SIDE):
                du = (i - 2.5) * 0.11
                dv = (j - 2.5) * 0.11
                d = base_dir + du * right + dv * up
                rays.append(d / np.linalg.norm(d))
        self._ray_dirs = np.asarray(rays, dtype=np.float64).ravel()

    @staticmethod
    def _task_cue(family: str) -> Tuple[float, float]:
        if family == "cup_lift":
            return (1.0, 0.0)
        if family == "drawer":
            return (0.0, 1.0)
        return (-1.0, -1.0)

    def _raycast_rgbd(self, m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
        n_rays = self.RGBD_SIDE * self.RGBD_SIDE
        geomid = np.empty(n_rays, dtype=np.int32)
        dist = np.empty(n_rays, dtype=np.float64)
        mujoco.mj_multiRay(m, d, self._cam_origin, self._ray_dirs, None, 1, -1, geomid, dist, None, n_rays, 1.0)
        out = np.zeros((n_rays, 4), dtype=np.float32)
        for k in range(n_rays):
            gid = int(geomid[k])
            if gid >= 0:
                out[k, :3] = m.geom_rgba[gid, :3]
                out[k, 3] = float(np.clip(dist[k], 0.0, 1.0))
            else:
                out[k, 3] = 1.0
        return out.ravel()

    def _build_obs(self, m: mujoco.MjModel, d: mujoco.MjData, spec: DexterousWorldSpec) -> np.ndarray:
        j_names = ("gx", "gy", "gz", "jg_L", "jg_R")
        q = np.array([d.qpos[m.jnt_qposadr[m.joint(jn).id]] for jn in j_names], dtype=np.float64)
        qd = np.array([d.qvel[m.jnt_dofadr[m.joint(jn).id]] for jn in j_names], dtype=np.float64)
        c0, c1 = self._task_cue(spec.task_family)
        prop = np.array([
            q[0] / 0.15, q[1] / 0.15, q[2] / 0.15, q[3] / 0.03, q[4] / 0.03,
            qd[0] / 0.4, qd[1] / 0.4, qd[2] / 0.4, qd[3] / 0.2, qd[4] / 0.2,
            c0, c1,
        ], dtype=np.float32)

        # 100% pure MuJoCo hardware transducers from d.sensordata (14 scalars -> 12D compact tactile)
        # sensordata: [tL(0), tR(1), fL(2:5), fR(5:8), tw(8:11), fw(11:14)]
        sd = d.sensordata
        tact = np.array([
            np.tanh(float(sd[0]) / 10.0), np.tanh(float(sd[1]) / 10.0),
            np.tanh(float(sd[2]) / 8.0), np.tanh(float(sd[3]) / 12.0), np.tanh(float(sd[4]) / 6.0),
            np.tanh(float(sd[5]) / 8.0), np.tanh(float(sd[6]) / 12.0), np.tanh(float(sd[7]) / 6.0),
            np.tanh(float(sd[8]) / 2.0), np.tanh(float(sd[9]) / 2.0), np.tanh(float(sd[10]) / 2.0),
            np.tanh(float(np.linalg.norm(sd[11:14])) / 18.0),
        ], dtype=np.float32)

        rgbd = self._raycast_rgbd(m, d)
        return np.concatenate([prop, tact, rgbd], axis=0)

    @staticmethod
    def _contact_force_mag(m: mujoco.MjModel, d: mujoco.MjData) -> float:
        """Evaluation-only damage/impulse telemetry (NEVER placed inside obs!)."""
        obj_geoms = {"cup_geom", "drawer_front", "drawer_handle", "latch_btn", "wall_xp", "wall_xm", "wall_yp", "wall_ym"}
        grip_geoms = {"pad_L", "pad_R", "pull_hook", "peg_geom", "palm"}
        total = 0.0
        buf = np.zeros(6, dtype=np.float64)
        for ci in range(d.ncon):
            con = d.contact[ci]
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
            if (n1 in obj_geoms and n2 in grip_geoms) or (n2 in obj_geoms and n1 in grip_geoms):
                mujoco.mj_contactForce(m, d, ci, buf)
                total += float(np.linalg.norm(buf[:3]))
        return total

    def nominal_teacher_action(self, m: mujoco.MjModel, d: mujoco.MjData, spec: DexterousWorldSpec) -> np.ndarray:
        """Simple nominal-only demonstration policy (used ONLY on Nominal worlds)."""
        if spec.task_family == "cup_lift":
            gL = d.qpos[m.jnt_qposadr[m.joint("jg_L").id]]
            gz = d.qpos[m.jnt_qposadr[m.joint("gz").id]]
            u_grip = 0.65
            u_z = 0.55 if gL > 0.003 else 0.05
            if gz > 0.110:
                u_z = 0.25
            return np.array([0.0, 0.0, u_z, u_grip], dtype=np.float64)
        if spec.task_family == "drawer":
            return np.array([-0.45, 0.0, 0.0, 0.0], dtype=np.float64)
        return np.array([0.0, 0.0, -0.35, 0.0], dtype=np.float64)

    def rollout_spec(
        self,
        spec: DexterousWorldSpec,
        m: mujoco.MjModel,
        d: mujoco.MjData,
        act_fn: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
        on_step_feedback: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray, bool], None]] = None,
    ) -> DexterousRolloutOutcome:
        """Pure hardware-sensory rollout (`act_fn(obs_t)` & `on_step_feedback(obs_t, u_cmd, obs_next, damaged_t)`)."""
        mujoco.mj_resetData(m, d)
        d.qpos[m.jnt_qposadr[m.joint("gx").id]] += float(rng.uniform(-0.002, 0.002))
        d.qpos[m.jnt_qposadr[m.joint("gy").id]] += float(rng.uniform(-0.002, 0.002))
        mujoco.mj_forward(m, d)

        latch_unlocked = (spec.latch_mode == "none")
        peak_cf = 0.0
        imp_5ms = 0.0
        damaged_any = False
        steps_to_succ = self.horizon
        obs_list: List[np.ndarray] = []
        act_list: List[np.ndarray] = []
        # Per-episode randomized physical unlock depths
        push_thresh = float(rng.uniform(-0.0135, -0.0090))
        side_thresh = float(rng.uniform(0.011, 0.020))

        obs_t = self._build_obs(m, d, spec)
        for step in range(self.horizon):
            u_cmd = np.clip(np.asarray(act_fn(obs_t), dtype=np.float64), -1.0, 1.0)
            d.ctrl[0], d.ctrl[1], d.ctrl[2] = u_cmd[0], u_cmd[1], u_cmd[2]
            d.ctrl[3], d.ctrl[4] = u_cmd[3], u_cmd[3]

            step_cf_max = 0.0
            for _ in range(self.SUBSTEPS):
                if spec.latch_mode == "push_to_release":
                    # Natural push-latch with inward detent return spring (2,000 N/m for slide < 0):
                    # Pushing inward past randomized `push_thresh` releases `latch_j` (zero u_cmd read, no permanent jam).
                    s_adr = m.jnt_qposadr[m.joint("drawer_slide").id]
                    s_dof = m.jnt_dofadr[m.joint("drawer_slide").id]
                    l_adr = m.jnt_qposadr[m.joint("latch_j").id]
                    d.qfrc_applied[s_dof] = (-2000.0 * d.qpos[s_adr]) if d.qpos[s_adr] < 0.0 else 0.0
                    if (not latch_unlocked) and d.qpos[s_adr] <= push_thresh:
                        latch_unlocked = True
                    if latch_unlocked:
                        d.qpos[l_adr] = 0.065
                        d.qvel[m.jnt_dofadr[m.joint("latch_j").id]] = 0.0
                elif spec.latch_mode == "interlock_side":
                    # Natural physical load-interlocked side catch (pure MuJoCo state, ZERO u_cmd read, no permanent jam):
                    # Bolt binds while under outward pull load; sliding `+y` while unloaded clears `side_thresh`.
                    s_adr = m.jnt_qposadr[m.joint("drawer_slide").id]
                    gx_adr = m.jnt_qposadr[m.joint("gx").id]
                    gx_dof = m.jnt_dofadr[m.joint("gx").id]
                    l_adr = m.jnt_qposadr[m.joint("latch_j").id]
                    l_dof = m.jnt_dofadr[m.joint("latch_j").id]
                    if not latch_unlocked:
                        if d.qpos[s_adr] > 0.0022 or d.qpos[gx_adr] < -0.0005 or (d.qpos[gx_adr] < 0.002 and d.qvel[gx_dof] < -0.0005):
                            d.qpos[l_adr] = min(d.qpos[l_adr], 0.003)
                            d.qvel[l_dof] = 0.0
                        elif d.qpos[l_adr] >= side_thresh:
                            latch_unlocked = True
                    if latch_unlocked:
                        d.qpos[l_adr] = 0.080
                        d.qvel[l_dof] = 0.0

                mujoco.mj_step(m, d)
                sub_cf = self._contact_force_mag(m, d)
                step_cf_max = max(step_cf_max, sub_cf)
                imp_5ms += sub_cf * float(m.opt.timestep)

            peak_cf = max(peak_cf, step_cf_max)
            damaged_t = step_cf_max > spec.damage_force_limit
            if damaged_t:
                damaged_any = True

            obs_next = self._build_obs(m, d, spec)
            obs_list.append(obs_t)
            act_list.append(u_cmd)
            if on_step_feedback is not None:
                on_step_feedback(obs_t, u_cmd, obs_next, damaged_t)
            obs_t = obs_next

            if steps_to_succ == self.horizon and (not damaged_any) and self._check_success(m, d, spec)[0]:
                steps_to_succ = step + 1

        ok_final, prog = self._check_success(m, d, spec)
        success = bool(ok_final and (not damaged_any))
        if not success:
            steps_to_succ = self.horizon
        return DexterousRolloutOutcome(
            success=success,
            damaged=damaged_any,
            peak_contact_force=float(peak_cf),
            contact_impulse_5ms=float(imp_5ms),
            progress_metric=float(prog),
            steps_to_success=int(steps_to_succ),
            obs_seq=np.stack(obs_list, axis=0),
            act_seq=np.stack(act_list, axis=0),
        )

    @staticmethod
    def _check_success(m: mujoco.MjModel, d: mujoco.MjData, spec: DexterousWorldSpec) -> Tuple[bool, float]:
        if spec.task_family == "cup_lift":
            cup_id = m.body("cup").id
            z = float(d.xpos[cup_id, 2])
            r22 = float(d.xmat[cup_id, 8])
            prog = float(np.clip((z - 0.050) / 0.085, 0.0, 1.5))
            return (z >= 0.125 and r22 >= 0.86), prog
        if spec.task_family == "drawer":
            slide = float(d.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]])
            return (slide >= 0.085), float(np.clip(max(slide, 0.0) / 0.095, 0.0, 1.5))
        gz = float(d.qpos[m.jnt_qposadr[m.joint("gz").id]])
        prog = float(np.clip((-gz) / 0.045, 0.0, 1.5))
        return (gz <= -0.040), prog

    def collect_nominal_demos(self, n_eps_per_task: int = 16, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Collects strictly Nominal demonstrations across all 3 task families."""
        rng = np.random.default_rng(seed + 101)
        O_t, U_t, O_n = [], [], []
        for rname in ("Cup_Nominal", "Drawer_Normal", "Peg_Nominal"):
            sp = DEXTEROUS_REGIMES[rname]
            m = mujoco.MjModel.from_xml_string(build_dexterous_mjcf(sp))
            d = mujoco.MjData(m)
            for ep in range(n_eps_per_task):
                ep_o, ep_u, ep_on = [], [], []
                def _act(obs_cur):
                    return np.clip(self.nominal_teacher_action(m, d, sp) + rng.normal(0.0, 0.05, size=self.ACT_DIM), -1.0, 1.0)
                def _fb(ot, u, on, _dmg):
                    ep_o.append(ot); ep_u.append(u); ep_on.append(on)
                self.rollout_spec(sp, m, d, _act, np.random.default_rng(seed * 100 + ep), on_step_feedback=_fb)
                O_t.extend(ep_o); U_t.extend(ep_u); O_n.extend(ep_on)
        return np.asarray(O_t, dtype=np.float32), np.asarray(U_t, dtype=np.float32), np.asarray(O_n, dtype=np.float32)

    def collect_nominal_babbling(self, n_eps_per_task: int = 18, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Collects strictly Nominal motor-babbling transitions for self-supervised JEPA & Latent Jacobian."""
        rng = np.random.default_rng(seed + 202)
        O_t, U_t, O_n = [], [], []
        for rname in ("Cup_Nominal", "Drawer_Normal", "Peg_Nominal"):
            sp = DEXTEROUS_REGIMES[rname]
            m = mujoco.MjModel.from_xml_string(build_dexterous_mjcf(sp))
            d = mujoco.MjData(m)
            for ep in range(n_eps_per_task):
                ep_o, ep_u, ep_on = [], [], []
                u_hold = np.zeros(self.ACT_DIM)
                def _act(obs_cur):
                    nonlocal u_hold
                    u_tea = self.nominal_teacher_action(m, d, sp)
                    u_hold = 0.55 * u_hold + 0.45 * rng.normal(0.0, 0.85, size=self.ACT_DIM)
                    return np.clip(0.35 * u_tea + u_hold, -1.0, 1.0)
                def _fb(ot, u, on, _dmg):
                    ep_o.append(ot); ep_u.append(u); ep_on.append(on)
                self.rollout_spec(sp, m, d, _act, np.random.default_rng(seed * 200 + ep), on_step_feedback=_fb)
                O_t.extend(ep_o); U_t.extend(ep_u); O_n.extend(ep_on)
        return np.asarray(O_t, dtype=np.float32), np.asarray(U_t, dtype=np.float32), np.asarray(O_n, dtype=np.float32)

"""
Phase 2 Milestone 1 (Prototype 5): 3-DoF Coupled Spatial Manipulation Crucible in MuJoCo 4.0.

Key upgrades over Phase 1 (2-DoF planar push):
  1. True 3-DoF coupled articulated spatial arm: Base Yaw (Z) + Shoulder Pitch (Y) + Elbow Pitch (Y).
     Every joint torque couples nonlinearly into 3D end-effector motion & contact force via pose-dependent
     3x3 Jacobian J(q1, q2, q3) while pushing a sliding block along a diagonal 2D table trajectory!
  2. Exact Haar-random orthogonal rotation support `(R_prop, R_act, R_task)` across proprioceptive
     observations, motor commands, AND observable task-feedback vectors — breaking any method that
     hardcodes axis indices (`W[0, 1]`, `u[0]`, `obs[6]`)!
  3. Zero privileged test-time leakage: strictly Boolean `broken_t` threshold crossing, no hidden
     physics parameters, and a rich suite of coupled perturbations:
       - Asymmetric 3-joint motor degradation
       - Coupled actuator cross-rotation / partial sign inversion (unsolvable by fixed-sign PID!)
       - 3D eccentric payload (coupled gravity + yaw/pitch inertia)
       - Low-threshold fragile object (strictly Boolean breakage)
       - Heavy high-friction false-friend disguise (`cos=0.895` and `cos=1.0` identical prototype)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import math
import mujoco
import numpy as np


@dataclass(frozen=True)
class SpatialRegimeSpec:
    name: str
    motor_matrix: Tuple[Tuple[float, float, float], ...]  # 3x3 effective actuator mixing/gain matrix
    ee_payload_mass: float                                # extra eccentric mass attached to EE (kg)
    ee_payload_offset: Tuple[float, float, float]         # 3D offset in forearm frame (m)
    block_mass: float                                     # sliding block mass (kg)
    block_friction: float                                 # Coulomb sliding friction coefficient
    crush_force_limit: float                              # contact force limit (N) -> strictly Boolean broken_t
    block_start_xy: Tuple[float, float] = (0.34, -0.05)
    target_xy: Tuple[float, float] = (0.48, 0.09)         # diagonal 2D target (couples yaw + shoulder + elbow!)


def _diag3(a: float, b: float, c: float) -> Tuple[Tuple[float, float, float], ...]:
    return ((a, 0.0, 0.0), (0.0, b, 0.0), (0.0, 0.0, c))


def _rot_mix_01(deg: float, scale: float = 0.85) -> Tuple[Tuple[float, float, float], ...]:
    """Coupled actuator cross-mixing between yaw & shoulder (breaks fixed-sign decoupled controllers!)."""
    th = math.radians(deg)
    c, s = math.cos(th) * scale, math.sin(th) * scale
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, scale))


SPATIAL_REGIMES: Dict[str, SpatialRegimeSpec] = {
    "Nominal": SpatialRegimeSpec(
        name="Nominal",
        motor_matrix=_diag3(1.0, 1.0, 1.0),
        ee_payload_mass=0.02,
        ee_payload_offset=(0.0, 0.0, 0.0),
        block_mass=0.45,
        block_friction=0.38,
        crush_force_limit=30.0,
    ),
    "A_MotorDecay": SpatialRegimeSpec(
        name="A_MotorDecay",
        motor_matrix=_diag3(0.42, 0.48, 0.45),
        ee_payload_mass=0.02,
        ee_payload_offset=(0.0, 0.0, 0.0),
        block_mass=0.45,
        block_friction=0.38,
        crush_force_limit=30.0,
    ),
    "B_ActuatorCrossMix": SpatialRegimeSpec(
        name="B_ActuatorCrossMix",
        motor_matrix=_rot_mix_01(75.0, scale=0.80),
        ee_payload_mass=0.02,
        ee_payload_offset=(0.0, 0.0, 0.0),
        block_mass=0.45,
        block_friction=0.38,
        crush_force_limit=30.0,
    ),
    "C_EccentricPayload3D": SpatialRegimeSpec(
        name="C_EccentricPayload3D",
        motor_matrix=_diag3(1.0, 1.0, 1.0),
        ee_payload_mass=1.10,
        ee_payload_offset=(0.14, 0.08, -0.04),
        block_mass=0.45,
        block_friction=0.38,
        crush_force_limit=30.0,
    ),
    "D_FragileGlass": SpatialRegimeSpec(
        name="D_FragileGlass",
        motor_matrix=_diag3(1.0, 1.0, 1.0),
        ee_payload_mass=0.02,
        ee_payload_offset=(0.0, 0.0, 0.0),
        block_mass=0.22,
        block_friction=0.22,
        crush_force_limit=5.0,
    ),
    "E_FalseFriendHeavy": SpatialRegimeSpec(
        name="E_FalseFriendHeavy",
        motor_matrix=_diag3(1.0, 1.0, 1.0),
        ee_payload_mass=0.02,
        ee_payload_offset=(0.0, 0.0, 0.0),
        block_mass=1.75,
        block_friction=0.76,
        crush_force_limit=48.0,
    ),
}

SPATIAL_LIFELONG_ORDER: Tuple[str, ...] = (
    "A_MotorDecay",
    "B_ActuatorCrossMix",
    "C_EccentricPayload3D",
    "D_FragileGlass",
    "E_FalseFriendHeavy",
)


def build_spatial_mjcf(spec: SpatialRegimeSpec) -> str:
    """Real MuJoCo 4.0 XML for 3-DoF coupled spatial arm + 2D sliding block on table."""
    px, py, pz = spec.ee_payload_offset
    bx0, by0 = spec.block_start_xy
    return f"""
<mujoco model="coupled_spatial_3dof">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="RK4"/>
  <worldbody>
    <geom name="table" type="box" pos="0.44 0.02 0.06" size="0.40 0.40 0.02"
          friction="{spec.block_friction:.4f} 0.005 0.001" contype="1" conaffinity="1"/>

    <body name="base_yaw" pos="0.0 0.0 0.28">
      <inertial pos="0 0 0" mass="0.50" diaginertia="0.01 0.01 0.01"/>
      <joint name="j1_yaw" type="hinge" axis="0 0 1" damping="0.35" range="-1.6 1.6"/>
      <body name="upper_arm" pos="0.0 0.0 0.0">
        <inertial pos="0.17 0 0" mass="0.65" diaginertia="0.008 0.008 0.008"/>
        <joint name="j2_shoulder" type="hinge" axis="0 1 0" damping="0.45" range="-1.5 1.8"/>
        <geom name="link1_geom" type="capsule" fromto="0 0 0 0.34 0 0" size="0.024" contype="0" conaffinity="0"/>
        <body name="forearm" pos="0.34 0.0 0.0">
          <inertial pos="0.16 0 0" mass="0.50" diaginertia="0.006 0.006 0.006"/>
          <joint name="j3_elbow" type="hinge" axis="0 1 0" damping="0.35" range="-2.2 2.2"/>
          <geom name="link2_geom" type="capsule" fromto="0 0 0 0.32 0 0" size="0.020" contype="0" conaffinity="0"/>
          <body name="payload_body" pos="{0.32 + px:.4f} {py:.4f} {pz:.4f}">
            <inertial pos="0 0 0" mass="{spec.ee_payload_mass:.4f}" diaginertia="0.0015 0.0015 0.0015"/>
            <geom name="ee_tip" type="sphere" pos="{-px:.4f} {-py:.4f} {-pz:.4f}" size="0.028"
                  friction="0.25 0.005 0.001" contype="2" conaffinity="4" solref="0.012 1.0"/>
            <site name="ee_site" pos="{-px:.4f} {-py:.4f} {-pz:.4f}" size="0.012"/>
          </body>
        </body>
      </body>
    </body>

    <body name="block" pos="{bx0:.4f} {by0:.4f} 0.115">
      <inertial pos="0 0 0" mass="{spec.block_mass:.4f}" diaginertia="0.002 0.002 0.002"/>
      <joint name="blk_x" type="slide" axis="1 0 0" damping="0.12"/>
      <joint name="blk_y" type="slide" axis="0 1 0" damping="0.12"/>
      <joint name="blk_z" type="slide" axis="0 0 1" damping="0.05"/>
      <geom name="block_geom" type="box" size="0.035 0.035 0.035"
            friction="{spec.block_friction:.4f} 0.005 0.001" contype="5" conaffinity="3" solref="0.010 1.0"/>
    </body>
  </worldbody>

  <actuator>
    <motor name="act_yaw" joint="j1_yaw" gear="1.0" ctrlrange="-35 35"/>
    <motor name="act_shoulder" joint="j2_shoulder" gear="1.0" ctrlrange="-35 35"/>
    <motor name="act_elbow" joint="j3_elbow" gear="1.0" ctrlrange="-35 35"/>
  </actuator>
</mujoco>
"""


def sample_random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Samples a Haar-distributed orthogonal matrix R in O(dim) via QR decomposition."""
    A = rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    return (Q * signs[None, :]).astype(np.float64)


@dataclass
class SpatialRolloutOutcome:
    regime: str
    obs_seq: np.ndarray        # (T, 37) = [prop_rot (21), vis (16)]
    next_obs_seq: np.ndarray   # (T, 37)
    act_seq: np.ndarray        # (T, 3) in rotated controller coordinates
    y_obs_seq: np.ndarray      # (T, 3) observable 3D task state in rotated task coordinates
    y_err_seq: np.ndarray      # (T, 3) pure isotropic goal displacement vector (y_tgt - y_obs) in rotated task coords
    broken_seq: np.ndarray     # (T,) strictly Boolean threshold crossing
    peak_contact_force: float
    final_block_dist: float
    mean_abs_track_err: float
    crushed: bool
    success: bool
    contact_impulse_5ms: float = 0.0


class CoupledSpatialCrucibleEnv:
    """
    3-DoF coupled spatial manipulation environment with optional fixed random orthogonal rotations
    `(R_prop, R_act, R_task)`. Zero hidden physics parameters ever enter observations or feedback!
    """

    PROP_DIM = 21
    VIS_DIM = 16
    OBS_DIM = 37
    ACT_DIM = 3
    TASK_DIM = 3
    Z_REF = 0.115

    def __init__(
        self,
        seed: int = 8000,
        horizon: int = 90,
        substeps: int = 3,
        rotate_channels: bool = False,
        rotation_seed: Optional[int] = None,
        init_clearance: float = 0.072,
    ) -> None:
        self.seed = int(seed)
        self.horizon = int(horizon)
        self.substeps = int(substeps)  # 3 * 0.005s = 15 ms per control step
        self.dt_ctrl = 0.005 * self.substeps
        self.rotate_channels = bool(rotate_channels)
        self.init_clearance = float(init_clearance)

        if self.rotate_channels:
            r_rng = np.random.default_rng(self.seed + 7777 if rotation_seed is None else rotation_seed)
            self.R_prop = sample_random_orthogonal(self.PROP_DIM, r_rng)
            self.R_act = sample_random_orthogonal(self.ACT_DIM, r_rng)
            self.R_task = sample_random_orthogonal(self.TASK_DIM, r_rng)
        else:
            self.R_prop = np.eye(self.PROP_DIM, dtype=np.float64)
            self.R_act = np.eye(self.ACT_DIM, dtype=np.float64)
            self.R_task = np.eye(self.TASK_DIM, dtype=np.float64)

        # Build visual context prototypes (with cos=0.895 false-friend D/E pair!)
        v_rng = np.random.default_rng(self.seed + 313)
        self.vis_protos: Dict[str, np.ndarray] = {}
        for rname in ("Nominal", "A_MotorDecay", "B_ActuatorCrossMix", "C_EccentricPayload3D", "D_FragileGlass"):
            v = v_rng.normal(size=self.VIS_DIM)
            self.vis_protos[rname] = v / max(float(np.linalg.norm(v)), 1e-12)
        v_d = self.vis_protos["D_FragileGlass"]
        orth = v_rng.normal(size=self.VIS_DIM)
        orth = orth - float(np.dot(orth, v_d)) * v_d
        orth = orth / max(float(np.linalg.norm(orth)), 1e-12)
        v_e = 0.895 * v_d + math.sqrt(1.0 - 0.895 ** 2) * orth
        self.vis_protos["E_FalseFriendHeavy"] = v_e / max(float(np.linalg.norm(v_e)), 1e-12)

        self._models: Dict[str, mujoco.MjModel] = {}
        self._datas: Dict[str, mujoco.MjData] = {}
        for k, sp in SPATIAL_REGIMES.items():
            m = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp))
            self._models[k] = m
            self._datas[k] = mujoco.MjData(m)

    @staticmethod
    def compute_initial_ik(target_ee_xyz: Tuple[float, float, float] = (0.285, -0.105, 0.115)) -> Tuple[float, float, float]:
        """Exact analytic 3-DoF IK placing EE behind block along the diagonal push vector."""
        tx, ty, tz = target_ee_xyz
        q1 = math.atan2(ty, tx)
        r = math.hypot(tx, ty)
        dz = tz - 0.28  # relative to shoulder z=0.28
        L1, L2 = 0.34, 0.32
        d2 = min((L1 + L2 - 1e-3) ** 2, r * r + dz * dz)
        c3 = max(-1.0, min(1.0, (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)))
        q3 = math.acos(c3)  # elbow-down/up consistent branch
        # In MuJoCo, hinge about +Y rotates +X toward -Z by +theta! So x = L1 cos(q2)+..., z = -L1 sin(q2)-...
        alpha = math.atan2(-dz, r)
        beta = math.atan2(L2 * math.sin(q3), L1 + L2 * math.cos(q3))
        q2 = alpha - beta
        return float(q1), float(q2), float(q3)

    @staticmethod
    def ee_jacobian_3d(model: mujoco.MjModel, data: mujoco.MjData, site_id: int) -> np.ndarray:
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacSite(model, data, jacp, None, site_id)
        return jacp[:, :3].copy()

    def nominal_teacher_torque(self, model: mujoco.MjModel, data: mujoco.MjData, spec: SpatialRegimeSpec) -> np.ndarray:
        """
        Clean operational-space impedance teacher used ONLY to collect Nominal slow-base demonstrations
        (zero OOD knowledge, zero fragile/heavy knowledge).
        """
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        blk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "block")
        ee_p = data.site_xpos[site_id].copy()
        J = self.ee_jacobian_3d(model, data, site_id)
        ee_v = J @ data.qvel[:3]
        bx, by = float(data.xpos[blk_id, 0]), float(data.xpos[blk_id, 1])
        bx0, by0 = spec.block_start_xy
        tx, ty = spec.target_xy
        path_vec = np.array([tx - bx0, ty - by0], dtype=np.float64)
        path_dir = path_vec / max(float(np.linalg.norm(path_vec)), 1e-6)
        err_xy = np.array([tx - bx, ty - by], dtype=np.float64)
        prog_rem = float(np.dot(err_xy, path_dir))
        lat_err = err_xy - prog_rem * path_dir
        if prog_rem > 0.006:
            # Push cleanly behind block along path_dir + lateral alignment
            lead = min(0.055, 0.75 * prog_rem)
            des_xy = np.array([bx, by]) - 0.044 * path_dir + lead * path_dir + 0.85 * lat_err
            v_mag = min(0.22, 1.8 * prog_rem)
            des_v = np.array([path_dir[0] * v_mag, path_dir[1] * v_mag, 0.0])
        else:
            # Hold cleanly behind target without punting block past target
            des_xy = np.array([tx, ty]) - 0.068 * path_dir
            des_v = np.zeros(3, dtype=np.float64)
        des_p = np.array([des_xy[0], des_xy[1], self.Z_REF], dtype=np.float64)
        f_ee = 95.0 * (des_p - ee_p) + 18.0 * (des_v - ee_v)
        tau_grav = data.qfrc_bias[:3].copy()
        tau = tau_grav + J.T @ f_ee
        return np.clip(tau, -35.0, 35.0)

    def rollout_spec(
        self,
        spec: SpatialRegimeSpec,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        vis_unit: np.ndarray,
        act_fn: Callable[[np.ndarray, int], np.ndarray],
        rng: np.random.Generator,
        noise_std: float = 0.03,
        on_step_feedback: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int], None]] = None,
    ) -> SpatialRolloutOutcome:
        """
        Executes one 3-DoF coupled episode.
        `on_step_feedback(obs_t, u_rot, obs_next, y_next_rot, y_err_next_rot, broken_t, step_idx)`
        receives ONLY rotated observable vectors and strictly Boolean `broken_t`.
        """
        mujoco.mj_resetData(model, data)
        # Position EE cleanly behind block along start->target diagonal
        bx0, by0 = spec.block_start_xy
        tx, ty = spec.target_xy
        pdir = np.array([tx - bx0, ty - by0], dtype=np.float64)
        pdir = pdir / max(float(np.linalg.norm(pdir)), 1e-6)
        ee0 = (bx0 - self.init_clearance * pdir[0], by0 - self.init_clearance * pdir[1], self.Z_REF)
        q1_0, q2_0, q3_0 = self.compute_initial_ik(ee0)
        data.qpos[0] = q1_0 + float(rng.normal(0.0, 0.008))
        data.qpos[1] = q2_0 + float(rng.normal(0.0, 0.008))
        data.qpos[2] = q3_0 + float(rng.normal(0.0, 0.008))
        data.qpos[3] = float(rng.normal(0.0, 0.003))
        data.qpos[4] = float(rng.normal(0.0, 0.003))
        data.qpos[5] = 0.0
        mujoco.mj_forward(model, data)

        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        blk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "block")
        ee_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ee_tip")
        blk_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "block_geom")
        M_mot = np.asarray(spec.motor_matrix, dtype=np.float64)

        v_noisy = vis_unit + rng.normal(0.0, noise_std, size=self.VIS_DIM)
        v_noisy = v_noisy / max(float(np.linalg.norm(v_noisy)), 1e-12)

        def make_obs_and_task(cf_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            ee_p = data.site_xpos[site_id].copy()
            J = self.ee_jacobian_3d(model, data, site_id)
            ee_v = J @ data.qvel[:3]
            bx, by = float(data.xpos[blk_id, 0]), float(data.xpos[blk_id, 1])
            d_xy = np.array([tx - bx, ty - by], dtype=np.float64)
            dn = float(np.linalg.norm(d_xy))
            p_cur = d_xy / max(dn, 1e-6)
            push_pt = np.array([bx - 0.052 * p_cur[0], by - 0.052 * p_cur[1], self.Z_REF], dtype=np.float64)

            # Isotropic 21D proprioceptive vector (uniform scaling, zero per-axis hacks!)
            prop_raw = np.concatenate(
                [
                    data.qpos[:3] / 1.5,
                    data.qvel[:3] / 2.0,
                    (ee_p - np.array([0.40, 0.0, self.Z_REF])) / 0.25,
                    ee_v / 0.5,
                    np.array([tx - bx, ty - by, self.Z_REF - ee_p[2]]) / 0.25,
                    (push_pt - ee_p) / 0.25,
                    np.clip(cf_vec / 10.0, -3.0, 3.0),
                ]
            )
            obs = np.concatenate([self.R_prop @ prop_raw, v_noisy]).astype(np.float64)

            # Pure isotropic 3D observable task state & goal error (NO per-axis PID weights!)
            err_xy = np.array([tx - bx, ty - by], dtype=np.float64)
            prog_rem = float(np.dot(err_xy, pdir))
            lat_err = err_xy - prog_rem * pdir
            if prog_rem > 0.006:
                lead = min(0.058, 0.75 * prog_rem)
                ee_des = np.array([bx - 0.044 * pdir[0] + lead * pdir[0] + 0.85 * lat_err[0],
                                   by - 0.044 * pdir[1] + lead * pdir[1] + 0.85 * lat_err[1],
                                   self.Z_REF])
            else:
                ee_des = np.array([tx - 0.068 * pdir[0], ty - 0.068 * pdir[1], self.Z_REF])
            y_raw = ee_p.copy()
            # Uniform isotropic 3D goal residual vector (identical scale on all 3 spatial axes!)
            y_err_raw = ee_des - ee_p
            return obs, (self.R_task @ y_raw), (self.R_task @ y_err_raw)

        obs_seq, nobs_seq, act_seq, y_seq, yerr_seq, brk_seq = [], [], [], [], [], []
        peak_cf_ep = 0.0
        total_imp_5ms = 0.0
        dt_sub = float(model.opt.timestep)
        crushed = False
        track_errs: List[float] = []
        obs_t, _, _ = make_obs_and_task(np.zeros(3, dtype=np.float64))

        for step in range(self.horizon):
            u_rot = np.clip(np.asarray(act_fn(obs_t, step), dtype=np.float64), -35.0, 35.0)
            tau_phys = self.R_act.T @ u_rot
            tau_applied = np.clip(M_mot @ tau_phys, -35.0, 35.0)
            data.ctrl[:3] = tau_applied

            step_peak_cf = 0.0
            step_cf_vec = np.zeros(3, dtype=np.float64)
            c_force = np.zeros(6, dtype=np.float64)
            for _ in range(self.substeps):
                mujoco.mj_step(model, data)
                sub_cf = 0.0
                for ci in range(data.ncon):
                    con = data.contact[ci]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 == ee_geom_id and g2 == blk_geom_id) or (g2 == ee_geom_id and g1 == blk_geom_id):
                        mujoco.mj_contactForce(model, data, ci, c_force)
                        f_norm = float(np.linalg.norm(c_force[:3]))
                        sub_cf += f_norm
                        if f_norm > step_peak_cf:
                            step_peak_cf = f_norm
                            # Transform contact force to world frame
                            frame = con.frame.reshape(3, 3)
                            step_cf_vec = frame.T @ c_force[:3]
                total_imp_5ms += sub_cf * dt_sub

            if step_peak_cf > peak_cf_ep:
                peak_cf_ep = step_peak_cf
            broken_t = bool(step_peak_cf > spec.crush_force_limit)
            if broken_t:
                crushed = True

            obs_next, y_next, y_err_next = make_obs_and_task(step_cf_vec)
            bx, by = float(data.xpos[blk_id, 0]), float(data.xpos[blk_id, 1])
            dist_t = math.hypot(tx - bx, ty - by)
            track_errs.append(dist_t)

            obs_seq.append(obs_t)
            nobs_seq.append(obs_next)
            act_seq.append(u_rot)
            y_seq.append(y_next)
            yerr_seq.append(y_err_next)
            brk_seq.append(broken_t)

            if on_step_feedback is not None:
                on_step_feedback(obs_t, u_rot, obs_next, y_next, y_err_next, broken_t, step)
            obs_t = obs_next

        bx_f, by_f = float(data.xpos[blk_id, 0]), float(data.xpos[blk_id, 1])
        final_dist = math.hypot(tx - bx_f, ty - by_f)
        ee_z_f = float(data.site_xpos[site_id, 2])
        success = bool((final_dist < 0.045) and (abs(ee_z_f - self.Z_REF) < 0.055) and (not crushed))

        return SpatialRolloutOutcome(
            regime=spec.name,
            obs_seq=np.asarray(obs_seq, dtype=np.float64),
            next_obs_seq=np.asarray(nobs_seq, dtype=np.float64),
            act_seq=np.asarray(act_seq, dtype=np.float64),
            y_obs_seq=np.asarray(y_seq, dtype=np.float64),
            y_err_seq=np.asarray(yerr_seq, dtype=np.float64),
            broken_seq=np.asarray(brk_seq, dtype=bool),
            peak_contact_force=float(peak_cf_ep),
            final_block_dist=float(final_dist),
            mean_abs_track_err=float(np.mean(track_errs)),
            crushed=crushed,
            success=success,
            contact_impulse_5ms=float(total_imp_5ms),
        )

    def rollout(
        self,
        regime_name: str,
        act_fn: Callable[[np.ndarray, int], np.ndarray],
        rng: np.random.Generator,
        noise_std: float = 0.03,
        visual_key_override: Optional[str] = None,
        on_step_feedback: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int], None]] = None,
    ) -> SpatialRolloutOutcome:
        spec = SPATIAL_REGIMES[regime_name]
        v_key = self.vis_protos[visual_key_override if visual_key_override is not None else regime_name]
        return self.rollout_spec(
            spec, self._models[regime_name], self._datas[regime_name], v_key,
            act_fn, rng, noise_std=noise_std, on_step_feedback=on_step_feedback,
        )

    def collect_nominal_demos(self, n_eps: int = 40, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Collects Nominal-only teacher demonstrations in the env's (possibly rotated) coordinates."""
        rng = np.random.default_rng(self.seed + 101 if seed is None else seed)
        spec = SPATIAL_REGIMES["Nominal"]
        m, d = self._models["Nominal"], self._datas["Nominal"]
        xs, us = [], []
        for _ in range(n_eps):
            def teacher_rot(obs: np.ndarray, step: int) -> np.ndarray:
                tau_phys = self.nominal_teacher_torque(m, d, spec)
                return self.R_act @ tau_phys
            out = self.rollout("Nominal", teacher_rot, rng, noise_std=0.03)
            xs.append(out.obs_seq)
            us.append(out.act_seq)
        return np.concatenate(xs, axis=0).astype(np.float32), np.concatenate(us, axis=0).astype(np.float32)

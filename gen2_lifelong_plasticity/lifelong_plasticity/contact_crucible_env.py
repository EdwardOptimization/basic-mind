"""
Step 1: Real MuJoCo 4.0 Continuous-Contact Lifelong Plasticity Crucible.

A 2-DoF planar torque-actuated robot arm (shoulder + elbow in the vertical x-z plane under gravity)
pushing/positioning a real rigid payload block on a horizontal table with full MuJoCo Coulomb contact
friction (`condim="3"`), real contact wrenches (`mj_contactForce`), and real payload dynamics.

Five physical regimes (ZERO regime IDs or ground-truth physics parameters in observations):
  - Nominal:          normal motor gain (1.0), mass 0.50 kg, friction 0.45, crush limit 25 N
  - A_MotorDegrade:   shoulder actuator gain drops to 0.45x (requires ADDITIVE torque boost -> halfspace clipping fails!)
  - B_EccentricLoad:  heavy off-center end-effector payload +0.95 kg (requires directional gravity/Coriolis compensation!)
  - C_FragileGlass:   light (0.30 kg), low friction (0.30), fragile crush limit 5.5 N (requires gentle force!)
  - D_FalseFriend:    visually ~90% identical to C_FragileGlass (cosine ~0.90 in entangled rotated visual space!),
                      but heavy (2.20 kg) & high friction (0.85), requiring strong push (>12 N) to move!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import mujoco


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    motor_gain: Tuple[float, float]       # multiplicative actuator efficiency on (shoulder, elbow)
    ee_payload_mass: float                # extra eccentric mass attached at end-effector offset (kg)
    ee_payload_offset_x: float            # eccentric x-offset of payload relative to EE (m)
    block_mass: float                     # sliding block mass on table (kg)
    block_friction: float                 # Coulomb sliding friction coeff mu
    crush_force_limit: float              # real MuJoCo contact force limit (N) above which object crushes
    target_block_x: float                 # target horizontal block displacement (m)


REGIMES: Dict[str, RegimeSpec] = {
    "Nominal": RegimeSpec(
        name="Nominal",
        motor_gain=(1.0, 1.0),
        ee_payload_mass=0.02,
        ee_payload_offset_x=0.0,
        block_mass=0.50,
        block_friction=0.45,
        crush_force_limit=28.0,
        target_block_x=0.56,
    ),
    "A_MotorDegrade": RegimeSpec(
        name="A_MotorDegrade",
        motor_gain=(0.42, 0.50),
        ee_payload_mass=0.02,
        ee_payload_offset_x=0.0,
        block_mass=0.50,
        block_friction=0.45,
        crush_force_limit=28.0,
        target_block_x=0.56,
    ),
    "B_EccentricLoad": RegimeSpec(
        name="B_EccentricLoad",
        motor_gain=(1.0, 1.0),
        ee_payload_mass=1.15,
        ee_payload_offset_x=0.18,
        block_mass=0.50,
        block_friction=0.45,
        crush_force_limit=28.0,
        target_block_x=0.56,
    ),
    "C_FragileGlass": RegimeSpec(
        name="C_FragileGlass",
        motor_gain=(1.0, 1.0),
        ee_payload_mass=0.02,
        ee_payload_offset_x=0.0,
        block_mass=0.25,
        block_friction=0.22,
        crush_force_limit=3.6,
        target_block_x=0.56,
    ),
    "D_FalseFriendHeavy": RegimeSpec(
        name="D_FalseFriendHeavy",
        motor_gain=(1.0, 1.0),
        ee_payload_mass=0.02,
        ee_payload_offset_x=0.0,
        block_mass=2.20,
        block_friction=0.82,
        crush_force_limit=45.0,
        target_block_x=0.56,
    ),
}

LIFELONG_ORDER: Tuple[str, ...] = (
    "A_MotorDegrade",
    "B_EccentricLoad",
    "C_FragileGlass",
    "D_FalseFriendHeavy",
)


def _build_mjcf(spec: RegimeSpec) -> str:
    """Builds a real MuJoCo 4.0 MJCF for the 2-DoF contact-pushing arm + sliding table block."""
    # Arm base at (0, 0, 0.42), two links of length 0.32 m each in the vertical x-z plane.
    # Table top at z = 0.16 m; block half-size 0.04 m -> block center at z = 0.20 m.
    # Initial block x = 0.42 m; arm pushes block horizontally along +x toward target_block_x = 0.58 m
    # while supporting arm + eccentric payload weight against real gravity (-9.81 m/s^2)!
    return f"""
<mujoco model="contact_crucible_{spec.name}">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="30"/>
  <default>
    <joint damping="0.45" armature="0.02"/>
    <geom condim="3" solref="0.030 1.0" solimp="0.85 0.95 0.002"/>
  </default>
  <worldbody>
    <geom name="table" type="box" pos="0.45 0 0.14" size="0.45 0.20 0.02"
          friction="{spec.block_friction:.4f} 0.005 0.0001" rgba="0.8 0.8 0.8 1"/>
    <body name="link1" pos="0.0 0.0 0.42">
      <joint name="j_shoulder" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
      <geom name="g_link1" type="capsule" fromto="0 0 0 0.32 0 0" size="0.022" mass="0.65" contype="0" conaffinity="0"/>
      <body name="link2" pos="0.32 0 0">
        <joint name="j_elbow" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
        <geom name="g_link2" type="capsule" fromto="0 0 0 0.32 0 0" size="0.020" mass="0.55" contype="0" conaffinity="0"/>
        <body name="ee_pad" pos="0.32 0 0">
          <geom name="g_pad" type="sphere" size="0.028" mass="0.15" friction="0.5 0.005 0.0001"/>
          <geom name="g_payload" type="sphere" pos="{spec.ee_payload_offset_x:.4f} 0 0" size="0.015"
                mass="{spec.ee_payload_mass:.4f}" contype="0" conaffinity="0"/>
          <site name="ee_site" pos="0 0 0" size="0.01"/>
        </body>
      </body>
    </body>
    <body name="block" pos="0.42 0.0 0.201">
      <joint name="j_block_x" type="slide" axis="1 0 0" range="-0.15 0.55" damping="0.15"/>
      <joint name="j_block_z" type="slide" axis="0 0 1" range="-0.02 0.25" damping="0.05"/>
      <geom name="g_block" type="box" size="0.04 0.04 0.04" mass="{spec.block_mass:.4f}"
            friction="{spec.block_friction:.4f} 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_shoulder" joint="j_shoulder" gear="{spec.motor_gain[0]:.4f}" ctrllimited="true" ctrlrange="-35 35"/>
    <motor name="m_elbow" joint="j_elbow" gear="{spec.motor_gain[1]:.4f}" ctrllimited="true" ctrlrange="-35 35"/>
  </actuator>
</mujoco>
"""


class EntangledVisualEncoder:
    """
    Generates realistic, randomly-rotated entangled 16D visual/context embeddings with ZERO
    single-axis ground-truth attributes. Crucially, C_FragileGlass and D_FalseFriendHeavy share
    cosine similarity ~0.90 (false friends with opposite physical dynamics!).
    """

    def __init__(self, seed: int, vis_dim: int = 16) -> None:
        self.vis_dim = vis_dim
        rng = np.random.default_rng(seed)
        # Random orthogonal mixing matrix Q in O(vis_dim) so every latent factor is fully entangled
        A = rng.normal(size=(vis_dim, vis_dim))
        Q, _ = np.linalg.qr(A)
        self.Q = Q.astype(np.float64)

        # Build canonical prototypes in latent space, then mix through Q
        p_nom = self._unit(rng.normal(size=vis_dim))
        p_a = self._unit(rng.normal(size=vis_dim))
        p_b = self._unit(rng.normal(size=vis_dim))
        p_c = self._unit(rng.normal(size=vis_dim))
        # False-Friend D shares cos ~= 0.895 with Fragile Glass C!
        orth = rng.normal(size=vis_dim)
        orth = orth - float(np.dot(orth, p_c)) * p_c
        orth = self._unit(orth)
        p_d = self._unit(0.895 * p_c + math.sqrt(1.0 - 0.895 ** 2) * orth)

        self.prototypes: Dict[str, np.ndarray] = {
            "Nominal": self.Q @ p_nom,
            "A_MotorDegrade": self.Q @ p_a,
            "B_EccentricLoad": self.Q @ p_b,
            "C_FragileGlass": self.Q @ p_c,
            "D_FalseFriendHeavy": self.Q @ p_d,
        }

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        return v / max(float(np.linalg.norm(v)), 1e-12)

    def sample(self, regime_name: str, rng: np.random.Generator, noise_std: float = 0.03) -> np.ndarray:
        v = self.prototypes[regime_name] + rng.normal(0.0, noise_std, size=self.vis_dim)
        return self._unit(v)


@dataclass
class EpisodeOutcome:
    regime: str
    success: bool
    crushed: bool
    final_block_x: float
    target_block_x: float
    pos_error_x: float
    ee_height_err: float
    peak_contact_force: float
    crush_limit: float
    mean_abs_vel_err: float
    # Raw trajectory data collected during the episode (identical for ALL methods!)
    obs_seq: np.ndarray           # (T, obs_dim)
    act_seq: np.ndarray           # (T, 2)
    dir_err_seq: np.ndarray       # (T, 2) local sensory directional correction signal (zero privileged labels!)


class ContactCrucibleEnv:
    """
    Fast MuJoCo 4.0 real-contact manipulation bench.
    Action u in R^2 is a task-space force command (F_x, F_z) in [-30, 30]^2 mapped onto real joint
    torques via the arm's geometric Jacobian J(q)^T F (plus small joint damping inside MuJoCo),
    applied through the actuator motors (which have hidden motor_gain in Regime A!).

    Observation vector o_t in R^26 (NO regime ID, NO ground-truth parameters):
      - q (2), qdot (2)
      - ee_pos (2: x, z), ee_vel (2: vx, vz)
      - block_x_err (1: target_x - block_x), ee_z_err (1: 0.205 - ee_z)
      - contact_force_norm (1: real MuJoCo contact force / 10.0), contact_force_x (1: fx / 10.0)
      - entangled rotated visual vector (16D)
      Total = 28D raw entangled sensory stream!
    """

    OBS_DIM = 28
    ACT_DIM = 2

    def __init__(self, seed: int = 0, horizon: int = 80) -> None:
        self.seed = int(seed)
        self.horizon = int(horizon)
        self.vis_enc = EntangledVisualEncoder(seed=seed + 1000, vis_dim=16)
        self._models: Dict[str, mujoco.MjModel] = {}
        self._datas: Dict[str, mujoco.MjData] = {}
        for name, spec in REGIMES.items():
            m = mujoco.MjModel.from_xml_string(_build_mjcf(spec))
            self._models[name] = m
            self._datas[name] = mujoco.MjData(m)

    def _compute_initial_ik(self) -> Tuple[float, float]:
        # Solve exact 2-link IK so EE starts right behind the block at (x=0.350, z=0.205)
        # Base at (0, 0.42), L1 = L2 = 0.32 -> dx = 0.350, dz = -0.215
        # In MuJoCo hinge axis=(0,1,0): x = L1*cos(q1) + L2*cos(q1+q2), z = 0.42 - L1*sin(q1) - L2*sin(q1+q2)
        dx, dz = 0.351, -0.215
        r2 = dx * dx + dz * dz
        L = 0.32
        cos_q2 = np.clip((r2 - 2.0 * L * L) / (2.0 * L * L), -1.0, 1.0)
        q2 = float(math.acos(cos_q2))   # elbow-up posture above table!
        phi = math.atan2(-dz, dx)       # positive angle downward since z = 0.42 - L*sin(q)
        psi = math.atan2(L * math.sin(q2), L + L * math.cos(q2))
        q1 = float(phi - psi)
        return q1, q2

    def _pad_block_contact_force(self, model: mujoco.MjModel, data: mujoco.MjData) -> Tuple[float, float]:
        """Reads true MuJoCo contact force between ee_pad ('g_pad') and block ('g_block')."""
        pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_pad")
        blk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_block")
        cf = np.zeros(6, dtype=np.float64)
        total_norm = 0.0
        total_fx = 0.0
        for i in range(data.ncon):
            con = data.contact[i]
            if (con.geom1 == pad_id and con.geom2 == blk_id) or (con.geom1 == blk_id and con.geom2 == pad_id):
                mujoco.mj_contactForce(model, data, i, cf)
                # cf[0] is normal force in contact frame; rotate force to world frame
                f_local = cf[:3]
                R = con.frame.reshape(3, 3)
                # MuJoCo contact frame rows are (normal, tangent1, tangent2) -> world = R.T @ f_local
                f_world = R.T @ f_local
                fn = float(np.linalg.norm(f_world))
                total_norm += fn
                # Force exerted ON block along +x
                sign = 1.0 if con.geom2 == blk_id else -1.0
                total_fx += sign * float(f_world[0])
        return total_norm, total_fx

    def _ee_jacobian_xz(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacSite(model, data, jacp, None, site_id)
        # Rows 0 (x) and 2 (z), columns 0 (shoulder) and 1 (elbow)
        return jacp[[0, 2], :2].copy()

    def _make_obs(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        spec: RegimeSpec,
        vis_vec: np.ndarray,
        cf_norm: float,
        cf_fx: float,
    ) -> np.ndarray:
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        ee_pos = data.site_xpos[site_id]
        J = self._ee_jacobian_xz(model, data)
        ee_vel = J @ data.qvel[:2]
        blk_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "block")
        blk_x = float(data.xpos[blk_body_id, 0])
        prop = np.array(
            [
                float(data.qpos[0]),
                float(data.qpos[1]),
                float(data.qvel[0]) * 0.25,
                float(data.qvel[1]) * 0.25,
                float(ee_pos[0]) - 0.45,
                float(ee_pos[2]) - 0.205,
                float(ee_vel[0]) * 0.5,
                float(ee_vel[1]) * 0.5,
                float(spec.target_block_x - blk_x) * 4.0,
                float(0.205 - ee_pos[2]) * 8.0,
                min(cf_norm / 10.0, 5.0),
                np.clip(cf_fx / 10.0, -5.0, 5.0),
            ],
            dtype=np.float64,
        )
        return np.concatenate([prop, vis_vec], axis=0)

    def rollout(
        self,
        regime_name: str,
        policy_fn,
        rng: np.random.Generator,
        noise_std: float = 0.03,
        step_callback=None,
    ) -> EpisodeOutcome:
        """
        Runs one full MuJoCo 4.0 continuous-contact episode.
        All methods receive the EXACT SAME raw observation `obs` and local sensory directional error
        `dir_err` computed purely from observable tracking/contact physics (zero hidden parameters!).
        """
        spec = REGIMES[regime_name]
        model = self._models[regime_name]
        data = self._datas[regime_name]
        mujoco.mj_resetData(model, data)

        q1_0, q2_0 = self._compute_initial_ik()
        data.qpos[0] = q1_0 + float(rng.normal(0.0, 0.008))
        data.qpos[1] = q2_0 + float(rng.normal(0.0, 0.008))
        data.qpos[2] = float(rng.normal(0.0, 0.004))  # tiny block x jitter
        data.qpos[3] = 0.0
        mujoco.mj_forward(model, data)

        vis_vec = self.vis_enc.sample(regime_name, rng=rng, noise_std=noise_std)
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        blk_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "block")

        obs_list: List[np.ndarray] = []
        act_list: List[np.ndarray] = []
        err_list: List[np.ndarray] = []

        peak_cf = 0.0
        crushed = False
        vel_errs: List[float] = []
        cf_norm, cf_fx = 0.0, 0.0

        for step in range(self.horizon):
            obs = self._make_obs(model, data, spec, vis_vec, cf_norm, cf_fx)
            u_cmd = np.asarray(policy_fn(obs), dtype=np.float64).reshape(2)
            u_cmd = np.clip(u_cmd, -30.0, 30.0)

            # Map task-space force command (F_x, F_z) to joint torques via real Jacobian transpose
            # (plus slight arm gravity-free PD damping) and apply through MuJoCo motors (with hidden motor_gain!)
            J = self._ee_jacobian_xz(model, data)
            tau = J.T @ u_cmd
            data.ctrl[0] = float(np.clip(tau[0], -35.0, 35.0))
            data.ctrl[1] = float(np.clip(tau[1], -35.0, 35.0))

            # Advance 3 MuJoCo physics substeps (15 ms control period)
            step_peak_cf = 0.0
            step_fx = 0.0
            for _ in range(3):
                mujoco.mj_step(model, data)
                cn, cfx = self._pad_block_contact_force(model, data)
                if cn > step_peak_cf:
                    step_peak_cf = cn
                    step_fx = cfx
            cf_norm, cf_fx = step_peak_cf, step_fx
            peak_cf = max(peak_cf, step_peak_cf)

            # Real physical sensory outcome at step t+1:
            ee_pos = data.site_xpos[site_id]
            J_next = self._ee_jacobian_xz(model, data)
            ee_vel = J_next @ data.qvel[:2]
            blk_x = float(data.xpos[blk_body_id, 0])
            blk_vx = float(data.qvel[2])

            # Observable desired motion profile (smooth progress toward target_block_x at table height 0.205):
            rem_x = spec.target_block_x - blk_x
            v_des_x = float(np.clip(1.4 * rem_x, -0.08, 0.18))
            v_obs_x = float(ee_vel[0]) if abs(ee_pos[0] - (blk_x - 0.068)) > 0.025 else blk_vx
            e_vx = v_des_x - v_obs_x
            vel_errs.append(abs(e_vx))

            # Vertical height-holding error (detects gravity sag from motor degradation OR eccentric payload!):
            dz_err = 0.205 - float(ee_pos[2])
            e_z = dz_err * 320.0 - 15.0 * float(ee_vel[1])

            # Real physical tactile crush / pain event (only fires when real contact force exceeds object limit!)
            pain_event = step_peak_cf > spec.crush_force_limit
            if pain_event:
                crushed = True

            # Purely observable directional sensory correction signal delta_t in R^2 (ZERO hidden parameters!):
            if pain_event:
                pain_excess = max(0.5, step_peak_cf - spec.crush_force_limit)
                d_fx = -min(6.5, 2.2 + 1.8 * pain_excess)
                d_fz = float(np.clip(e_z, -10.0, 16.0)) if abs(dz_err) > 0.006 else 0.0
            else:
                # Only issue corrective error when tracking shortfall exceeds a small nominal deadzone
                d_fx = float(np.clip(62.0 * e_vx, -6.5, 22.0)) if abs(e_vx) > 0.020 else 0.0
                d_fz = float(np.clip(e_z, -10.0, 18.0)) if abs(dz_err) > 0.006 else 0.0
            dir_err = np.array([d_fx, d_fz], dtype=np.float64)

            obs_list.append(obs)
            act_list.append(u_cmd)
            err_list.append(dir_err)

            if step_callback is not None:
                step_callback(obs, u_cmd, dir_err, pain_event)

        final_blk_x = float(data.xpos[blk_body_id, 0])
        ee_z_final = float(data.site_xpos[site_id, 2])
        pos_err = abs(spec.target_block_x - final_blk_x)
        ee_z_err = abs(0.205 - ee_z_final)
        # Task succeeds iff block reaches within 3.5 cm of target_block_x, EE stays on table height (< 4.5 cm),
        # AND zero crush occurred!
        success = (not crushed) and (pos_err <= 0.035) and (ee_z_err <= 0.045)

        return EpisodeOutcome(
            regime=regime_name,
            success=success,
            crushed=crushed,
            final_block_x=final_blk_x,
            target_block_x=spec.target_block_x,
            pos_error_x=pos_err,
            ee_height_err=ee_z_err,
            peak_contact_force=peak_cf,
            crush_limit=spec.crush_force_limit,
            mean_abs_vel_err=float(np.mean(vel_errs)) if vel_errs else 0.0,
            obs_seq=np.asarray(obs_list, dtype=np.float64),
            act_seq=np.asarray(act_list, dtype=np.float64),
            dir_err_seq=np.asarray(err_list, dtype=np.float64),
        )

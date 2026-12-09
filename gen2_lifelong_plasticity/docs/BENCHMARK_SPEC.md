# Benchmark Specification & Anti-Crutch Contracts

## 1. Environments

### 1.1 2-DoF Planar Contact Crucible (`contact_crucible_env.py`)
- 2-DoF planar MuJoCo arm pushing a block across 5 sequential regimes: `Nominal`, `A_MotorDegrade`, `B_EccentricLoad`, `C_FragileGlass`, `D_FalseFriendHeavy`.
- Evaluates 3-shot online plasticity, all-regime retention, forgetting, and fragile crush rate.

### 1.2 3-DoF Spatial Coupled Contact Crucible (`coupled_spatial_crucible_env.py`)
- 3-DoF spatial MuJoCo arm (21D proprioceptive observation + 16D unit-norm visual vector, 3D torque action, `dt_ctrl = 15 ms` = 3 × `5 ms` physics substeps).
- Default `init_clearance = 0.072 m` is preserved for backward compatibility with Prototypes 5–7; Prototypes 8–9 explicitly pass `init_clearance = 0.088 m` (above the `0.07750 m` nominal sphere-box diagonal contact distance) to eliminate zero-torque spawn contact spikes.
- `SpatialRolloutOutcome.contact_impulse_5ms` integrates tip–block contact force magnitude over every `5 ms` physics substep (`sum(sub_cf * model.opt.timestep)`).

## 2. Evaluation Panels (Prototype 9, 5 Held-Out Seeds `8100..8104`)

1. **Panel 1 — 10-Stage Non-Stationary Lifelong Stream (`H=90` & `H=60`)**:
   - 10 sequential stages (`S0_Nominal` → `S9_CompLoadRot`, 4 Wake episodes each = 40 Wake episodes across 3 Sleep cycles, `sleep_interval_eps = 16`, final Sleep at end).
   - `assert active_wake_buffer_size() == 0` strictly enforced after Sleep.
2. **Panel 2 — Familiar Fragile Contact Loading**:
   - Measures `S3_FragGlass1` & `S7_FragGlass2` success, crush rate, peak contact force (`N`), and true `5 ms` physical impulse (`N·s`) vs `Proto9_InEpOnly`.
3. **Panel 3 — Haar-Random Orthogonal Rotation Equivariance (`P3A` & `P3B`)**:
   - Samples random orthogonal matrices $(R_{\text{prop}}, R_{\text{act}}, R_{\text{task}})$ per seed (`rotation_seed = seed + 7777`).
   - `P3A` tests exact algebraic conjugation of consolidated controllers; `P3B` retrains all nominal modules and re-runs Wake-Sleep from scratch in the rotated coordinate basis.
4. **Panel 4 — Zero-Shot OOF-120 & Unseen Fragile-40**:
   - 24 OOF coupled worlds/seed (`oof_load`, `oof_rot`, `oof_compound`, `oof_heavy` × 6 each = 120 worlds) with fresh random visual vectors; logs cortical false-trigger rate (`oof_fam_trig_rate`) and minimum autoencoder reconstruction error (`oof_recon_err_min`).
   - 8 unseen fragile worlds/seed (`40` worlds total) with novel random crush thresholds and fresh random visual vectors.
5. **Panel 5 — Identical-Prototype Visual Disguise (`E→D`)**:
   - Evaluates heavy high-friction block (`E_FalseFriendHeavy`) paired with exact fragile glass visual prototype (`D_FragileGlass`, `cos = 1.0`, 8 eps/seed = 40 eps) after Sleep consolidation.

## 3. Four AST-Enforced Anti-Crutch Contracts (Bans 1–4)

- **Ban 1**: Zero physical-axis/channel indexing on `obs`, `u`, or `y`, and zero reads of environment-supplied `y_err_next` (`del y_err_next`).
- **Ban 2**: Zero `step_idx` branching/gating (`del step_idx`) and zero hardcoded contact-step caps.
- **Ban 3**: Zero hindsight `w_star` search, zero world class labels in ES reward, `load`/`compound` excluded from ES training, and uniform random unit-sphere visuals across all 18 ES training worlds including Nominal.
- **Ban 4**: Zero cached raw visual vectors or Wake trajectory anchors retained at inference after Sleep (`active_wake_buffer_size() == 0`).

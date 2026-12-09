# Technical Report: Dual-Track Embodied Neuromodulation (V2) & Developmental Plasticity (V3)

## 1. Problem Framing & Evolutionary Trajectory

This release consolidates two generations of zero-crutch, online-branch-free embodied contact-adaptation controllers in MuJoCo 4.0:

1. **Track 1 (`embodied_v2/` — V2.3 & V2.6)**: Eliminates privileged 3D object coordinates (`y_next`), `step_idx` clocks, and cached Wake vectors (`Ban 1–5`). Establishes an object-pose-free 60D geometric JEPA (extracting 12D proprioception/cue + 12D tactile + 36D 6×6 depth from V2's 168D observation `[12 prop, 12 tact, 144 RGB-D]`, with zero privileged object pose), an $O(12)$-equivariant Jacobian projection (`p_lat, v_lat, s_lat, e_lat`), a 24-unit branch-free CTRNN neuromodulator (`1,763` params in packaged V2.6; `707` params in historical V2.3 provenance), 4D REM Wake-Sleep consolidation, and the hardware wrist-force safety guard `f_guard`.
2. **Track 2 (`developmental_v3/` — Phase 6A-bis & Phase 6D)**: Closes every residual sensory/telemetry loophole via **Ban 6**:
   - **Ban 6a**: Deletes `prop[10:12]` 2D `task_cue` (`168D -> 166D` pure proprio + tactile + 6×6×4 RGB-D).
   - **Ban 6b**: Deletes boolean `damaged_t` from `on_step_feedback(obs_t, u_cmd, obs_next)`.
   - **Ban 6c**: Replaces geom-name whitelists in `_contact_force_mag` with automatic `geom_bodyid` robot-subtree traversal (`robot_body_subtree(m)`), covering 100% of external collision geoms including peg chamfers, cabinet walls, latches, cups, and bayonet caps.
   - **Ban 6d**: Enforces open-loop function-preserving sleep growth & grafting (`max |u_after - u_before| <= 1e-6`).

---

## 2. Track 1 (`embodied_v2/`): Key Findings

- **V2.3 Hardware Guard & Sleep Stability** (`results/embodied_v2/v23_dexterous_benchmark_results.json`):
  - `FrozenSlowBase`: P1 `44.4%` (`11.1%` dmg), OOD `25.0%`, Disguise `50.0%`.
  - `OnlineAdam_Latent`: P1 `14.8%` (`51.9%` dmg), OOD `0.0%` — gradient updates destabilize contact dynamics.
  - `V23_Embodied_Full`: P1 `72.6%` (**`0.74%` dmg**), OOD `65.0%`, Disguise `100.0%`, `buf_after_sleep == 0`.
- **V2.6 Bilateral Tactile Blind Pegs & Single-Dense-Core Saturation Wall** (`results/embodied_v2/v26_dexterous_benchmark_results.json`):
  - Under archived (non-chamfer) scoring, `V26_Embodied_Full` scored `66.7%` P1 (`10.0%` dmg), solving `86.7%` `Peg+` and `80.0%` `Peg-`, with `P4b` tactile freezing collapsing `Peg-` (`12/15 -> 0/15`, overall `-26.7 pp`).
  - Independent Codex audit discovered that V2.6's geom-name whitelist omitted the four collidable peg chamfers; rescoring the exact same trajectories with chamfers included yields **`54.7%` (82/150) P1 and `24.0%` (36/150) damaged** — directly motivating Track 2's `geom_bodyid` Ban 6c telemetry and modular fast/slow architecture.

---

## 3. Track 2 (`developmental_v3/`): Key Findings

### 3.1 Phase 6A-bis: Strict Iso-Interaction Sleep Growth (`62,421` counted training eps/arm/seed)

Evaluated across 2 disjoint training seeds (`9200, 9300`) × 5 held-out test seeds (`8100..8104`, reusing the Phase 6A clean P2 physical generator and layout seeds paired with identical mechanics against cluttered P2b; `80/80` mechanical parity verified; in addition to the `62,421` counted training episodes per trained arm/seed, growing arms ran `48` separate growth-verification episodes across 24 events and each seed shared `414` setup episodes):

| Arm (`62,421` counted training eps/arm/seed) | P1 Familiar H90 | P1 Damage | P2a Clean OOD | P2b Paired Clutter OOD | Fragile Cup | Heavy Slippery |
|---|---:|---:|---:|---:|---:|---:|
| `FrozenSlowBase` (untrained baseline) | 32.0% | 17.3% | 23.8% | 25.0% | 0.0% | 60.0% |
| `Fixed_Dense_Day0` | 34.0% | 3.3% | 25.6% | 24.4% | 73.3% | 3.3% |
| `Fixed_Infant` (~440p) | 54.0% | 1.0% | 38.8% | 36.9% | **100.0%** | 0.0% |
| `DevGrow_DepthStack` | 42.7% | 3.7% | 28.1% | 25.6% | 83.3% | 0.0% |
| `DevGrow_WidthMitosis` | 53.0% | 2.0% | 35.6% | 36.3% | 83.3% | 30.0% |
| `DevGrow_Hybrid_NoStiff` | 49.7% | 2.7% | 24.4% | 25.6% | 70.0% | 0.0% |
| `DevGrow_Hybrid` | 57.3% | **0.34%** | 38.8% | 36.9% | 96.7% | 0.0% |
| **`Fixed_Expanded_Day0`** | **61.7%** | 2.3% | **50.0%** | **50.0%** | 80.0% | **100.0%** |

**Takeaway**: Modular fast/slow hierarchy (`Fixed_Expanded_Day0` `61.7%`, `DevGrow_Hybrid` `57.3%`) decisively breaks the single-dense-core squeeze wall (`Fixed_Dense_Day0` `34.0%`) while cutting damage from V2.6's chamfer-rescored `24.0%` down to `0.33%–2.3%` (`1/300 = 0.333%`, rounded two-seed summary `0.34%`). All 24 growth events passed Ban 6d (`max |Δu| <= 1.30e-7`). Under a fixed, stationary task distribution, `Fixed_Expanded_Day0` outperformed late-growing `DevGrow_Hybrid` on OOD (`50.0%` vs `38.8%`), while `Fixed_Infant` achieved the highest fragile survival (`30/30 = 100.0%`) and `DevGrow_Hybrid` achieved the lowest overall damage (`1/300 = 0.33%`, fragile `29/30 = 96.7%`).

### 3.2 Phase 6D-2A: Zero-Extra-Probe REM-Distilled Sleep Pruning (`1,832p` Parity)

All 3 arms run **`3,130` real training episodes/arm** (`0` diff, `0` extra physical probe episodes; pruning diagnostics reuse winning-elite waking `phi` traces) and converge to exact **`(3b, 7f, 8s) == 1,832` parameters**:

- **Immediate Post-Prune Wakeup (100 held-out trials, before Stage-3 recovery)**:
  - `Homeostasis_RawPrune`: `58/100 (d12) -> 53/100 (d17)` (`9` flips, **`7` newly damaged**).
  - **`Homeostasis_DistilledPrune`**: **`58/100 (d12) -> 58/100 (d12)`** (`2` flips, **`1` newly damaged**; proxy action shock compressed `0.4547 -> 0.0144` on seed `9600` and `0.2485 -> 0.0097` on seed `9700`; full emitted policy delta including fast weights & damping is `0.051705` on seed `9600` and `0.019010` on seed `9700`).
- **Final COLD After Stage-3 Recovery (260 trials)**:
  - `Fixed_Expanded_Day0`: `143/260 (d43)` (V3 end-of-episode upright cup rescore: `128/260`).
  - `Homeostasis_RawPrune`: **`156/260 (d33)`** (V3 cup rescore: **`129/260`**).
  - `Homeostasis_DistilledPrune`: `146/260 (d37)` (V3 cup rescore: `105/260`).

### 3.3 Phase 6D-2B: Regularized 5-DoF Torque-Wrist Organ Grafting (`2,870` Era-2 eps/arm)

Injects real coaxial `g_roll` (`range="-34 34"` deg, `damping=0.45`, `stiffness=0.25`) + `act_roll` (`gear=4.5`) into all 6 legacy models and bayonet twist-lock vessels (`+8D` native wrist-torque/roll/shear sensor, `+1D` 5th effector, adding `288` bridge weights `1,832 -> 2,120p`, regularized via L2/L1 shrinkage exclusively on grafted weights):

- **Day-1 Real 6-Actuator Wakeup (60 held-out legacy trials)**:
  - **`SleepGraft_Reg`**: **`37/60 (d11)` — `0` outcome flips, `0` new damages** vs `NoGraft_LegacyBody` parent (`37/60 d11`).
  - `NaiveRandomGraft`: `25/60 (d22)` — **`15` outcome flips, `11` new damages**.
  - `Retrain_Scratch_NewBody`: `26/60 (d11)` — `29` outcome flips.
- **Post-Era-2 COLD Evaluation + Causal Organ Ablation (120 trials = 60 Legacy + 60 Bayonet)**:
  - `Retrain_Scratch_NewBody`: `54/120 (d13)` (`28` Legacy + `26` Bayonet).
  - `NoGraft_LegacyBody` (4-DoF): `56/120 (d11)` (`39` Legacy + `17` Bayonet).
  - `NaiveRandomGraft`: `62/120 (d28)` (`28` Legacy + `34` Bayonet).
  - `Graft_ChannelAblated` (same `SleepGraft_Reg` weights, `+8D/+1D` knocked out at test time): `64/120 (d18)` (`33` Legacy + `31` Bayonet).
  - **`SleepGraft_Reg`**: **`73/120 (60.8%, d16)`** (`36` Legacy + **`37` Bayonet, `d2`**) — **`+17` vs Legacy, `+19` vs Scratch, `+11` & `-12` dmg vs Naive, and `+9` positive causal organ gain vs `Graft_ChannelAblated`**.

### 3.4 Phase 6D-1: Template-Free Multi-Step Autoregressive WM + `0.0 N` Empty-Hand Shadow

A 64-unit GRU world model (`31,627` params, pretrained on disjoint seed `9600` using family-specific maneuver trajectories, `final_rollout_mse = 0.0293`) plans 9D two-phase splines via **template-free CEM** (`160` uniform-random initial proposals followed by 5 generations of `160` elite-fitted clipped-Gaussian draws; `0` hand-authored templates, `0` outcome booleans in `rehearse()`), optionally filtered by **`0.0 N` zero-collision** empty-hand MuJoCo shadow rollouts (`216,810` substeps, `0` contacts):

- `WakeSleep_Naive`: `0/80 (d32)`.
- `OneStep_Linear_Abl` (identical `F_psi`, identical progress formula, `autoregressive=False`): `6/80 (d41)`.
- `MultiStep_WM_MentalOnly`: `12/80 (d31)` — **`11–5` paired wins & `-10` net damage vs `OneStep_Linear_Abl`**, solving `1/20` BlindInterlocks (`0/20` ChamferPegs, `9/20` DelicateVessels, `2/20` HighInertia).
- **`MultiStep_WM_Plus_Shadow`**: **`16/80 (d19)`** — **lowest damage of all 5 arms**, **`6–2` paired wins & `-12` net damage vs `MentalOnly`**, **`15–5` paired wins & `-22` net damage vs `OneStep`**, `44/48 (91.7%)` 3-reset persistence, solving `1/20` BlindInterlocks (matching `MentalOnly` `1/20`, vs `0/20` for `WakeSleep_Naive`, `OneStep_Linear_Abl`, and `Codex_Fixed2Rule_Control`), `0/20` ChamferPegs, `13/20` DelicateVessels, and `2/20` HighInertia.
- `Codex_Fixed2Rule_Control` (privileged `att1_damaged`/`att1_success` 2-line heuristic): `19/80 (d24)` (`18/20` DelicateVessels, `0/20` BlindInterlocks, `1/20` HighInertia).

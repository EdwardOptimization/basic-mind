# Honest Scope, Scientific Boundaries, and Non-Claims Ledger

Every major milestone in this repository underwent adversarial, read-only audits by an independent agent (`codex/gpt-6.2-astra`) checking bit-exact replay, physics telemetry, RNG isolation, and causal attribution. Rather than smoothing over limitations, this ledger summarizes the **key scientific boundaries and non-claims** established across those audits (explicitly distinguishing archived JSON metrics from independent post-hoc audit rescores).

---

## 1. Track 1 (`embodied_v2/` — V2.6) Non-Claims

1. **V2.6 Chamfer Contact Omission (Fixed in Track 2 Ban 6c)**:
   - V2.6's `_contact_force_mag` filtered contacts using a geom-name whitelist that excluded the four collidable peg chamfers (`chamfer_*`).
   - Re-evaluating the exact archived V2.6 trajectories with chamfer contacts included (historical Codex replay, not stored as per-trial chamfer forces inside `v26_dexterous_benchmark_results.json`; plotted as a hardcoded `54.7%` dashed reference line in Figure 1) exposes **21 missed damaged episodes** (including 18/40 archived peg successes), lowering `V26_Embodied_Full` from archived `66.7% (10.0% dmg)` to **`54.7% (82/150)` P1 and `24.0% (36/150)` damaged**.
   - **Fix in Track 2**: `v3_arena_env.py`, `v3_phase6d_env.py`, and `v3_phase6d2_env_ops.py` all use automatic `geom_bodyid` robot-subtree traversal (`robot_body_subtree(m)`) with zero geom-name whitelists, verified to `<= 7.11e-15 N` against independent contact reconstruction.
2. **Track 1 Retains `2D task_cue` & `damaged_t` Feedback**:
   - Track 1 (`embodied_v2/`) is archived intentionally as the historical pre-Ban-6 baseline (`168D` obs with `prop[10:12]` `task_cue` and boolean `damaged_t` callback). Claims of zero-cue / zero-boolean self-perception apply strictly to **Track 2 (`developmental_v3/`)**.

---

## 2. Track 2 (`developmental_v3/` — Phase 6A-bis) Non-Claims

1. **Fixed Stationary Task Space vs Developmental Growth (`Fixed_Expanded_Day0` Advantage & Training Caveats)**:
   - Under Phase 6A-bis's `62,421` counted training episodes per trained arm/seed (`873,894` total across 2 seeds × 7 trained arms; plus `48` separate growth-verification episodes across 24 growth events and `414` shared setup episodes per training seed), evaluated on held-out ES test seeds `8100..8104` (which reuse the Phase 6A clean P2 physical world generator and layout seeds, paired against identical-physics cluttered worlds), `Fixed_Expanded_Day0` (`61.7%` P1, `50.0%` Clean/Clutter OOD, `2.3%` dmg) outperformed late-growing `DevGrow_Hybrid` (`57.3%` P1, `38.8%/36.9%` OOD, `0.33%` dmg [`1/300`]). Also note that the historical 6A-bis ES trainer explicitly weighted fragile-world indices (`0.30` weight / double-counted fragile successes in elite ranking) and test-time evaluation ran wake/sleep on familiar mechanics.
   - **What IS supported**: Modular fast/slow hierarchy (`Fixed_Expanded_Day0` & `DevGrow_Hybrid`) decisively breaks the single-dense-core squeeze wall (`Fixed_Dense_Day0` `34.0%` P1, `25.6%/24.4%` OOD), and developmental growth achieves the lowest damage (`0.34%`) with verified `<= 1.30e-7` open-loop growth continuity.
   - **What is NOT claimed**: We do **not** claim that starting small beats Day-0 modular initialization on a fixed stationary task space when both receive identical final capacity and full-horizon interaction budgets.
2. **Closed-Loop vs Open-Loop Zero-Shock Growth**:
   - Ban 6d `<= 1e-6` guarantees **open-loop** function preservation on matched observation sequences. Over 90 ticks of **closed-loop** chaotic contact rollouts, tiny `10^-9` floating-point differences can amplify into diverging trajectories (`26/60` trials in 6A-bis reached `> 1e-6` action divergence, max `0.263`, with `0` outcome flips).

---

## 3. Track 2 (`developmental_v3/phase6d/` — Phase 6D-2A Pruning) Non-Claims

1. **Proxy Action Shock (`<= 0.02`) vs Full Production Policy Emitted Delta (`0.0517` on Seed 9600)**:
   - `ward_merge_and_apoptosis_zero_probe` measures open-loop action delta using the neuromodulator proxy `tanh(alpha * u_base + du_recomp)`, which dropped from `0.4547 -> 0.0144` (seed `9600`) and `0.2485 -> 0.0097` (seed `9700`).
   - Independent Codex evaluation of the **full production policy** (including fast weights `W_fast @ h` and velocity damping `-beta_damp * v_prop` on the exact same winning trajectories) measured max emitted-action delta **`0.051705`** on seed `9600` (exceeding `0.02`) and **`0.019010`** on seed `9700` (passing `<= 0.02`); on held-out test-seed parent histories, emitted maxima reached `0.292899 / 0.163014`.
2. **Immediate Wakeup Protection vs Post-Recovery Outcome & V3 Cup Endpoint**:
   - **Confirmed**: Offline REM distillation strongly protected **immediate post-prune wakeup** (`58/100 -> 58/100`, `2` flips / `1` new damage) vs `RawPrune` (`58/100 -> 53/100`, `9` flips / `7` new damages) with `0` extra physical probe episodes.
   - **Non-Claim**: After Stage-3 ES recovery training, `Homeostasis_RawPrune` (`156/260 d33`) outperformed `Homeostasis_DistilledPrune` (`146/260 d37`, `4–14` paired wins/losses for Distilled vs Raw; we report the measured `4–14` outcome gap without claiming direct Hessian/basin-width measurements).
   - **Cup-Endpoint Nuance (Independent Post-Hoc Rescore)**: `CountedPhase6D2Env` credits cup lift via peak height (`max_cup_z >= 0.115`) rather than V3's stricter end-of-episode upright cup check (archived 6D-2 JSONs do not store final uprightness). Re-scoring the replayed 6D-2 trajectories under the stricter V3 end-of-episode cup rule removes **`83` cup credits across 6D-2A (`780` rows)** and **`108` credits across 6D-2A + 6D-2B legacy (`1,080` rows)**, yielding `RawPrune 129`, `Fixed_Expanded 128`, `DistilledPrune 105` on 6D-2A.

---

## 4. Track 2 (`developmental_v3/phase6d/` — Phase 6D-2B Organ Grafting) Non-Claims

1. **Causal Benefit Confirmed; Strict 0% Physical Necessity Not Claimed**:
   - `SleepGraft_Reg` achieved `0` Day-1 outcome/damage flips on all 6 real 6-actuator legacy models (vs `NaiveRandomGraft` `15` flips / `11` new damages) and **`73/120 (d16)`** Post-Era-2 COLD (`+17` vs `NoGraft_LegacyBody`, `+19` vs `Retrain_Scratch`, `+11` & `-12` dmg vs `NaiveRandomGraft`, and **`+9`** over test-time `Graft_ChannelAblated`).
   - However, because the bayonet cap rotates on a passive hinge without a keyed axial interlock, wristless `NoGraft_LegacyBody` still rotated `17/60` bayonet trials via off-axis finger-pad pushing. Thus we claim **substantial positive causal organ net gain**, not absolute `0%` physical unsolvability without the wrist.
2. **Runtime Actuator Guard & Lazy Pre-Init CUDA Seed**:
   - `CountedPhase6D2Env` guards `m.nu >= 6` (not strict `== 6`); all 6 compiled legacy models were independently verified to contain exactly `6` actuators (`g_roll` + `act_roll`).
   - While initialized CPU & CUDA RNG states are bit-preserved across all Phase 6D calls, calling the inherited `train_v3_nominal_latent_stack` *before* CUDA is initialized can overwrite a pre-queued uninitialized CUDA seed.

---

## 5. Track 2 (`developmental_v3/phase6d/` — Phase 6D-1 World Model & Shadow) Non-Claims

1. **Template-Free Open-Loop Spline Ceiling & Pretraining Overlap**:
   - Removing all 18 hand-authored starting maneuvers (using `160` uniform-random initial proposals + 5 generations of `160` elite-fitted clipped-Gaussian draws) verified genuine causal gains for multi-step recurrence (`MentalOnly 12/80` vs `OneStep 6/80`, `11–5` paired) and `0.0 N` empty-hand shadow practice (`Shadow 16/80 d19` vs `MentalOnly 12/80 d31`, `6–2` paired, `-12` damage, lowest damage of all 5 arms). Note that `pretrain_multistep_world_model` reads `spec.task_family` to generate family-specific exploratory pretraining rollouts, and `30/80` held-out test rows reuse one of 6 pretraining physical world specifications under fresh reset seeds.
   - **Non-Claims**:
     - Template-free `MultiStep_WM_Plus_Shadow` (`16/80`) still trailed privileged-label `Codex_Fixed2Rule_Control` (`19/80`) on total successes (driven by `Fixed2Rule`'s direct access to `att1_damaged` on `DelicateVessels`: `18/20` vs `13/20`).
     - `Shadow` tied `MentalOnly` at `2/20` on `HighInertiaNearLimit` successes (net shadow gains came from `DelicateVessels` and `ChamferPegs` damage reduction), and the harness supplies the shadow simulator's body rig (`body_mode`, `high_inertia`).
     - Open-loop 2-phase spline planning hit an empirical panel ceiling on random-reset `BlindInterlocks` (`1/20`) and `ChamferPegs` (`0/20`) — motivating our next-generation V4 design hypothesis of moving from open-loop action-spline search to **closed-loop policy dreaming** inside the latent world model (a forward-looking proposal not yet tested by a V4 intervention here).

# `gen4_developmental_embodied_brain`: Native Embodied Brain V4 (`Phase 7C-bis → 7D-4` + `Phase 8A` Fresh `264`-World Causal Finale) — Three Bidirectional `A ↔ B` Meta-Genome Reforge Cycles Lifting Unmodified 3D MuJoCo 100-World Blind Performance from `2/100 → 77/100` (`26 → 5` Breakages, `3,389×` `32-Byte` `G3D` Genomic Bottleneck) & Zero-Retraining `2×2` Acquisition × Exploitation Dissection

> **Generation 4 / Route B 3D MuJoCo 4.0 Convergence Milestone ([North Star 2.0 §6.1–6.2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: Across five generations evaluated on the **`0`-byte-modified `Phase 7C-bis` 100-world 3D MuJoCo 4.0 blind exam** (`seeds 8100..8104`: `30 Suite A` disguised-mass/fragile picks + `30 Suite B` visually occluded 3-stage cup-clear/hidden-pad/drawer worlds + `40 Suite C` randomized blind-chamfer peg & hidden-interlock high/low-inertia drawer worlds, under **`9/9 + 9/9` automated anti-crutch hard gates**, **`3,384` symmetric training episodes per arm**, **`(0, 0, 0, 0)` branch-free AST across all `42` online functions**, **`0.994 ms` 1-thread CPU `p95`**, **`60/60` bit-exact post-growth trajectory preservation**, and **2× independent 16-thread `weights_only=True` replays at `0 / 3,703` digest & `0 / 121,718` float64 leaf differences across `829,080` physical substeps**), transplanting Darwinian-graduated local cellular operators from **`Continuous Meta-Genome c4 → c7 → c9 → c10`** lifts `Full` from **`2 / 100` (`26` breakages) to `77 / 100` (`5` breakages — `12.83×` `Static_VLA 6/100`, $p_{\text{Holm}} = 2.96 \times 10^{-21}$)** and **for the first time defeats every baseline and ablation arm (`G0 74/100`, `PriorOnly 71/100`, `Flat 66/100`, `Unconstrained 61/100`, `OpenLoop 57/100`, `Static_VLA 6/100`)**!

---

## 1. Five-Generation Same-Ruler Progression & Three `A ↔ B` Reforge Cycles

| 3D Phase | Handoff Report | Principle Transplanted from Route A (`Continuous Meta-Genome`) | `Infant` (30) | `Suite A` (30) | `Suite B` (30) | `Drawer Att-2` (20) | `Peg Att-2` (20) | `Suite C Att-2` (40) | **100-World Total** | **Total Breakages** | Principle Blind Spot Exposed for Next `B → A` Reforge |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`7C-bis`** | Baseline Arena | Unprotected stage-2 growth + 5-step coarse pessimistic chunk | `18/0` | `0/16` | `0/4` | `0/0` | `2/6` | `2/6` | **`2 / 100`** | `26` | Catastrophic Stage-2 forgetting (`Suite A -> 0/30`) & coarse 5-step chunk pessimism collapse |
| **`7D-1`** | [`V4_PHASE7D1_HANDOFF.md`](docs/V4_PHASE7D1_HANDOFF.md) | **`v9–c4` (`43/58`)**: Myelinated infant trunk (`60/60` `0`-drift) + sensory-recruited 3-cell zero-residual cortex | `29/0` | `25/1` | `16/4` | `1/0` | `0/8` | `1/8` | **`42 / 100`** | `13` | Shifted-origin PD servo $F = k_p((x_0 + s u) - q) - k_d v$: raw $u \to 0$ braking amplified contact force on `1,419` (`295` unified) axis-steps $\rightarrow$ **`c5–c7`** |
| **`7D-2`** | [`V4_PHASE7D2_HANDOFF.md`](docs/V4_PHASE7D2_HANDOFF.md) | **`c5–c7` (`20/20` Regraduated)**: Self-estimated `u_hold` equilibrium & gauge-invariant net-drive unloading (`-99.15%` wrong-way force `1,180 -> 10`) | `29/0` | `26/1` | `17/4` | `9/5` | `17/0` | `26/5` | **`69 / 100`** | `10` | Post-contact static unloading cannot stop `substep-0` coupled inertial slider/stop impacts (`87–138 N`) $\rightarrow$ **`c8–c9`** |
| **`7D-3`** | [`V4_PHASE7D3_HANDOFF.md`](docs/V4_PHASE7D3_HANDOFF.md) | **`c8–c9` (`27/27` Regraduated)**: Hold-relative anticipatory pre-impact antagonist damping + 3-tick climbing-fiber caution + `32 B` `G3D` (`3,389×` compression) | `29/0` | `25/1` | `16/1` | `9/4` | `18/0` | `27/4` | **`68 / 100`** | `6` | Rigid numb `pull_hook` hits hidden stop on substep 0/1 & rebounds before tick-end skin readout (`barrier(fw - 0.76)` **`AUC = 0.078`** inversion!) + `108/120` event-latch saturation $\rightarrow$ **`c10`** |
| **`7D-4`** | [`V4_PHASE7D4_HANDOFF.md`](docs/V4_PHASE7D4_HANDOFF.md) | **`c10` (`31/31` Regraduated)**: Efference-copy kinematic impulse residual $\hat{I}_{\text{kin}}$ + `u_hold` bounce shield + `ep_reward`-calibrated two-mode (`impact + crush`) risk law + directional refractory event latches | **`29/0`** | **`25/1`** | **`17/2`** | **`18/2` (`2×`!)** | **`17/0`** | **`35/2` (`87.5%`)** | **`77 / 100`** | **`5`** | Outer-loop `meta_worker` scored Attempt-2 without penalizing Attempt-1 blind contact (`G0` Drawer Att-1 `0/20` broken vs `Full 10/20`); conditional-mean GRU underestimates 1-tick tail impulse magnitude |

*(Cell format: `Successes / Breakages`; `Total` = `Suite A (30) + Suite B (30) + Suite C Attempt 2 (40)` under exact `7C-bis` rules.)*

---

## 2. Phase 7D-4 Six-Arm Equal-Exposure Leaderboard & Key Mechanism Proofs

All four trained arms (`Full`, `Flat`, `Unconstrained`, `Static_VLA`) consume **exact `3,384` physical episodes** (`600 Infant + 576 A + 800 B + 48 resample + 1,360 C`) sharing bit-identical 8-tensor frozen `SpatialVision24x24Encoder` trunks (`<= 128`-param `200`-step postnatal adapter):

| `Phase 7D-4` Arm | `Suite A` (30) | `Suite B` (30) | `Suite C Att-1` (40) | `Drawer Att-2` (20) | `Peg Att-2` (20) | `Suite C Att-2` (40) | `Persistence` | **100-World Total** | **Breakages** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`NativeBrain_V4_7D4_Full` (`G3D`)** | `25 / 1` | **`17 / 2`** | `11 / 11` | **`18 / 2`** | **`17 / 0`** | **`35 / 2`** | **`97 / 105` (`92.4%`)** | **`77 / 100`** | **`5`** |
| `G0` *(unevolved default `32 B` meta-genome)* | `25 / 1` | `17 / 1` | **`16 / 5`** | `15 / 1` | `17 / 0` | `32 / 1` | `86 / 96` | `74 / 100` | `3` |
| `PriorOnly` *(same `Full` weights, no dream search)* | `25 / 1` | `17 / 2` | `11 / 11` | `13 / 3` | `16 / 0` | `29 / 3` | `68 / 87` | `71 / 100` | `6` |
| `Flat` *(no slow planning cortex)* | `25 / 1` | `14 / 2` | `11 / 12` | `11 / 8` | `16 / 0` | `27 / 8` | `74 / 81` | `66 / 100` | `11` |
| `Unconstrained` *(no innate spinal guard / raw growth)* | **`26 / 1`** | `17 / 2` | `9 / 4` | `6 / 2` | `12 / 1` | `18 / 3` | `46 / 54` | `61 / 100` | `6` |
| `OpenLoop` *(pessimistic dream open-loop spline)* | `25 / 1` | `17 / 2` | `11 / 11` | `6 / 4` | `9 / 10` | `15 / 14` | `39 / 45` | `57 / 100` | `17` |
| `Static_ActionChunk_VLA_Baseline` | `0 / 9` | `1 / 3` | `5 / 2` | `1 / 4` | `4 / 3` | `5 / 7` | `3 / 15` | `6 / 100` | `19` |

1. **De-Scaffolding Hand-Coded `barrier(fw - 0.76)` Cures the `AUC = 0.078` Drawer Risk Inversion**:
   - Rescoring `Phase 7D-3`'s exact frozen `20` drawer trajectories with `7D-4`'s `ep_reward`-calibrated two-mode (`H_impact + H_crush`) interoceptive hazard law lifts `AUC` from **`0.0781` (`5/64` pairs) to `0.6250` (`40/64` pairs; `0.7031` pure kinematic impulse)**; on `7D-4` trajectories, measured readout reaches **`0.9444` (`34/36`)** and pre-execution dream upper bound reaches **`0.9722` (`35/36`)**, doubling `Drawer Attempt 2` from **`9/20 → 18/20`** (`+6` net `Suite C` worlds over `PriorOnly`, `70/75 vs 59/75` matched persistence)!
2. **Directional Refractory Slow Event Latches Eliminate `108/120` Numerical Saturation**:
   - Coupling directional velocity with shear/compression/pull/grasp afferents under `(1 - 3 * latch).relu()` refractory gating slashes tick-120 `> 0.99` saturation from **`108/120` (`peak`), `105/120` (`release`), `31/120` (`strike`) to `0 / 0 / 0`** (`peak` cross-episode SD up `5.3×` from `0.0165 → 0.0874`), widening `Full vs Flat` on `Suite B` to **`17/30 vs 14/30`** (`slow_readout_off` collapses `17/30 → 0/30` with `19` cup breakages).
3. **`32-Byte` `G3D.i8` Genomic Bottleneck (`3,388.91×` Parameter Compression)**:
   - Evolved in parallel across `RTX 5080` and `A100 80GB` (`12` lineages × `32` gens × `32` pop = `470.02M` world-model steps, **`0` selection disagreements across `2,048` overlapping evaluations**, max FP64 diff `4.35e-12`), compressing local plasticity, balance, pre-brake, latch, and dream risk regulation into **`32` signed `int8` bytes** vs `108,445` (`433,780 B`) mature motor core scalars (`Full 77/100` vs `G0 74/100`).

---

## 3. Honest Scope & Non-Claims Ledger ([V4_PHASE7D4_HANDOFF.md](docs/V4_PHASE7D4_HANDOFF.md))

- **First-Try vs. Second-Try Outer-Loop Tariff Loophole**: Because `meta_worker.py` scored `Suite C` on Attempt-2 (`DreamPlanner` active) without charging fitness penalties for Attempt-1 (`theta = 0` blind probe), all `12/12` evolved `G3D` lineages down-regulated online pre-braking (`antagonism`: `0.68 → 0.383`, allele `-95`; `teach`: `0.85 → 0.230`, allele `-96`) and widened `risk_slack` (`0.018 → 0.0274`). Consequently, while `Full` improves `Peg Attempt-1` (`4/1` vs `G0 2/5`) and `Drawer Attempt-2` (`18/2` vs `G0 15/1`), **`Drawer Attempt-1` incurs `10/20` breakages on `Full` vs `0/20` (`14/20` passed!) on `G0`** (joint Attempt-1-unbroken & Attempt-2-solved count: `G0 27/40` vs `Full 25/40`). True single-life irreversible safety requires charging Attempt-1 damage in the outer loop.
- **Conditional-Mean Impulse Tail Underestimation & Multiplicity Power**: Although dream risk ranking reaches `AUC = 0.972`, `smooth_l1` ensemble mean prediction underestimates sharp 1-tick closed-loop stop spikes (`0.157–0.167` predicted vs `0.928–0.935` measured), admitting `2/20` Attempt-2 drawer overloads (`89.9 N`, `128.5 N`). Under strict 7-contrast Holm correction on `100` worlds (`5` seeds), `Full`'s victories over `Static_VLA` (`71W/0L`, $p_{\text{Holm}} = 2.96 \times 10^{-21}$) and `7D-1` (`36W/1L`, $p_{\text{Holm}} = 1.66 \times 10^{-9}$) are highly significant, whereas positive margins over `7D-3` (`12W/3L`, raw $p = 0.0176$, $p_{\text{Holm}} = 0.0879$), `PriorOnly` (`10W/4L`, raw $p = 0.0898$), `G0` (`6W/3L`), and `Flat` (`4W/1L`) do not cross $\alpha = 0.05$ after multiplicity adjustment.

---

## 4. `Phase 8A` Zero-Retraining `264`-World Stratified `2×2` Causal Dissection ([V4_PHASE8A_HANDOFF.md](docs/V4_PHASE8A_HANDOFF.md))

To close the `V4` era without ever re-optimizing on `seeds 8100..8104`, `Phase 8A` freezes `v4_7d4_models.pt` (`0` retraining, `0` hyperparameter edits) and evaluates **`144` brand-new 6-stratum balanced `Suite C` worlds (`seeds 18100..18123`: `24` each across `Push-Drawer / Side-Interlock / Blind-Peg` × `Low / High Inertia`) + `120` brand-new `Suite A/B` worlds (`seeds 18200..18209`)** across **2× independent 16-thread replays (`2,496` real episodes / `898,560` real substeps + `6,048` shadow episodes / `1,088,640` shadow substeps, `0` byte differences)**:

| `Phase 8A` `Suite C` Arm (`144` Fresh Worlds) | Attempt-1 Policy | Attempt-2 Policy | Standard Attempt-2 Solved | Attempt-2 Broken | **Single-Life Unbroken (`Joint`)** | Any-Cycle Damaged |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `00` (`G0 → G0`) | `G0` (`17` broken) | `G0` | `106 / 144` | `16` | `94 / 144` | `31` |
| **`03` (`G0 → G3D` Hybrid)** | `G0` (`17` broken) | **`G3D`** | **`114 / 144` (`79.2%`)** | `14` | **`100 / 144` (`69.4%`)** | **`30`** |
| `30` (`G3D → G0`) | `G3D` (`34` broken) | `G0` | `104 / 144` | **`8`** | `78 / 144` | `41` |
| `33` (`G3D → G3D`, Full `7D-4`) | `G3D` (`34` broken) | `G3D` | `112 / 144` (`77.8%`) | `15` | `91 / 144` (`63.2%`) | `42` |
| `0P0` (`G0` `PriorOnly`, no search) | `G0` (`17` broken) | `G0` `PriorOnly` | `87 / 144` | `13` | `78 / 144` | `28` |
| `3P3` (`G3D` `PriorOnly`, no search) | `G3D` (`34` broken) | `G3D` `PriorOnly` | `97 / 144` | `19` | `70 / 144` | `49` |
| `X03` *(same-cue permuted donor experience)* | `G0` (`17` broken) | `G3D` (mismatched) | **`47 / 144`** | `18` | `43 / 144` | `30` |
| `X33` *(same-cue permuted donor experience)* | `G3D` (`34` broken) | `G3D` (mismatched) | **`49 / 144`** | `19` | `35 / 144` | `45` |

1. **World-Specific Contact Experience & Planning Proven on Unseen Seeds (`4 / 7` Pre-Registered Contrasts Pass Both World-Level & 12-Cluster Holm $\alpha = 0.05$)**:
   - **Matched vs. Same-Cue Mismatched Experience (`H4: 03 vs X03` & `H5: 33 vs X33`)**: Swapping Attempt-1 contact history with a same-instruction donor world collapses Attempt-2 from **`114 → 47` (`+67` worlds, $p_{\text{Holm}} = 2.07 \times 10^{-13}$, 12-cluster $p_{\text{Holm}} = 0.00171$)** and **`112 → 49` (`+63` worlds, $p_{\text{Holm}} = 1.63 \times 10^{-11}$, 12-cluster $p_{\text{Holm}} = 0.00171$)** — including a **`48/48 → 0/48` (`33`) / `47/48 → 0/48` (`03`) collapse on Blind Peg (`QL+QH`)** (`+29` from `BlindPrior` sign decoding + `+18..+19` additional from `DreamPlanner` search reaching `47/48` sign alignment!).
   - **Planning Gain Under Safe Acquisition (`H2 & H3: 03 vs 0P0`)**: Beats `PriorOnly` by **`+27` worlds (`114 vs 87`, $p_{\text{Holm}} = 0.000355$, 12-cluster $p_{\text{Holm}} = 0.00610$)** on Attempt-2 and **`+22` worlds (`100 vs 78`, $p_{\text{Holm}} = 0.00188$, 12-cluster $p_{\text{Holm}} = 0.0293$)** on single-life unbroken completion (`03 vs 0P3` pure search gain holding `G3D` execution fixed: `+23` worlds, `114 vs 91`).
2. **Exact Ceiling of `V4`'s Hand-Modularized Architecture Quantified (Motivating Post-`V4` Pure Homogeneous Single-Zygote Meta-Operators)**:
   - **`2×` Freerider Attempt-1 Damage**: `G3D` breaks **`34 / 144`** worlds on Attempt-1 vs **`17 / 144`** for `G0` ($p = 0.00948$, 12-cluster $p = 0.0361$; acquisition main effect **`-8.68 pp`**, exploitation main effect **`+6.60 pp`** on single-life success), and `G0` edges `G3D` **`90/120 vs 88/120`** with nearly half the damage (`7 vs 13`) on `120` fresh `Suite A/B` worlds (`Static_VLA`: `10/120`, `36` broken).
   - **Side-Interlock Search Regression & Within-Stratum Risk `AUC = 0.475`**: While search helps `Push-Drawer` (`+9..+12`) and `Blind-Peg` (`+18`), it *regresses* `Side-Interlock` vs `BlindPrior` (`44/48 → 34/48` on `33`), and removing cross-stratum Simpson's-paradox pooling drops predicted risk `AUC` from **`0.841` (pooled) to `0.475` (within-stratum)**, admitting `15/15` high-inertia overloads.

---

## 5. One-Command Verification

```bash
PYTHONPATH=. python3 -B scripts/verify_release.py
PYTHONPATH=. pytest -q tests/test_release.py
```

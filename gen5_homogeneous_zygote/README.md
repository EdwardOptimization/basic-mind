# Gen 5 · Digital genomes and shared cellular programs

[Study archive, 11B–49P](docs/studies/README.md) · [中文索引](docs/studies/index.zh-CN.md) · [49P results](results/homogeneous_zygote_v5/phase49p_capcost/REPORT.md) · [Data formats and scope](docs/studies/data.md)

## What changes when the same program has more cells?

In the 49P recheck, 16 cells and 36 cells answered all 570 questions for which both grids had stored the necessary cues. The larger grid covered an additional 454 questions, yielding **245 more successes** without negative feedback. Both grids used the same hand-designed weights in a one-dimensional environment.

![Energy of 36 cells relative to 16 over 23 questions. The lower confidence bound stays positive from question 6.](docs/studies/payback.svg)

With a shared rule, repeated use repaid the cost of extra cells. With independent outcomes, the larger grid still had **82.76 less energy** after 23 questions. At 80% reliability, the total feedback budget through the last question's 16th food intake, including demonstrations, rose from **888 to 908**. [See the full comparison and limits](docs/studies/README.md).

To check the public archive and recompute the 48E and 49P results from the archived ledgers, use Python 3.10+ and NumPy in this directory.

```bash
python3 -B scripts/verify_studies.py
python3 -IB scripts/verify_capacity.py
```

---

## Historical baseline · 8B through 11A

> **Generation 5 / Pure Homogeneous Single-Zygote Baseline & Diagnostic Milestone ([V5_PHASE8B_HANDOFF.md](docs/V5_PHASE8B_HANDOFF.md))**: Strips away `100%` of `V4`'s human-partitioned compartments (zero `h_fast/h_slow` registers, zero preset `motor/silent` cell types, zero `GRU WorldModel`, zero offline `AdamW` sleep, zero `CEM DreamPlanner`, zero hand-coded `u_hold` or `Walsh-Hadamard` formulas). Every organism starts life as **`1` unlabeled 16-D zygote cell with `0` internal and `0` peripheral synapses**, running **one `16-byte` (`32 × 4-bit` signed nibble) integer C++/CUDA developmental & local plasticity operator** ([kernel.hpp](homogeneous_zygote_v5/phase8b/kernel.hpp)) at **`0.92–1.29 µs` 1-thread CPU `p95`** (`15.35 µs` full `8`-cell `296`-bundle graph) across **`12,582,912` Dual-GPU (`RTX 5080` + `A100 80GB`) scored births** (`256` overlapping generations = `0` disagreements) and **2× independent 16-thread replays (`185,856` episodes, `14,348,908` MuJoCo 4.0 substeps, `0` byte differences)**.

---

## 1. Scientific Outcome: Honest Non-Passage of North Star §7.2 (`0/3` Sample Halving) & What Worked

The exact same **`16-byte` DNA (`03c508e740aaa65c0ffe4416cb7f61ba`)** mounts zero-shot (`100%` cleared state, randomized sensor & actuator wire permutations and sign flips at birth) onto three structurally heterogeneous unseen domains (`256` single-life 33-round worlds per domain):
- **`H1` (`16 → 3`, MuJoCo 4.0)**: 3-DoF vertical-base/shoulder/elbow revolute arm under gravity, Coriolis coupling, `15–20 ms` sensing/actuation delay, and fragile hidden-direction spring slide-bolts (`6.5–13.5 N` fracture limit);
- **`H2` (`14 → 2`, MuJoCo 4.0)**: Underactuated planar sliding tool pushing a 3-DoF unactuated frictional block (`x, y, yaw`) toward a fragile end-stop (`4.2–9.6 N` fracture limit);
- **`H3` (`19 → 4`, Zero-Geometry Continuous Plant)**: 6-state nonlinear delayed MIMO system with fast oscillatory disturbances, cross-round hidden polarity reversals, overload trips, and mid-life (`Round 17`) sudden cable rewiring.

| Arm (`256` Lives × `33` Rounds = `8,448` Budgeted Rounds/Domain) | `H1` 3D Revolute Arm<br>*(Unbroken Rounds / Broken Lives)* | `H2` Planar Tool Pusher<br>*(Unbroken Rounds / Broken Lives)* | `H3` Non-Spatial Delayed MIMO<br>*(Unbroken Rounds / Broken Lives)* |
| :--- | ---: | ---: | ---: |
| **`Evolved-G` (`16 B` DNA)** | **`925` / `254`** *(peak `118/256` @ R4)* | **`103` / `218`** | **`323` / `53`** |
| `Unicellular-Clamp` *(`N_max = 1`)* | `925` / `254` *(bit-identical)* | `103` / `218` *(bit-identical)* | `323` / `53` *(bit-identical)* |
| `NoDiff-Clamp` *(pooled gate & state)* | `925` / `254` *(bit-identical)* | `103` / `218` *(bit-identical)* | `323` / `53` *(bit-identical)* |
| `Unicell-Evo` *(independent `N=1` evolution)* | `673` / `253` ($p_{\text{Holm}}=3.24\times 10^{-7}$) | `77` / `57` | `399` / `32` |
| `Plasticity-Off` *(frozen weights/traces)* | `31` / `16` ($p_{\text{Holm}}=1.86\times 10^{-64}$) | `3` / `0` ($p_{\text{Holm}}=3.78\times 10^{-19}$) | `0` / `0` ($p_{\text{Holm}}=1.78\times 10^{-33}$) |
| `Random-G` *(unselected initial genomes)* | `143` / `132` (+`40` starved, $p_{\text{Holm}}=3.67\times 10^{-37}$) | `63` / `77` (+`68` starved) | `21` / `78` (+`73` starved, $p_{\text{Holm}}=3.87\times 10^{-22}$) |
| `Scratch-Learner` *(target-shaped online ES)* | `2,303` / `224` | `468` / `255` (`+37` lives saved by `G`, $p_{\text{Holm}}=2.47\times 10^{-10}$) | `217` / `1` (`G` wins `+106` rounds, $p_{\text{Holm}}=0.0426$) |

- **Passed (`8 / 39` Holm FWER `0.05` contrasts)**: Universal body-agnostic socket (`24` heteromorphic mounts × `288` ticks signed permutation equivariance), strong online plasticity gains over `Plasticity-Off` in all 3 domains, victory over `Random-G` (`H1`, `H3`) and `Unicell-Evo` (`H1`), victory over `Scratch-Learner` on `H3` unbroken rounds (`+106`) and `H2` survival (`+37` lives), and **`128–184×` active adult synapse byte compression** (`2,048–2,944 B` vs `16 B`).
- **Failed (`criterion_7_2 = false`)**: **`0 / 3` domains reached the pre-registered `3` consecutive rounds `>= 60%` (`154/256`) single-life reliability bar**, `0` mitoses occurred in `Evolved-G` across `856,403` opportunities (`P <= -55`), scalar parameter ratio was only `16–23×` (`< 100×`), and while constant-direction wire recalibration passed **`6/6`**, a supplemental input-reversing sensorimotor mapping bench scored **`0/6`**.

---

## 2. Three First-Principles Diagnostic Discoveries (Why Evolution Exploited the Training World)

1. **Active Evolutionary Sensory Deafening (`g[5] = -8` $\Rightarrow$ `8 + g[5] = 0`) & Post-Goal Shattering (`233/256` H1 Unlocked $\rightarrow$ `231` Broken!)**:
   - Because `nursery.hpp` reset position every 24 ticks (`xy = vel = 0`) and held a fixed or `2/3`-biased target direction `hidden` under uncalibrated random sensor signs at birth, evolution shut off additive sensory input (`8 + g[5] = 0`) and turned the single cell into a **blind scalar-reward motor hill-climber**.
   - On `H1`, this blind hill-climber unlocked **`233 / 256` (`91.0%`)** of 3D revolute-arm spring bolts, but positive unlock flux amplified motor commands from **`0.256 → 0.517`** (`1.98% → 14.81%` rail saturation) right into the mechanical end-stop, **shattering `231 / 233` arms after crossing the goal**!
2. **Early Shallow-Monoculture Extinction of Mitosis (`2.82 → 1.08` Cells Before Memory Niches Arrived)**:
   - Generation 0 had `581 / 768` dividing candidates (`2.821` mean cells), but running `24` pure Stage-0 memoryless generations (`Gens 0–23`) taxed mitosis (`320` cal birth + `3` cal/tick) with zero memory benefit, purging dividing alleles to `1.078` cells *before* delayed/hidden-regime worlds entered at Gen 24 (`g[20..23] = (-4, -4, -2, -7)` $\Rightarrow$ `P <= -55`).
3. **Horizon & Artificial Episode-Reset Gap (`192`-Tick Training vs. `2,112`-Tick Continuous Holdout)**:
   - `222/254` (`H1`), `199/218` (`H2`), and `53/53` (`H3`) irreversible fractures occurred after tick `192`, proving that artificial periodic state-reset episodes mask runaway synaptic growth and reward shortcuts that real continuous physical conservation laws forbid.

---

## 3. Visual & Interactive Artifacts

- Childhood 33-round survival & learning curves: [results/homogeneous_zygote_v5/phase8b/curves.svg](results/homogeneous_zygote_v5/phase8b/curves.svg)
- Mitosis extinction & gating half-life microscope: [results/homogeneous_zygote_v5/phase8b/microscope.svg](results/homogeneous_zygote_v5/phase8b/microscope.svg)
- Standalone interactive evidence viewer: [results/homogeneous_zygote_v5/phase8b/evidence.html](results/homogeneous_zygote_v5/phase8b/evidence.html)

---

## 4. `Phase 8B-2`: Continuous 2D Physical Arena (`0` Episode Resets), `100%` Cure of Evolutionary Sensory Blindness & Isolation of Indiscriminate-Valence / Super-Cell Bottlenecks ([V5_PHASE8B2_HANDOFF.md](docs/V5_PHASE8B2_HANDOFF.md))

Removing `Phase 8B`'s artificial 24-tick teleport resets and moving entirely into a **768-tick continuous 2D Newtonian arena** (`80-byte` `int8` homogeneous single-zygote operator with local dendritic neuromodulation, ray-occluded 3-spectrum optical lobes + diffusive chemical gradients + contact reaction force, `37,748,736` Dual-GPU births, `28.44B` CPU-verified active steps, `2×` 16-thread replays `0` byte differences across `118.6 MB`, **`0.40 µs` 1-thread CPU `p95`**):

| `Phase 8B-2` Question / Contrast (`2,304` Unseen Continuous 2D Worlds) | Audited Outcome | Holm $\alpha = 0.05$ |
| :--- | :--- | :---: |
| **Live Sensory Dependency** *(Solo & 4-Player PVP vs `Sensory-Zero` & `Sensory-Permuted-Live`)* | Solo **`80,882 → 2,714 / 2,476`** (`-96.6%`); 4-Player PVP **`73,949 → 2,500 / 2,241`** (`-96.6%`) | **`4 / 4` PASS** ($p_{\text{Holm}} \approx 1.45\times 10^{-4}$) |
| **Dynamic Moving Physical Source Tracking** *(`256` circular-orbit moving-source worlds)* | Signed radial thrust alignment **`+0.0480` `[0.0456, 0.0504]`** vs `0.00045` (`Zero`) / `0.00016` (`Permuted`) | **`3 / 3` PASS** ($p_{\text{Holm}} \approx 1.45\times 10^{-4}$) |
| **Online Plasticity & Evolution** *(vs `Plasticity-Off` & `Random-DNA`, Solo & PVP)* | Solo `80,882` vs `3,991` (`Plasticity-Off`) & `232` (`Random`); PVP `73,949` vs `13,875` & `140` (`NoMod`: `46,240`) | **`4 / 4` PASS** |
| **Within-Life Late-vs-Early Net Composite Harvest** *(Solo & PVP + DiD vs `Plasticity-Off`)* | Solo `+29.03` ($p_{\text{Holm}}=0.00234$), DiD `+25.79` ($p_{\text{Holm}}=0.01105$); PVP `+12.82` (n.s.) | **`2 / 4` PASS** |
| **Multicellular Mitosis, Internal Wiring, Differentiation & Frozen-DNA Capacity `1 → 32`** | `0` divisions across `1,024` main lives (`Unicell-Evo` leads `92,707 / 77,121`); `N_cap = 1..32` identical `R` | **`0 / 14` (`13/29` total)** |

- **Two Exact First-Principles Bottlenecks Isolated Before Scaling (`Phase 8B-3` Targets)**:
  1. **Positive Indiscriminate-Touch Expected Value (`+55,250` Shell vs `-8,500` Acid at `1:1` Abundance $\Rightarrow$ `+23,375` Blind Expected Surplus!)**: Because touching corrosive matter only cost `-8,500` and immediately removed it while cracking a shell paid `+55,250`, indiscriminate light-chasing + moderate pushing yielded huge positive surplus without learning world-specific spectral valence (`1.76` shells cracked vs `2.86` acids hit/life; averaging all 3 colors to monochrome actually *increased* `R` by **`+4,533`**!), alongside an `85/8,192` tangential-spin shell-rubbing counterexample ([counterexamples.json](results/homogeneous_zygote_v5/phase8b2/counterexamples.json)).
  2. **`64`-Channel Omniscient Single Cell + `1/n` Motor Dilution**: Giving every single cell all `8 modalities × 8 spatial lobes` (`64` aligned channels, `2.35×` adult byte ratio), charging full `9`-bundle peripheral rent (`8,448`/life) on every daughter cell, and dividing total muscle drive by `sum[k] / n` penalized mitosis structurally.

---

## 5. `Phase 8B-3 → 8B-12`: 10-Round Open-Sourced First-Principles Ecological Physics Calibration & Full 5-Sector Positive Graduation (`science_conjunction = true`, `61/71` Holm)

Following the project's strict scientific honesty rule (**zero artificial game rules, zero hidden failed rounds**), every intermediate diagnostic round from `8B-3` through `8B-11` is archived alongside its Holm statistical ledger and overview SVG:

| Round | Holm Hits | Key Breakthrough & Exact Physical / Architectural Confound Isolated | Handoff & Ledger |
| :--- | :---: | :--- | :--- |
| **`8B-3`** | `21/37` | **First spontaneous multicellular profit** (`9.40× / 2.74×` over `Unicell-Evo`); exposed `170/174` soft-crumb grazing shortcut & `0` internal synapses | [V5_PHASE8B3_HANDOFF.md](docs/V5_PHASE8B3_HANDOFF.md) · [overview.svg](results/homogeneous_zygote_v5/phase8b3/overview.svg) |
| **`8B-4`** | `17/42` | `32/32` winners cracked hard shells (`81,920` blind double-shell `= 0`); exposed `+51,000` single-shell jackpot lottery & `/8192` integer plasticity truncation | [V5_PHASE8B4_HANDOFF.md](docs/V5_PHASE8B4_HANDOFF.md) · [overview.svg](results/homogeneous_zygote_v5/phase8b4/overview.svg) |
| **`8B-5`** | `7/64` | `36/36` one-shot sour reversal unit bench passed; exposed Darwinian cold-start desert (`1/2,048` positive island-gens) from `speed > 35` shell vaporization & basal-BMR negative-RPE poisoning | [V5_PHASE8B5_HANDOFF.md](docs/V5_PHASE8B5_HANDOFF.md) · [overview.svg](results/homogeneous_zygote_v5/phase8b5/overview.svg) |
| **`8B-6`** | `39/68` | Solved cold-start (`2,048/2,048` positive island-gens, `35.7% / 31.1%` capture); exposed `[1,0,0]` zero-overlap laser monochromatic birth-receptor lottery (violating Rushton's Principle of Univariance) | [V5_PHASE8B6_HANDOFF.md](docs/V5_PHASE8B6_HANDOFF.md) · [overview.svg](results/homogeneous_zygote_v5/phase8b6/overview.svg) |
| **`8B-7`** | `7/70` | `6:1:1` broadband cone overlap killed `SingleConeRef` (`252–389` vs `LearnRef 37,033`); exposed `137,360`-cal shallow soft-plankton hijacking (`98.15%` of selection score) & same-tick acid detonation | [V5_PHASE8B7_HANDOFF.md](docs/V5_PHASE8B7_HANDOFF.md) · [overview.svg](results/homogeneous_zygote_v5/phase8b7/overview.svg) |
| **`8B-8`** | `24/71` | Unified reef foraging (`36/36` shell crackers) & `427/427` sour-mucus warning delivery; exposed constant-luminosity fixed-distance `1`-cone contact threshold (violating Mollon's 1989 dappled-illumination principle) | [V5_PHASE8B8_HANDOFF.md](docs/V5_PHASE8B8_HANDOFF.md) · [overview.svg](results/homogeneous_zygote_v5/phase8b8/overview.svg) |
| **`8B-9`** | `58/71` | **Mollon dappled luminosity (`m.lum ∈ [64,256]` + `11:4:4` cones) drove `453/453` (`100%`) winners to assemble all 3 cones via internal synapses** (`105× / 460×` over `NoSynapse`, `toxic_avoidance 2/2` `241→105` / `224→107`); exposed non-Coulomb tangential shear slip | [V5_PHASE8B9_HANDOFF.md](docs/V5_PHASE8B9_HANDOFF.md) · [overview.svg](results/homogeneous_zygote_v5/phase8b9/overview.svg) |
| **`8B-10`** | `60/71` | Cell-local 2-hop electrotonic Ca (`Isolate` `1,536`-tick `0`-byte leak), Coulomb friction cone (`net_late_minus_early` `+14.16 / +16.60`), & `High_768 - Barren_768 = +5.19` cells; exposed unrequested `c.fiber` muscle-ramp age confound | [V5_PHASE8B10_HANDOFF.md](docs/V5_PHASE8B10_HANDOFF.md) · [overview.svg](results/homogeneous_zygote_v5/phase8b10/overview.svg) |
| **`8B-11`** | `57/71` | Removed `c.fiber` (`0/567` overspeed bursts, `senses 7/7 + spectrum 16/16 + tissue 12/12 + scaling 6/6` all green); isolated omnidirectional scalar `tone` acid-force crosstalk (`+44%`) & `c.assimilation` late naive-cell dilution | [V5_PHASE8B11_HANDOFF.md](docs/V5_PHASE8B11_HANDOFF.md) · [overview.svg](results/homogeneous_zygote_v5/phase8b11/overview.svg) |
| **`8B-12`** | **`61/71` ✅** | **POSITIVE GRADUATION (`science_conjunction = true`)** under byte-identical `stats.py` (`b01ab7cc69306c`) & `graduation.py` (`0b670398080ceb`): pure directional Michaelis-Menten readout (`0` `fiber`, `0` `tone`, `0` `assimilation`) + symmetric natural tidal cyst turnover (`~52` ticks) | **[V5_PHASE8B12_HANDOFF.md](docs/V5_PHASE8B12_HANDOFF.md)** · **[overview.svg](results/homogeneous_zygote_v5/phase8b12/overview.svg)** · **[graduation.json](results/homogeneous_zygote_v5/phase8b12/graduation.json)** |

### `Phase 8B-12` Audited Graduation Summary (`50,331,648` Dual-GPU Births, `38,656` Holdout Focus Lives, `548.9 MB` `0`-Diff `2×` 16-Thread Replays, `1.55 µs` 1-Thread `p95`)

- **All 5 Required Sectors `100%` Passed (`61/71` Holm FWER `0.05`)**:
  - **`senses` (`7/7`)**: `Natural-B = 39,291.88` (Solo) / `34,096.12` (4P-PVP) vs `Sensory-Zero` (`75.90 / 125.41`) & `Sensory-Permuted-Live` (`36.74 / 77.42`), plus `3/3` moving-source orbit tracking ($p_{\text{Holm}}=7.10\times 10^{-4}$);
  - **`spectrum` (`16/16`)**: **`53.20% / 52.42%` learning capture** vs `LearnRef` (`73,856 / 65,042`), while `Monochrome-Equalized`, `Spectrum-Scrambled`, `SingleConeRef`, `LightRef`, `ShallowRef`, and `MonoRef` all score **`0.00`** (`Plasticity-Off`: `3.74 / 0.00`);
  - **`tissue` (`12/12`)**: Defeats matched-budget `Unicell-Evo` (`350.94 / 537.32`) by **`112.0× / 63.5×`**, `NoSynapse-Clamp` (`61.52 / 276.84`) by **`638.7× / 123.2×`**, `NoSynapse-Birth` (`74.54 / 165.25`), `NoDiff-Clamp` (`10,890.37 / 8,967.80`), and `StopRate-Clamp` (`2,657.51 / 2,251.69`); **`622/622` (`100%`) profitable lives assemble all 3 cones with internal 3-cone pathways reaching the motor endplate**;
  - **`adaptation` (`4/4`, all $p_{\text{Holm}}=7.10\times 10^{-4}$)**: Survivors crack **more shells** in the second half (`1,532 → 1,617` [`+85`] Solo; `1,373 → 1,487` [`+114`] 4P-PVP) while rupturing **`61%–65%` fewer acid cysts** (`185 → 72` [`-113`] Solo; `196 → 68` [`-128`] 4P-PVP; `0/836` overspeed ruptures; net gain `+12.08 / +14.77` cal/tick);
  - **`scaling` (`6/6` slopes & habitat differences + `3/5` joint `(R, hard)` steps `1→2`, `2→4`, `4→8` in both Medium & High)**: High-reef frozen-DNA scaling climbs **`42.2 → 2,476.9 → 16,941.9 → 37,121.1 → 43,439.5`** (`16 → 32` steady at `43,439.5` with `0` collapse), and full 768-tick cell count exceeds Barren desert by **`+5.305` cells** ($p_{\text{Holm}}=7.10\times 10^{-4}$).
- **Explicit Scientific Non-Claims & Boundaries Carried into `Phase 8C`**:
  1. **Natural Tidal Cyst Turnover Dependency**: Both shells and acids undergo identical wavelength-blind geometric detachment (`~52`-tick mean residence); turning detachment off in dev counterfactuals flips late-vs-early net gain negative (`-30.64 / -28.44`) as static depleted patches accumulate unharvested acid cysts ([development_sensitivity.json](results/homogeneous_zygote_v5/phase8b12/development_sensitivity.json)).
  2. **`16`-Cell Structural Plateau**: Under `24` peripheral sensory sub-apertures and `1` motor endplate (`FAN = 16`), adult homeostatic growth naturally stops at `<= 16` cells (`16` and `32` capacity rows are bit-identical), motivating multi-fiber peripheral innervation & multi-tier ecological complexity for `N = 1 → 256` scaling in `Phase 8C`.
  3. **Synaptic-Weight vs. Gating-Rate Memory**: Mature single-step gating half-life quantiles (`P10/P50/P90 ≈ 0.135` ticks) do not form a slow-gate bimodal population; long-horizon spectral valence memory is carried primarily by plastic synaptic weights (`e.w`, `e.mu`).

---

## 6. `Phase 8C`: Breaking the `16`-Cell Plateau — Cross-Magnitude `1 → 256`-Cell Frozen-DNA Scaling Law (`80 B` DNA, `216.3×` Byte / `77.3×` Dynamic-Scalar Compression) & `Natural-B vs. MultiScale-A` Head-to-Head Victory ([V5_PHASE8C_HANDOFF.md](docs/V5_PHASE8C_HANDOFF.md))

Expanding the homogeneous single-zygote pool to **`CAP = 256`** (`160` fine-aperture Poisson quantum shot-noise receptor bundles obeying the Rose-DeVries $\text{SNR} \propto \sqrt{N}$ law + up to `16` distributed neuromuscular endplate units + square-root homeostatic density/trophic control, `248–268 µs` full `256`-cell `4,096`-bundle 1-thread `p95`, **`science_conjunction = true`, `58/58` required gates passed, `77/101` Holm**, `20.57s` holdout + `2×` `20s` 16-thread replays at `0`-byte diff across `22,465,024 B`):

| Frozen `80 B` DNA (`100%` Cleared Memory, Grown from `1` Zygote) | `N = 1` | `N = 4` | `N = 16` | `N = 64` | `N = 128` | `N = 256` | Full-768 Mean `N` *(Peak)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Natural-B` · `W0` Barren Desert** | `0` | `0` | `0` | `0` | `0` | `0` | **`7.70`** *(`24`, autophagic → `1.0`)* |
| **`Natural-B` · `W1` 1-Band Shallows** | `300` | `918` | `4,232` | `8,395` | `8,346` | `8,404` | `30.79` *(`256`)* |
| **`Natural-B` · `W2` 3-Band Tidal Reef** | `215` | `1,051` | `5,414` | `18,164` | `22,146` | `20,827` | `84.07` *(`256`)* |
| **`Natural-B` · `W3` 6-Band Shear-Current Reef** | `0` | `161` | `2,722` | `14,898` | **`26,818`** | `23,466` | `145.00` *(`256`)* |
| **`Natural-B` · `W4` 6-Band Turbid Deep Reef** | **`0`** | **`230`** | **`3,454`** | **`20,921`** | **`32,315`** | **`35,759`** | **`135.57`** *(**`256`**)* |
| `MultiScale-A` · `W4` 6-Band Turbid Deep Reef | `10` | `830` | `6,095` | `21,473` | `28,374` | `21,709` | `107.16` *(`256`)* |

- **Cross-Magnitude Post-`16` Scaling (`896`-Pair Extended Sample, all `12/12` `Natural-B` slopes & jumps $p_{\text{Holm}}=0.00101$)**: On `W4`, `Natural-B` climbs **`+17,739` cal (`+1.712` shells)** from `16 → 64` and **`+12,973` cal (`+1.114` shells)** from `64 → 256` (cracked shells per life climb **`67.7×` monotonically `0.062 → 0.316 → 1.266 → 2.965 → 3.801 → 4.199`**), achieving **`216.32×` occupied-byte (`154.60×` dynamic-byte) and `77.26×` active dynamic-scalar compression** over `80 B` DNA (`83/256` `W4` and `123/256` `W3` lives simultaneously co-express `<= 2`-tick fast and `>= 88`-tick slow gating cells!).
- **Matched-Budget `Natural-B vs. MultiScale-A` Head-to-Head (`3,145,728` Births, Full `786,432`-Birth Island-4 3-Backend `0`-Diff)**: While explicit capacity stratification (`MultiScale-A`) scores higher at small caps (`N = 4, 16`), **pure natural co-existing evolution (`Natural-B`) wins 4-Player Same-Opponent PVP (`26,394 vs 15,260`, $p_{\text{Holm}}=0.02295$) and the Seat-Swapped `2 Natural-B vs 2 MultiScale-A` Direct Tournament (`24,320.57 vs 17,002.94`, `1.430×`, $p_{\text{Holm}}=0.00174$)**, while preserving `senses 7/7`, `6-band spectrum 16/16` (`100%` 6-band pathway coverage among winners), `tissue 14/14`, and `adaptation + opening_rate 6/6` (`1,817→2,399` & `1,689→2,195` shells, `231→163` & `237→136` acids, `0/1,217` overspeed bursts).
- **Explicit Scientific Boundaries ([overview.svg](results/homogeneous_zygote_v5/phase8c/overview.svg) · [graduation.json](results/homogeneous_zygote_v5/phase8c/score/graduation.json))**: ① `W3` net surplus peaks at `128` cells (`26,818 → 23,466` at `256` as extra acid/rent costs exceed `+0.137` extra shells); ② `W4 vs W1` caloric slope interaction (`+3,745.6`, $p_{\text{Holm}}=0.00101$) depends on habitat shell caloric pricing (`16,800 vs 6,900`, [price_sensitivity.csv](results/homogeneous_zygote_v5/phase8c/price_sensitivity.csv)); ③ only `20/197` mature `W4` graphs have shortest sensory-to-motor paths `>= 2` hops (gains come primarily from parallel multi-fiber SNR + distributed motor units).

---

## 7. `Phase 8D`: Zero-Retuning Cross-Physics Blind Transfer (`8C` Frozen `80 B` DNA $\rightarrow$ Untouched `MuJoCo 4.0` `H1 / H2 / H3`) & 4-Gap `B → A` Reforge Anatomy ([V5_PHASE8D_HANDOFF.md](docs/V5_PHASE8D_HANDOFF.md))

Mounting `Phase 8C`'s untouched `80 B` genomes (`DNA_B.bin`, `DNA_A.bin`, `DNA_Unicell.bin`; `0` genome updates, `100%` cleared memory, `24`-permutation × `512`-tick bit-exact native `tick()` parity, `110.7–116.7 µs` `256`-cell `p95`) onto `Phase 8B`'s unmodified `libmujoco.so.4.0.0` `H1` (`16→3` 3D revolute arm), `H2` (`14→2` planar underactuated tool), and `H3` (`19→4` delayed MIMO) benchmark (`3.42s` primary + `3.51s / 3.45s` replays, **`0`-byte diff across `303,090,864 B` and `13,152,265` MuJoCo substeps**):

- **What Transferred Zero-Shot**: Unlike `Phase 8B`'s `0`-division single-cell collapse, `B256` **spontaneously grew multicellular networks in `217/256` (`H1`), `242/256` (`H2`), and `236/256` (`H3`) lives**, reaching mean peak sizes of **`58.72`, `81.66`, and `140.47` cells** (**`126.41×` active byte compression** on `H3`).
- **Honest Non-Passage of North Star §7.2 (`criterion_7_2 = false`, `0/3` domains, `4/213` Holm) & Four Counterfactual-Proven `B → A` Source-World Gaps ([boundaries.json](results/homogeneous_zygote_v5/phase8d/score/boundaries.json) · [overview.svg](results/homogeneous_zygote_v5/phase8d/overview.svg))**:
  1. **Missing Brittle Over-Force End-Stop Physics (`50 / 59` `H1` Post-Goal Fractures Saved by Stopping!)**: `8C`'s 2D shells never fractured from over-compression, whereas `H1` pays positive flux (`35/59` ticks, median pre-fracture peak `2.03 N`) right before an instantaneous `16.21 N` hard-stop collision; shadow neutral-command forks after goal-crossing prevent **`50 / 59` (`84.7%`)** `H1` fractures ([neutral_forks.csv](results/homogeneous_zygote_v5/phase8d/score/neutral_forks.csv)).
  2. **Missing Transport Delay & Anticipatory Payload Braking (`50 / 84` `H2` Fractures Already Queued in `1–4` Tick Pipeline!)**: `8C`'s 2D ocean had `0`-tick delay, whereas on `H2` **`50 / 84` post-goal fractures were already in flight in the actuator delay queue at goal crossing** ([delay.csv](results/homogeneous_zygote_v5/phase8d/score/delay.csv)).
  3. **Tied 4-Pole Bundle Gain vs. Arbitrary Unknown `(ns → na)` Cross-Axis Routing**: One shared scalar weight `w` per 4-pole bundle cannot decouple arbitrary permuted/inverted cross-axis wiring (`0/6` on `switch.cpp` input-reversal bench; `957/1,622` inverted effective drive vectors after `H3` Round-17 rewiring; `2 × endplates < na` on `66.9%` `H1` and `79.0%` `H3` active ticks).
  4. **Cross-Ecosystem Bioenergetic Tariff Mismatch**: `8C`'s `140`-cell body evolved under `SPLIT = 10` consumed `78,067 / 131,072` (`60%`) external `8B` tariff calories on `H3`, exhausting `156/256` lives before Round 17 ([price_sensitivity.csv](results/homogeneous_zygote_v5/phase8d/score/price_sensitivity.csv)).

---

## 8. `Phase 9A` (Honest Negative & Methodological Self-Audit Archive): Why Outer-Pool Hand-Wired Controllers & Exam-Shaped Valve Rules Violate the Pure-Zygote Charter ([V5_PHASE9A_HANDOFF.md](docs/V5_PHASE9A_HANDOFF.md))

In keeping with the project's strict open-notebook rule (**all failed or methodologically flawed rounds are open-sourced unedited**), `Phase 9A` (`96 B` DNA, `3,145,728` births, `786,432`-birth Island-4 3-backend `0`-diff, `30,965,760 B` `2×` 16-thread `0`-diff replays, `200.4 µs` `256`-cell `p95`, **`science_conjunction = false`, `89/92` required gates, `137/157` Holm, `6/6` `switch.cpp`**) is archived explicitly as a **negative methodological reference**, NOT as a pure-zygote graduation candidate:

1. **Empirical Non-Graduation (`spectrum 13/16`)**: Inflating single-shell caloric value (`795k–861k` vs `-3.2k` acid) revived grayscale tactile-unloading foraging (`Monochrome` `1,243,538` vs `1,597,667` Solo, $p_{\text{Holm}}=0.0866$; `1,172,309` vs `1,426,842` 4P-PVP, $p_{\text{Holm}}=0.4921$).
2. **Outer-Pool Hand-Wired Crutch Regression Exposed by `NoSigned` Ablation (`-416,186 / -178,403`)**: `phase9a` placed a hand-coded PD force-derivative/approach brake (`contacts.hpp::impulse()`) and a separate `24×6` multi-lag correlation crossbar (`terminal.hpp::Junction root`) *outside* `Cell z[CAP]`. Ablating intra-tissue per-contact signed plasticity (`NoSigned`) actually **increased** net surplus (`+416,186` Solo / `+178,403` PVP), proving that braking and pin routing had been hijacked by outer non-cellular C++ formulas rather than emerging from homogeneous `Cell` dynamics!
3. **Exam-Shaped Non-Natural Rules Rejected for `Phase 9B+`**: Reading motor command norm directly (`if (norm(u) > 128) return;` in `world2d.hpp`) and fixed mid-life surgical nerve cross-grafting (`regraft()` at tick `384`) are rejected as benchmark-tailored rules; `Phase 9B+` strips `100%` of outer-Pool controllers and exam-shaped triggers, returning to pure homogeneous `Cell` substrate + genuine Newtonian mechanics + `2×2` environment-vs-operator attribution + `≤16`-cell evolution $\rightarrow$ `16..1024`-cell out-of-scale zero-shot extrapolation.

---

## 9. `Phase 9B` (Crutch-Free `2×2` & Fixed-Periphery `≤16 → 1024`-Cell Out-of-Scale Diagnostic): Isolating the `61/61` Innate-Alignment Lottery & Four Local-Operator Deadlocks ([V5_PHASE9B_HANDOFF.md](docs/V5_PHASE9B_HANDOFF.md))

Removing `100%` of `Phase 9A`'s outer-Pool controllers (`0` `contacts.hpp`, `0` `terminal.hpp`) and exam-shaped triggers (`0` `norm(u)` reward check, `0` mid-life `regraft()`), `Phase 9B` (`6` arms × `1,048,576` = `6,291,456` Dual-GPU births at `CAP_EVO = 16`, `768` shared-island arm-gens `0`-diff across `RTX 5080`, `A100`, & C++17 CPU, `1,024`-cell `16,384`-edge 1-thread **`p95 = 740.0 µs`**, `73,246,720 B` `2×` 16-thread replays `0`-diff, **`science_conjunction_2d = false`, `17/110` required, `30/147` Holm**, external `H1/H2/H3` strictly unopened) yielded a razor-sharp clean diagnostic ([wiring.json](results/homogeneous_zygote_v5/phase9b/score/wiring.json) · [capacity.csv](results/homogeneous_zygote_v5/phase9b/score/capacity.csv) · [overview.svg](results/homogeneous_zygote_v5/phase9b/overview.svg)):

1. **`61 / 61` (`100%`) Profitable Holdout Organisms Came from Pre-Aligned Births (`0 / 3,606` Misaligned Profit!)**: Across `4,096` holdout births, all `61` profitable lives (`27/224` Solo, `34/266` 4P-PVP) occurred when the newborn's `D4` sensory & motor coordinate frames happened by `1/8` chance to be inverse-aligned, while **`0 / 3,606` misaligned bodies** achieved positive surplus (even though `1,042` wrote non-zero untied contact weights).
2. **Four Exact Mathematical Deadlocks Isolated in `phase9b` Source Code (`Phase 9C` Targets)**:
   - **Innate `+0°` Identity Bias + Open-Water Reward-Gating Chicken-and-Egg**: `receptor()` and `sum[c.quad[k]]` cancelled ($P^{-1}P = I$) with `gain = 35 + g[0]/6 + ... >= +25` permanently positive, letting `1/8` aligned births dominate selection while misaligned newborns swam *away* from food in open water (`teacher = net ≈ 0`), and `update = teacher * elig * (128+g[8]) / 33554432` truncated to `0` (`0` sub-LSB carry, missing `180°` contacts, and zero self-supervised motor-efference $\leftrightarrow$ hydrodynamic/optical re-afference Hebbian/STDP term!);
   - **Cold-Start Caloric Drought (`LearnRef` Oracle Starved to `140–340` cal!)**: Halving `UNIT` (`4,630 → 2,170`), tripling motor drag burn, and keeping `quanta = 4..5` shot noise under `16` fixed bundles left `< 1%` profitable pairs (`3–5 / 512`), collapsing statistical power;
   - **Algebraic `(54 / 13)^2 ≈ 17.25`-Cell Growth Ceiling (`kernel.hpp:264–265`)**: `enzyme <= 54` minus `13 * sqrt(p.n)` forced `drive < 0` for $n \ge 18$ at `13k`-cal shell scale, freezing mean cell count at `10.7–15.5` even when `cap = 1,024`;
   - **Linear-Spectrum Saturation under Fixed `16`-Bundle Periphery**: Static linear 6-color valence saturates at `16` peripheral cells unless higher-tier reefs require nonlinear spatiotemporal / multi-modal integration across internal interneurons.

---

## 10. `Phase 9C`: Crutch-Free Reward-Free Open-Water Body Self-Calibration (`1,021 / 1,024` Aligned, `203/332` `>=60°` Misaligned Winners), `3/3` `2×2` Orthogonal Attribution & Empirical Proof of the Reef `16`-Cell Causal Ceiling ([V5_PHASE9C_HANDOFF.md](docs/V5_PHASE9C_HANDOFF.md))

Keeping `100%` zero outer-Pool crutches (`0` `contacts.hpp`, `0` `terminal.hpp`, `0` `norm(u)` reward check, `0` mid-life `regraft()`), `Phase 9C` (`80 B` DNA, `6` arms × `98,304` = `589,824` births at `CAP_EVO = 16`, `134.4 MB` 3-backend `0`-diff private pools, `1,024`-cell `16,384`-edge **`p95 = 1.089 ms`**, `29,094,912 B` `2×` 16-thread replays `0`-diff, **`105/134` required gates, `130/171` Holm**, `science_conjunction_2d = false`, external `H1/H2/H3` strictly unopened) achieved two major scientific results ([bridge.json](results/homogeneous_zygote_v5/phase9c/development/bridge.json) · [factorial.csv](results/homogeneous_zygote_v5/phase9c/score/factorial.csv) · [capacity.csv](results/homogeneous_zygote_v5/phase9c/score/capacity.csv) · [overview.svg](results/homogeneous_zygote_v5/phase9c/overview.svg)):

1. **Pre-Reward Open-Water Body Self-Calibration Breakthrough (`embodiment 20/22`, `factorial 3/3`, `senses 7/7`, `spectrum 16/16`, `tissue 14/14`, `controls 24/24`)**:
   - Initializing `c.out` 16-contact weights to `0` with auto-shunting endplate exploration currents and coupling **2-factor predictive re-afference residuals** + **3-factor sub-LSB metabolic eligibility** inside homogeneous `Edge` contacts: on a **zero-reward open-water bench (`chem_error == 0`)**, the frozen `80 B` champion aligned **`1,021 / 1,024` (`99.7%`, `510/510` flipped-chirality, mean cosine `0.957` vs `0.000` `Fixed` / `0.000` `NoAssoc`)** continuous-angle bodies by tick 60!
   - On unseen reefs, bodies misaligned by **`>= 60°` jumped from `0` winners in `9B` to `203 / 332` (`R = 15,059`) Solo & `189 / 329` (`R = 14,720`) 4P-PVP**, and the `2×2` matrix proved clean orthogonal main + interaction effects (`W8×C8 = 0`, `W9×C8 = 0`, `W8×C9 = 7,920`, **`W9×C9 = 15,772`**, all 3 $p_{\text{Holm}}=0.00171$).
2. **Empirical Proof of the Reef `16`-Cell Causal Ceiling (`14,283 / 20,185` @ `16` $\rightarrow$ `5,967 / 9,397` @ `1,024` Despite Growing `408 / 449` Realized Cells!)**:
   - Scale-free trophic homeostasis grew `408.4` (`W3`) and `449.3` (`W4`) mean lifetime cells at `cap = 1,024` (`1,793–1,916×` active byte compression) and beat `Random-DNA / Fixed / Isolate` across all large caps (`24/24`), yet post-`16` net surplus dropped (`0/18` increments) — directly confirming our `< 7 bit` stateless Reef depth diagnosis PLUS the `BUNDLES(16) == CAP_EVO(16)` zero-interneuron training blindspot (`appose ±128` birth shock on `na == 0` cells), motivating **`Phase 10A` Tidal Porous Shallow-Water Mass-Conserved Transport World (`World-2`)**.

---

## 11. `Phase 10A`: 5-Primitive Mass-Conserved Tidal Porous Shallow-Water Transport World (`12/12` History-Horizon Gates, `1,024/1,024` Body Calibration) & Isolation of the `0 / 168,533` Zero-Weight Internal-Synapse Fixed Point ([V5_PHASE10A_HANDOFF.md](docs/V5_PHASE10A_HANDOFF.md))

Eliminating duplicate GPU island陪跑 (`29m 40s` total wall-clock, `5080` Islands `1–3` + `A100` Island `4`, `0` CPU islands, `512`-birth `0.09s` 3-backend micro-probe `0`-diff) and replacing `eat()` shell/acid micro-game state machines with the **`1,400 B` (`7 × 5` basin) strictly mass-conserved Tidal Porous Shallow-Water Transport World** ([tidal2d.hpp](homogeneous_zygote_v5/phase10a/tidal2d.hpp): `0` water/nutrient residual across `61,440` closed & `61,440` open ticks + `8,192` holdout trajectories, `79/80` physical channel-occlusion stigmergy interventions altering flow two basins downstream, **`1,024`-cell `p95 = 1.156 ms`**, `8,217,088 B` `2×` 16-thread replays `0`-diff):

1. **Pre-Evolution World Verification (`12 / 12` History-Horizon Gates) & `1,024 / 1,024` (`100%`) Open-Water Self-Calibration**:
   - Extending usable history across `H = 0 → 1 → 8 → 64 → 512` monotonically increased net surplus in `T3` & `T4` (all 12 contrasts $p_{\text{Holm}}=1.2\times 10^{-4}$, including exact mirror-fork worlds where identical instantaneous center & delayed sensory readings reversed optimal branch direction solely due to 256-tick earlier upstream pulses, [history_audit.json](results/homogeneous_zygote_v5/phase10a/history_audit.json));
   - All three evolved `80 B` genomes (`DNA_Tidal`, `DNA_Reef`, `DNA_Mixed`) aligned **`1,024 / 1,024` (`100%`, `530/530` flipped-chirality)** unknown bodies by tick 60 in zero-reward open water, and `DNA_Mixed` transferred significantly from Tidal to Reef (`11,715 / 10,536` vs `DNA_Tidal` `0 / 0`, $p_{\text{Holm}}=0.00148$).
2. **Why `16 → 1,024` Dropped (`76,889 → 63,066` / `82,083 → 68,152`, `science_conjunction_2d = false`) — Two Exact Numerical Root Causes Isolated ([diagnosis.json](results/homogeneous_zygote_v5/phase10a/score/diagnosis.json))**:
   - **`0 / 168,533` Non-Zero Internal Synapses (`w = 0` Saddle Point + `chem = 0` Pre-Accumulator Truncation)**: Initializing all internal edges to exact `w = 0` locked pure internal cells (`914–929` grown cells!) at `ac == 0` (`0/22,628,826` non-zero AC ticks $\Rightarrow$ 2-factor `err * aff == 0`), while `chem = (net*|net|/128)*(128+g[15])/98304` truncated continuous small-quantum uptake (`|net| ~ 10..60`) to **exact integer `0` (`"chemical": 0`) *before* `accumulate()`** — leaving `94.6% / 93.7%` of the `16 → 1,024` drop explained by idle tissue rent!
   - **Uniform Pre-Filled Broth (`passive drift = 69,734`) vs. Tissue Rent (`13,081`)**: Pre-filling all 35 basins (`c ≈ 580`) with strong diffusion (`g/6`) let `0`-thrust drift harvest `92%–95%` of `16`-cell surplus and capped `H512 - H1` at `+854` cal (`< 13,081` cal `1,024`-cell rent), motivating `Phase 10B`'s advection-dominated (`Pe >> 1`) sparse tidal plumes (`R(drift) == 0`, `ΔR(H512 - H1) >> ΔC_tissue`) + broken `w = 0` symmetry & un-truncated sub-LSB metabolic teaching.

---

## 12. `Phase 10B`: Advection-Dominated (`Pe > 100`) Tidal Plumes (`0` Drift, `+80k` `H512-H1`), `184,831 / 184,831` (`100%`) Live Internal Synapses, `80 B` Fixture `16 → 64 → 256` Positive Scaling & Isolation of the Straight-Corridor / `~70`-Edge Readout / Fast-Leak Membrane Ceilings ([V5_PHASE10B_HANDOFF.md](docs/V5_PHASE10B_HANDOFF.md))

Executing the two surgical fixes from `Phase 10A` under `100%` zero-duplicate Dual-GPU sharding (`327,680` unique births, `0` CPU陪跑 islands, `512`-birth 3-backend micro-probe `0`-diff, **`1,024`-cell `p95 = 1.058 ms`**, `8,432,128 B` `2×` 16-thread replays `0`-diff, **`22/46` required [up `3.1×`], `62/148` Holm [up `2.6×`]**, `science_conjunction_2d = false`, external `H1/H2/H3` strictly unopened) resolved `10A`'s deadlocks and isolated the exact ecology + readout bottlenecks for `Phase 10C` ([history_audit.json](results/homogeneous_zygote_v5/phase10b/history_audit.json) · [preflight.json](results/homogeneous_zygote_v5/phase10b/preflight.json) · [diagnosis.json](results/homogeneous_zygote_v5/phase10b/score/diagnosis.json) · [dissection.json](results/homogeneous_zygote_v5/phase10b/score/dissection.json) · [sensitivity.json](results/homogeneous_zygote_v5/phase10b/score/sensitivity.json) · [overview.svg](results/homogeneous_zygote_v5/phase10b/overview.svg)):

1. **Both `Phase 10A` Deadlocks Cured (`14/14` History Gates, `184,831 / 184,831` Live Internal Synapses, `2.63`-Cell `T0` Desert, `18/18` Large-Scale Controls, & `80 B` Fixture `16 → 64 → 256` Positive Scaling)**:
   - Dropping diffusivity `g/6 → g/512` (`Pe = 131.4 / 101.8`, `75–169`-tick pulse lag) drove **`R(H = 0 passive drift) == 0 / 0`** and lifted **`ΔR(H512 - H1) = +79,999 / +76,165` cal** (`9.31× / 8.06×` tissue rent); dynamic-change anabolism compressed `T0` barren desert mean cells from `52.63 → 2.63 / 2.17` (`100%` survival) while preserving `1,024 / 1,024` (`Tidal/Reef`) & `1,023 / 1,024` (`Mixed`) open-water self-calibration.
   - Zero-row-sum bipolar internal sprouting + un-truncated linear-quadratic sub-LSB metabolic teaching lifted terminal non-zero internal synapses from **`0 / 168,533` (`0%`) $\rightarrow$ `184,831 / 184,831` (`100%`, `>= 43,173` modified, `26.9M` contact updates)**, passed **`18 / 18`** large-scale controls vs `Random-DNA / Plasticity-Off / Isolate`, turned `T4` `Intact - Silence-Hidden` positive across all 3 out-of-scale tiers (`+1,582 / +12,297 / +6,534`), and proved in an isolated `80 B` homogeneous `Cell` realizability fixture (**not** injected into evolution) **strictly positive `16 → 64 → 256` scaling (`94,144 → 107,011 → 111,996` `T3`; `106,186 → 120,989 → 122,168` `T4`, losing `18,105 / 31,489` cal under `Silence-Hidden`, $p_{\text{Holm}}=4\times 10^{-5}$)**!
2. **Why Evolved `DNA_Tidal` Still Peaked at `8` Peripheral Cells (`179,889 @ 8 > 160,329 @ 16 → 141,189 @ 1,024`) — Three Candidate Mechanistic Hypotheses Tested Next**:
   - **Candidate A (1D Straight Central Highway `y == NY/2` + Static `s.side`, `M8 = 290,492 > M64 = 256,875`)**: Unobstructed `y == NY/2`, `t=0` pre-filled broth (`c ≈ 300`), and permanently fixed `s.side` allowed `8`-tick local reflex `M8` to capture `95%+` of food with only `4.8%–5.5%` present-vs-future branch reversals;
   - **Candidate B (Fast-Leak Bias `raw = 113 + g[30]/2`, `~70`-Edge Peripheral Readout Cap & Uniform Random Pruning)**;
   - **Candidate C (`25:1` Raw Calorie Imbalance in `Mixed` & `32`-Gen Selection Budget)**.

---

## 13. `Phase 10C`: Multi-Creek Alternating Tidal Experiment & Post-Seal Independent Audit (`106.8` Structural Feedback Edges vs. `< 1%` Per-Edge `/256` Quantization Collapse & `j == MID` Sensory-Prior Disclosure) ([V5_PHASE10C_HANDOFF.md](docs/V5_PHASE10C_HANDOFF.md))

Running `64` zero-duplicate Dual-GPU generations (`655,360` unique births, `0` CPU陪跑 islands, **`1,024`-cell `p95 = 0.997–1.091 ms`**, `17,077,248 B` `2×` 16-thread replays `0`-diff, `15,616` tidal conservation checks `0` residual, **`21/46` required, `61/148` Holm, `science_conjunction_2d = false`**, external `H1/H2/H3` strictly unopened) broke `10B`'s `~70`-edge structural feedback cap and — together with an independent post-seal code audit — exposed two decisive methodological & numerical boundaries ([diagnosis.json](results/homogeneous_zygote_v5/phase10c/score/diagnosis.json) · [sensitivity.csv](results/homogeneous_zygote_v5/phase10c/score/sensitivity.csv) · [capacity.csv](results/homogeneous_zygote_v5/phase10c/score/capacity.csv) · [overview.svg](results/homogeneous_zygote_v5/phase10c/overview.svg)):

1. **Empirical Outcomes (Separating Evolved Champions From the Hand-Configured Existence Probe)**:
   - Open-water zero-reward body calibration reached **`1,024 / 1,024` (`100%`, `495/495` flipped-chirality)** across all three evolved arms (`DNA_Tidal`, `DNA_Reef`, `DNA_Mixed`); `T0` desert averaged `5.008` cells (`128/128` survival); `674,636 / 674,636` internal-incident synapses were non-zero; competitive weak-synapse docking expanded `internal -> peripheral` feedback edges from `~70` to **`106.8 / 103.0`** (`766.9 / 691.2` multi-hop reachable interneurons); and all `6 / 6` `Intact - Silence-Hidden` mean differences were positive (`+2,646` to `+20,892` cal) though none passed Holm (`p_raw >= 0.145`).
   - Naturally evolved `DNA_Tidal` peaked at `64` cells on `T3` (`118,138 @ 8 → 137,526 @ 16 → 139,784 @ 64 → 110,428 @ 1,024`) and `8` cells on `T4` (`146,430 @ 8 → 139,301 @ 16 → 90,730 @ 1,024`), while the isolated hand-configured `80 B` probe (`feasibility.cpp`, never injected into selection) climbed `13,340 → 24,253 → 74,380 → 124,358` across `8 → 16 → 64 → 256`. Fixed `1:25` calorie conversion in `Mixed` still left `99.55%` of cumulative fitness on `Tidal`.
2. **Two Critical Post-Seal Audit Findings Driving `Phase 11A` ("World Load × Effective Brain Scale")**:
   - **Per-Edge `/ 256` Pre-Summation Integer Truncation Muted `> 99.2%` of Feedback Projections (`kernel.hpp:56, 124, 135`)**: Because `internal -> peripheral` sprouts initialize at `w = ±2, ±1` and `contacts()` quantized `drive[i] += a / 256` *per incoming synapse* before dendritic summation, **`99.23%–99.35%` (`activity = 0.77% / 0.65%`)** of feedback edges at `cap = 1,024` truncated to exact integer `0`, while `corr = x[j] * post[i] / 1024 == 0` collapsed total internal contact updates `11.5×` (`257,638 @ 16 → 22,477 @ 1,024` despite `66×` more edges)!
   - **Location-Specific Sensory Waypoint Prior Risk (`tidal2d.hpp:152–156, 187–201`) & Scalar Horizon vs. Independent State Load**: `10C`'s central basin `j == MID` included a special-case `throat()` sensory branch around `RIDGE` (`history.cpp:72` subtracting long-window $y$-mean), which is **strictly retired going forward** in favor of uniform translation/rotation-covariant local sensing across all locations, paired `old_world × old/new_kernel` attribution, multi-lineage replication, and scaling **independent coupled world states (World Load $L$)** rather than 1D temporal window length alone.

---

## 14. `Phase 11A`: $D_4$-Equivariant Multi-Solute Estuarine World, `8`-Lineage Paired `C_10c vs C_11` Attribution (`8.22% → 94.94%` Feedback Conduction vs. `162,096 → 112,764` Interference Drop) & Isolation of Weak-Contact Impedance Shock + Linear-Periphery Solvability ([V5_PHASE11A_HANDOFF.md](docs/V5_PHASE11A_HANDOFF.md))

Retiring `100%` of location-specific sensory branches (`0` `throat()`, `0` `j == MID`; exact $D_4$ 8-transform × `36,864`-step & 25-translation equivariance + `0` water and `6`-solute conservation residual across `19,070,976` holdout steps) and evolving **`8` independent zero-migration island lineages** (`491,520` unique Dual-GPU births, **`1,024`-cell `p95 = 1.104–1.111 ms`**, `26,056,704 B` `2×` 16-thread replays `0`-diff, **`20/50` required, `79/226` Holm, `science_conjunction_2d = false`**, external `H1/H2/H3` strictly unopened) produced a razor-sharp paired causal falsification ([orthogonal.csv](results/homogeneous_zygote_v5/phase11a/score/orthogonal.csv) · [common_state.csv](results/homogeneous_zygote_v5/phase11a/logs/common_state.csv) · [accounting.csv](results/homogeneous_zygote_v5/phase11a/score/accounting.csv) · [overview.svg](results/homogeneous_zygote_v5/phase11a/overview.svg)):

1. **Paired `C_10c vs C_11 vs Silence-Hidden` Falsifies Uncalibrated Feedback Amplification**:
   - On the **exact same frozen `DNA_Load`** in `L4` at `cap = 1,024` (`128` paired unseen worlds), switching from `C_10c` to `C_11` lifted active `internal -> peripheral` feedback edge-ticks from **`8.22%` to `94.94%`** ($p_{\text{Holm}}=0.00226$, contact update rate `0.824% → 27.33%`), yet **reduced net reproductive surplus from `162,096` to `112,764`** (`203,266 → 59,470` on `W10b_clean`), while **`Silence-Hidden` immediately restored `112,764 → 166,101`**!
   - Energy accounting (`189,658 @ 16 → 112,764 @ 1,024`) showed extra tissue rent was only `6,775` cal while nutritious foraging intake dropped `-80,663` cal (`basin crossings 3.18 → 1.70`; `Freeze-After-t96 = 123,460 > Intact = 112,764`; `0/8` independent lineages scaling positively across `L3/L4/L4X`). Meanwhile, independent zero-reward open-water unknown-body self-calibration remained **`1,023 / 1,024`** (`1016..1024/1024` across all `8` independent islands), and `L0` desert homeostasis averaged **`4.817` cells (`128/128` survival)**.
2. **Three Exact Algebraic & Dynamical Mechanisms Isolated for `Phase 11B`**:
   - **`8.25×` Weak-Contact Inverse-Conductance Shock (`resistance(conduct) = 1 + 160/(16+conduct)` at `kernel.hpp:151, 205`) + Unconditional 2-Factor Self-Echo**: Common-state dissection (`common_state.csv`) proved somatic summation + carry alone gently lifted feedback activity to `52.3%` (`mean_L1 = 1.84`), whereas `resistance(conduct)` amplified **unlearned newly-sprouted weak feedback contacts (`conduct = 6`) by `8×–11×`** (`mean_L1` jumped `1.84 → 15.19`) and `(c.s - y)*b.ac` drove unrewarded positive-feedback echo — demonstrating that outgoing `internal -> peripheral/motor` readouts must be born **zero-shock AMPA-silent (`w = 0`, like `c.out`)** without inverse-conductance amplification and gated by 3-factor metabolic eligibility;
   - **Odd-Linear `2D` Antisymmetric Internal-Cell Rank Collapse (`kernel.hpp:60–62, 212–218`)**: Pure internal cells lacked half-wave/threshold somatic rectification (`q(-z) = -q(z)` linear for `|z| < 1,890`), collapsing deep internal stacks into a low-rank linear operator;
   - **`1-to-1` Linear Periphery Solvability in `W11` (`tidal2d.hpp:73, 207, 239`)**: `6` solutes mapped `1-to-1` onto `6` dedicated peripheral receptor cells (`cap = 8` already holds `6` scalar valences `c.aff.w` representing the exact linear optimum $\sum_{i=0}^5 \epsilon_i \nabla c_i$ with `H=1` `178,985 > H=8..512`, needing zero hidden interneurons once `e.w` converges by `t = 96`).

---

## 15. One-Command Verification

```bash
PYTHONPATH=. python3 -B scripts/verify_release.py
PYTHONPATH=. pytest -q tests/test_release.py
```

# `gen5_homogeneous_zygote`: V5 · Phase 8B → 8B-12 — Pure Homogeneous Single-Zygote Meta-Operators (`0.40–1.55 µs` `p95`), 11-Round First-Principles Ecological Physics Calibration & Full 5-Sector 2D Continuous Foundation Positive Graduation (`science_conjunction = true`, `61/71` Holm)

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

## 6. One-Command Verification

```bash
PYTHONPATH=. python3 -B scripts/verify_release.py
PYTHONPATH=. pytest -q tests/test_release.py
```

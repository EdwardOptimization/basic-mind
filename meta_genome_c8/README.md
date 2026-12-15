# `meta_genome_c8`: Second Route `B → A` Reforge Diagnostic Milestone (`55/72` Gates, `26/27` Required Gates, `science_conjunction = false`) — Hold-Relative Anticipatory Pre-Impact Antagonist Braking (`+4,285 / +2,867` Cal, `16/16`), `6/6` Pre-Brake & Nociceptive Impact Safety Clean Sweep (`16/16`), and Exact Isolation of the `27th` PVP Sprint-Teaching Coupling (`D183–D186`)

> **Stage-3 Second Route `B → A` Bidirectional Reforge Diagnostic Milestone ([North Star 2.0 §6.1–6.2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: Triggered by 3D MuJoCo `Phase 7D-2` (`42/100 → 69/100`, where first-substep inertial travel-stop impacts caused `3` `substep-0` drawer overloads and `3` pre-unlock cup impacts, matching `c7`'s `0/4` high-speed impact nociceptive gates), `meta_genome_c8` (`156-byte` signed `int8` genome shared across `16` unified cells inside a **`2,044-byte` zero-register-spill private pool**, `c8.i8` = `16 × 156 B`) upgrades the continuous arena with **coupled inertial sliders (`1 → 3/2` mass ratio) + finite-stroke hard stops** and introduces **hold-relative anticipatory pre-impact antagonist braking + 3-tick pre-impact closing-momentum trace & climbing-fiber nociceptive teaching** (`402.65M` births in `D184`; **`74.77M` real force steps / `150.70M` positions** verified bit-for-bit across `RTX 5080`, `A100 80GB`, and 30-thread `C++17` + `128` standalone observer streams at **`0` byte differences** in `~79m`).
>
> **Audited Scientific Outcome (`55 / 72` Total Gates Passed; `26 / 27` Required Regraduation Gates Passed; `science_conjunction = false` solely on `pvp/battle/tuned`)**:
> 1. **`6/6` Pre-Impact Antagonist Braking & Nociceptive Safety Gates Passed Unanimously (`16/16` Clusters, $p_{\text{corr}} = 0.001099$)**:
>    - **`no_prebrake` causal cuts (`4/4`, `16/16` clusters)**: cutting hold-relative anticipatory pre-impact antagonist damping loses **`+4,285.25` cal/birth Solo** (`12,137.78 → 7,852.53`) and **`+2,866.65` cal/birth in 6-Player PVP** (`3,076.38 → 209.73`, survival crashing `67.76% → 10.70%`), while mid-course impact/overload damage surges by **`+2,601.36` cal Solo** and **`+992.40` cal PVP** (`0` false interventions in open forward cruise `z[0] == 116` or retreating motion across `1.18M` audited actions!).
>    - **`unbounded` nociceptive safety cuts (`2/2`, `16/16` clusters)**: turning off nociceptive climbing-fiber teaching & pain bounding increases non-terminal damage by **`+862.58` cal Solo (`1,051.24 vs 188.66`)** and **`+418.31` cal PVP (`569.56 vs 151.25`)** (plus Solo total `damage_saved` `+790.55` cal, `16/16`), closing `c7`'s `0/4` nociceptive protection gap!
> 2. **All `20/20` Core Memory, Synaptic Cut & Shifted-Origin Servo Gauge Gates Retained**:
>    - Long-corridor working memory `4/4` (`opposite_b = 57.29%` Solo / `57.34%` PVP; `per_lap` `+27.69 / +30.06 pp`), `remote_only_cut / unsynapse / mute_silent` `6/6` (`16/16`), mixed `raw_cmd_effort` `2/2` (`16/16`), and persistent-servo `servo_R`, `servo_wrong_way_force`, `damage_saved` `6/6` (`16/16`).
> 3. **Exact Mechanistic Isolation of the Single Missing `27th` Gate (`pvp/battle/tuned`: `2,701.02 vs 3,500.11` cal, [D186 Mechanism Ledger](studies/d186_coupled_slider_continuous_holdout/MECHANISM.md))**:
>    - In 4,320 paired 6-Player PVP encounters against `tuned-c8`, `c8-main` achieved **higher post-shift 4-way fork routing accuracy (`65.82% vs 63.59%`)**, yet netted less per food-dish arrival (`188.85 vs 213.22` cal, `-691.89` cal arrival-share gap) and braked `168.92 vs 117.95` ticks/life (`75.67 vs 25.91` cal mid-course injury) due to three pinpointed couplings targeted in `c9`:
>      1. `teach_impact` fired on terminal wrong-branch chemical poison walls (`1,152 / 1,844 = 62.5%` of PVP triggers) and decremented global open-corridor velocity weight `w[3]` while ratcheting `caution` (`12/16` `tuned-c8` grid winners bypassed this via `teaching = 0`);
>      2. Lateral pre-brake threshold `< 36` exceeded 4-way fork lane half-width (`15..20`), braking lateral dish sprints (`16/16` `tuned-c8` winners picked minimum `side = 12`);
>      3. Coupled free-slide strokes (`stroke < 448`, `z[0] = 54..59 < 64`) kept post-contact static `z.brake[0]` latched while `3/2` coupled-mass inertia at `LIMIT` (`86%` of remaining shocks) lacked `z[5]` reaction-load speed scaling.

---

## 1. Audited Results Summary (`D183–D186`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D183`** | [`studies/d183_anticipatory_prebrake_primitives/`](studies/d183_anticipatory_prebrake_primitives/REPORT.md) | `2,044 B` (`16`-cell policy + hold-relative anticipatory pre-brake + 3-tick pre-impact momentum trace + coupled `3/2`-mass slider & stop arena, `0`-spill CUDA kernel) body & `156 B` DNA. | **`158/158`** C++17 + ASan/UBSan assertions (`128/128` 4-segment tail & `32/32` post-3rd-shift mixed-actuator accuracy, coasting-crash vs active counter-brake stop proof, `0` open-cruise false interventions). |
| **`D184`** | [`studies/d184_coupled_slider_pvp_evolution/`](studies/d184_coupled_slider_pvp_evolution/REPORT.md) | True-parallel dual-GPU evolution (`84` lineages `5080` + `44` `A100` + `4` C++17 canaries) across `128` lineages × `256` gens (**`402.65M` births** in 4-player coupled-slider PVP; sole fitness $R$). | `1,024` canary gens `0` diffs; `32,768` generational parentages verified; reveals `z[0] < 64` coupled-stroke static-brake drag (`unload_x` `18.19/96` PVP vs `92.38/96` `private`, [AXES.md](studies/d184_coupled_slider_pvp_evolution/AXES.md)). |
| **`D185`** | [`studies/d185_calibration_observer/`](studies/d185_calibration_observer/REPORT.md) | Balanced `32,768`-genome grid sweep per founder (`33.55M` births, `16 × 2,048` balanced rows across 4 new pre-brake loci); freezes `c8.i8` (`2,496 B`), `FROZEN.json`, and standalone C++17 observer (`cmg8_shadow.py`). | Freezes `16 × 10 × 156 B` deployment bank and standalone C++17 observer (`64` dev streams, `0` diffs) prior to generating `D186` holdout terrain. |
| **`D186`** | [`studies/d186_coupled_slider_continuous_holdout/`](studies/d186_coupled_slider_continuous_holdout/REPORT.md) | **Zero-shot 4-way coupled-slider mixed-actuator holdout** (`7,152` worlds, `6.01B` positions / `2.91B` real actions, **`74.77M` force steps** C++17 full-pool checks + `128` observer streams `0` diffs). | **`55/72` total gates (`26/27` required; `science_conjunction = false`)**: **`6/6` pre-brake & pain safety gates `16/16` clusters ($p_{\text{corr}}=0.001099$)**, **`opposite_b = 57.29% / 57.34%`**, `4/4` memory & `6/6` servo gauge passed; isolates `pvp/tuned` (`2,701 vs 3,500`) sprint-teaching coupling for `c9`. |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run standalone C++17 continuous observer replay + D183 158-assertion pre-brake suite + D186 26/27 ledger audit:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone continuous observer directly (Python stdlib + C++17 only):
python3 -I -B observer/cmg8_shadow.py
```

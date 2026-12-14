# `meta_genome_c6`: Route `B → A` Reforge Round 2 — Context-Isolated Satisfaction, Directional Axial/Transverse Unloading (`5/6` Servo Gauge Gates + Solo Servo `damage_saved` PASS), `30.20×` 6-Player PVP Victory, and Honest Anti-Divisive Slope & Brake-Holdover Diagnostic (`D175–D178`)

> **Stage-3 Route `B → A` Bidirectional Reforge Round 2 ([North Star 2.0 §6.2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_c6` (`152-byte` signed `int8` genome shared across `16` unified cells inside a **`2,036-byte` zero-register-spill private pool**, `c6.i8` = `16 × 152 B`) upgrades `c5` with **4D Walsh context-isolated satisfaction gating**, **zero-cancellation signed-effort sign fallback (`7/7` zero-sum traces recovered, `0/3,153` zero negative traces)**, **front-vs-side proprioceptively decoupled axial/transverse unloading**, and **quartic kinematic-surprise hold adaptation** (`402.65M` births in `D176`; **`70.04M` real force steps / `143.01M` positions** verified bit-for-bit across `RTX 5080`, `A100 80GB`, and 30-thread `C++17` + `128` standalone observer streams at **`0` byte differences** in `~73m`).
>
> **Audited Scientific Outcome (`50 / 68` pre-registered gates passed — Advancing from `47/68`, Passing `5/6` Persistent-Servo Gauge Gates & `30.20×` PVP Victory, `3` Gates Short of Full Regraduation)**:
> 1. **Solo Persistent-Servo `damage_saved` PASSED (`5/6` Servo Gauge Gates) + `30.20×` 6-Player Mixed-Actuator PVP Victory**:
>    - **Persistent-Servo Gauge Invariance (`5/6` passed)**: Solo persistent-servo non-terminal damage drops **`38.8%` from `95.13 → 58.21` cal/birth (`+36.92` cal saved, `14/16` clusters, $p_{\text{corr}} = 0.006226$ — PASSED!)**, while 6-Player PVP persistent-servo damage drops **`40.1%` on mean from `96.54 → 57.78` cal/birth (`+38.76` cal saved, `13/16` clusters; rate `-33.69` + severity `-22.31` cal, missing 68-way Bonferroni $p_{\text{corr}} = 0.4296$ solely due to Cluster 11 `rail` overpressure)**! Passes `servo_R` (**`+4,947.26 / +2,825.36` cal**, `16/16`), `servo_wrong_way_force` (**`242.16 → 56.09` / `225.62 → 52.77`**, `16/16`), `raw_cmd_effort` (**`+3,290.41 / +1,897.56` cal**, `16/16`), `no_relax` in BOTH arenas (`+1,450.20 / +1,265.73` cal), and `mid_damage_saved` in BOTH arenas (`+65.10 / +36.33` cal)!
>    - **Steps `2–4` Post-Shift Servo Hold Error Slashed to `10.57 / 10.56` (`84.5 → 10.6` in 1–3 steps)** with `< 0.80` steady-state direct-force step jitter, and **`7 / 7` zero-sum band cancellations** recover real policy updates (`0 / 3,153` zero negative traces).
>    - **6-Player Mixed-Actuator PVP**: `c6-main` defeats `tuned-c6` **`30.20×` (`4,600.48 vs 152.36` cal/birth, `16/16`, $p_{\text{corr}} = 0.001038$; note `D177` manual grid covered `80..112/96` axial brake)** alongside `unicell`, `nosynapse`, `nodiff` (both Solo & PVP!), `blank`, and `sham` (`11/14` opponent gates), and passes **`6/6` synaptic/silent working-memory cuts** (`remote_only_cut`: `+7,232 / +3,941` cal; `unsynapse`: `+7,228 / +3,939` cal; `mute_silent`: `+6,704 / +3,558` cal).
> 2. **Exact Mechanistic Isolation of the Final `3` Regraduation Gaps Motivating `c7` ([D178 Mechanism](studies/d178_mixed_actuator_continuous_holdout/MECHANISM.md) & [Details](studies/d178_mixed_actuator_continuous_holdout/DETAILS.md))**:
>    - **Why `opposite_b` (`52.79%` Solo `11/16`; `53.94%` PVP `12/16`) failed in Clusters `6, 9, 11, 12, 15` despite `100%` (`48,083/48,083`) PVP distant-cue readout**: ① Every single passing cluster (`11/11`, plus `11/11` in `c5` = **`22/22`**) evolved positive divisive size-normalizing inhibition `y_slope ∈ [+41, +48]`, whereas **all `5/5` failing clusters (`y_slope = -37, -26, +17, +7, -18`)** fell into an **anti-divisive `y_slope < 0` + high `open_amp` sign-epistasis valley** (where negative inhibitory conductance violates Dale's Law, slamming outer `+3 ↔ -3` while freezing inner `±1` at `1` LSB: post-wrong-wall revisit accuracy **`145/545 = 26.6%` & `27/163 = 16.6%`** vs `95.9%` after food!); ② because terminal `commit()` occurs `~10` ticks outside the `c` band (`priorctx[0] == 0`), `z.ctxv` never subtracted its own trace prediction `pred_ctx`, saturating `local_value` to `+30,000` so `72.8%` (`1,270/1,745`) of wrong-wall revisits remained `local_value >= threshold`.
>    - **Why `15/16` PVP champions still chose `16/96` axial brake while `16/16` `private` champions evolved `~71/96` ([D176 AXES.md](studies/d176_mixed_actuator_pvp_evolution/AXES.md))**: When `lip` or `rail` opened, `z.brake[0]` stored on the contact tick remained active for `2–3` open-corridor ticks **after front clearance `z[0]` had already jumped to `116` (wide open!)**, taxing PVP sprint launches from `vx = 0`. Both defects are cleanly fixed in `c7` (`D179–D182`).

---

## 1. Audited Results Summary (`D175–D178`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D175`** | [`studies/d175_isolated_directional_primitives/`](studies/d175_isolated_directional_primitives/REPORT.md) | `2,036 B` (`16`-cell continuous `8D -> 2D` policy + Walsh-isolated satisfaction + zero-sum sign fallback + directional front/side unloading + quartic surprise hold adaptation, `0`-spill CUDA kernel) body & `152 B` DNA. | **`122/122`** C++17 + ASan/UBSan assertions (`z.bias = -800` zero reopen on solved quadrants, `+92 -> -92` 1-step nominal catch `-91`, directional front-vs-side isolation, **`127/128` 4-segment tail & `32/32` post-3rd-shift accuracy**). |
| **`D176`** | [`studies/d176_mixed_actuator_pvp_evolution/`](studies/d176_mixed_actuator_pvp_evolution/REPORT.md) | True-parallel dual-GPU evolution (`84` lineages `5080` + `44` `A100` + `4` C++17 canaries) across `128` lineages × `256` gens (**`402.65M` births** in 4-player mixed-actuator PVP; sole fitness $R$). | `1,024` canary gens `0` diffs; isolates `main` PVP (`16.06/96`, `15/16` at floor) vs `private` (`71.38/96`, `0/16` at floor) axial-brake selection differential ([AXES.md](studies/d176_mixed_actuator_pvp_evolution/AXES.md)). |
| **`D177`** | [`studies/d177_calibration_observer/`](studies/d177_calibration_observer/REPORT.md) | Parallel `32,768`-genome grid sweep per founder (`33.55M` births); freezes `c6.i8` (`2,432 B`), `FROZEN.json`, and zero-dependency C++17 observer (`cmg6_shadow.py`). | Freezes `16 × 10 × 152 B` deployment bank and standalone C++17 observer (`64` dev streams + tamper rejections, `0` diffs) prior to generating `D178` holdout terrain. |
| **`D178`** | [`studies/d178_mixed_actuator_continuous_holdout/`](studies/d178_mixed_actuator_continuous_holdout/REPORT.md) | **Zero-shot 4-way mixed-actuator continuous holdout** (`7,152` worlds, `5.70B` positions / `2.71B` real actions, **`70.04M` force steps** C++17 full-pool checks + `128` observer streams `0` diffs). | **Passes `50/68` gates (`~73m` runtime)**: **Solo servo `damage_saved` PASS (`95.13 -> 58.21` cal, $p_{\text{corr}}=0.00623$)**, PVP servo `-38.76` cal mean (`13/16`), **`30.20×` PVP vs `tuned-c6`**, `6/6` memory-cut ablations; isolates Dale's-Law `y_slope` & post-door `z[0]` release for `c7`. |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run standalone C++17 continuous observer replay + D175 122-assertion directional gauge-invariance suite + D178 ledger audit:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone continuous observer directly (Python stdlib + C++17 only):
python3 -I -B observer/cmg6_shadow.py
```

# `meta_genome_c3`: Spontaneous 2-Cell Continuous Long-Corridor Working Memory (`4/4` Memory Gates), Refractory Single-Latch Recruitment, and Asymmetric Rectifier Post-Error Diagnostic (`D163–D166`)

> **Stage-3 Continuous Working-Memory Breakthrough ([North Star 2.0 §6.1–6.2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_c3` (`144-byte` signed `int8` genome shared across up to `16` unified cells inside a **`1,964-byte` zero-register-spill private pool**, `c3.i8` = `16 × 144 B`) upgrades `c2`'s binary Y-fork and single-product term to a **`4`-lane continuous physical fan-out (`24` permutations, `108+` cal wrong-chamber impact loss)**, **innate sensory-modality separation** (`z[0..5]` local rangefinder/velocity/tactile vs `z[6..7]` continuous beacon channels), **refractory single-latch silent recruitment**, and a **complete 3-feature Walsh-Hadamard basis $\boldsymbol{\phi} = [r, l, r \cdot l / 64]$** with `int16` delayed eligibility traces (`402.65M` births in `D164`; `57.52M` real force steps / `112.26M` positions verified bit-for-bit across `RTX 5080`, `A100 80GB`, and 30-thread `C++17` + `128` standalone observer streams at **`0` byte differences** in `~72m`).
>
> **Audited Scientific Outcome (`35 / 50` pre-registered gates passed — jumping `5×` from `c2`'s `7 / 48`)**:
> 1. **`4 / 4` Long-Corridor Continuous Working Memory Gates PASSED Under Zero Outer-Loop KPIs**:
>    - Selected **solely** by net lifetime reproductive calorie surplus $R = \max(E_{\text{end}} - E_0, 0)$, all `16` independent Darwinian lineages spontaneously grow a **lean `2`-cell working-memory circuit** (**`1.000` continuous motor cell + `1.024 / 1.012` silent interneuron + `1.022 / 1.012` live synapse** across `99.85% / 100.00%` of post-shift ticks; `cue_split_chance` driven from `0.247 -> 0.867` by `+1.542` positive Darwinian selection).
>    - Across **`45.3` / `45.0` blank corridor steps** (up to `67` steps, **`99.79% / 99.91%` retention**, **`99.99% / 100.00%` readout**) plus **`10.2` zero-cue post-`c` flight steps**, `c3-main` passes fixed-`c` opposite-`b` pairing in **both Solo (`54.22%`, $p_{\text{corr}} = 0.0351$, climbing online from `37.47% -> 76.44%`)** and **6-Player Continuous PVP (`56.38%`, $p_{\text{corr}} = 0.00153$, climbing online from `39.75% -> 80.77%`)**!
>    - Selectively cutting only the incoming distant & product terms (`remote_only_cut`, keeping local `c` and base `8D` motor policy intact) slashes per-planned-lap success by **`-29.02 pp` Solo (`50.52% -> 21.51%`, `-9,086.01` cal, `16/16`, $p_{\text{corr}} = 0.000763$)** and **`-30.81 pp` PVP (`43.83% -> 13.02%`, `-3,109.69` cal, `16/16`, $p_{\text{corr}} = 0.000763$)**.
> 2. **42×–45× 6-Player PVP Victory Over Memoryless `unicell-evo` & `nosynapse-evo` + Causal Proof of GRN, Refractory Recruitment, Delayed Traces & Dual Apoptosis**:
>    - `c3-main` crushes independently evolved **`unicell-evo` (`11,650 vs 1,433` Solo; `3,639 vs 80` PVP — `45×`)** and **`nosynapse-evo` (`11,650 vs 1,338` Solo; `3,657 vs 86` PVP — `42×`)** (`16/16`, $p_{\text{corr}} = 0.000763$), beats `nodiff-evo` in Solo (`+2,710` cal, $p_{\text{corr}} = 0.0206$), passes **`flatten_grn` in both arenas (`+6,503 / +2,464` cal, `16/16`)**, **`no_refractory` (`1.02 -> 11.24` silent cells, `+1,836 / +961` cal)**, **`instant` (`+2,526 / +899` cal)**, and **`5/6` structural scaling & dual cell+edge apoptosis (`1,501 / 1,501` `100%` shrink `2.02 -> 1.00` cells & `1.02 -> 0.00` edges, `+69.5` cal)**.
> 3. **Honest Post-Error & Asymmetric Eligibility Diagnostic Against `tuned-c3` ([D166 Mechanism Ledger](studies/d166_four_way_continuous_holdout/MECHANISM.md))**:
>    - While `c3-main` actually harvests **`+116.5` cal more food** than `tuned-c3` in 6-Player PVP (`20.47% vs 31.35%` empty bowls), extra wrong-wall impacts (`-259.8` cal) and shear-latch stall work (`-164.4` cal) leave `c3-main` trailing `tuned-c3` (`3,023 vs 3,468` PVP; `11,650 vs 16,083` Solo).
>    - Trace-level inspection pinpoints the root cause: `c3-main` repeats its previous wrong branch **`225 / 1,756` times (`12.81%`) vs `19 / 1,756` (`1.08%`)**—with **`196 / 1,013` repeats concentrated in positive-$y$ lanes vs `29 / 743` in negative-$y$ lanes** (`58 / 225` zero gain updates), and **`16/16` evolved champions driving `td_plus -> 1–2`**—exposing a half-wave rectifier (`max(pulse, 0)`) directional dead zone + un-accumulated integer actor truncation in `brain.h`, directly motivating odd-symmetric signed-effort eligibility & sub-LSB actor carry in `c4`.

---

## 1. Audited Results Summary (`D163–D166`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D163`** | [`studies/d163_four_way_walsh_primitives/`](studies/d163_four_way_walsh_primitives/REPORT.md) | `1,964 B` (`16`-cell continuous `8D -> 2D` policy + 3-feature Walsh-Hadamard basis `[r, l, r*l/64]` + refractory silent recruitment, `0`-spill CUDA kernel) body, `144 B` DNA, modality-separated beacons (`z[6..7]`), and 4-lane physical splitter. | **`70/70`** C++17 + ASan/UBSan assertions (**`32/32` final-8-lap 4-way accuracy** across `>= 39` blank corridor + `>= 7` zero-cue post-`c` flight steps & `3` full 4-lane permutations; drops to `10/32` when silent source or delayed trace is cut). |
| **`D164`** | [`studies/d164_four_way_pvp_evolution/`](studies/d164_four_way_pvp_evolution/REPORT.md) | True-parallel dual-GPU evolution (`84` lineages `5080` + `44` `A100` + `4` C++17 canaries) across `128` lineages × `256` gens (**`402.65M` births** in 4-player continuous PVP; sole fitness $R$). | `1,024` canary gens `0` diffs; positive Darwinian selection drives `cue_split_chance` **`0.247 -> 0.867`** (`+1.542` parent selection) and `salient_growth` `19.4 -> 44.5`, stabilizing `1` motor + `1` silent cell + `1` synapse across `16/16` clusters. |
| **`D165`** | [`studies/d165_calibration_observer/`](studies/d165_calibration_observer/REPORT.md) | Parallel `32,768`-genome grid sweep per founder (`33.55M` births) across solo + 4-player continuous PVP; freezes `c3.i8` (`2,304 B`), `FROZEN.json`, and zero-dependency C++17 observer (`cmg3_shadow.py`). | Freezes `16 × 10 × 144 B` deployment bank (`218.75M` winner/fixture force steps re-verified `0` diffs) and standalone C++17 observer (`64` dev streams + `8` tamper rejections, `0` diffs) prior to generating `D166` terrain. |
| **`D166`** | [`studies/d166_four_way_continuous_holdout/`](studies/d166_four_way_continuous_holdout/REPORT.md) | **Zero-shot 4-way continuous inertial/viscous/shear-latch + `45`-step corridor + `10`-step post-`c` flight holdout** (`7,152` worlds, `4.45B` positions / `2.24B` real actions, `57.52M` force steps C++17 full-pool checks + `128` observer streams `0` diffs). | **Passes `35/50` gates (`~72m` runtime, `4/4` memory gates)**: **`opposite_b = 54.22%` ($p_{\text{corr}}=0.0351$, `-> 76.4%`) Solo & `56.38%` ($p_{\text{corr}}=0.00153$, `-> 80.8%`) PVP**; **`remote_only_cut` `+9,086 / +3,110` cal (`16/16`)**; crushes `unicell` (`45×`) & `nosynapse` (`42×`) in PVP; isolates positive-$y$ rectifier dead zone vs `tuned-c3`. |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run standalone C++17 continuous observer replay + D163 70-assertion 4-way physics & Walsh-Hadamard working-memory suite + D166 ledger audit:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone continuous observer directly (Python stdlib + C++17 only):
python3 -I -B observer/cmg3_shadow.py
```

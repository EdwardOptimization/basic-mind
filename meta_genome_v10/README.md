# `meta_genome_v10`: Homeostatic Forgetting, Pain-Bounded TD, 6-Player PVP Victory Over Hand-Tuned `tuned-v10`, and the 20-Cell Cranial-Capacity Allocation Law (`D151–D154` · 2D Stage-2 Finale)

> **Stage-2 2D Discrete Decathlon Finale ([North Star 2.0 §5.1 Stage 2 → Stage 3](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_v10` (`120-byte` signed `int8` genome shared across up to `20 × 94 B` cells inside a **`1,920-byte` zero-register-spill unified private pool**, `v10.i8` = `16 × 120 B`) completes `D151–D154` in **`57m 13s`** (`402.65M` scored births in `D152`; `79.85M × 1,920 B` 30-thread C++17 holdout checks + `128` standalone observer streams at **`0` byte differences** across `4.23B` total `D154` positions).
>
> **Audited Scientific Outcome (`25 / 62` pre-registered gates passed; `6 / 6` structural & dual-recycling gates)**:
> 1. **Four Milestone Achievements Closing the 2D Discrete Fast Track**:
>    - **Beats Hand-Tuned `32,768`-Grid Champion `tuned-v10` on Mean Surplus in BOTH Arenas, Passing Strict 62-Way Bonferroni Significance in 6-Player PVP ($p_{\text{corr}} = 0.0473$)**: `v10-main` scores **`10,303.46 vs 8,970.54` (`+1,332.92` cal/life, `13/16` clusters, simultaneous lower bound `+298.50 > 0`, $p_{\text{corr}} = 0.047302 \le 0.05$)** in 6-Player PVP (**`13.5×`** `v9`), and leads on Solo mean (**`29,041.76 vs 28,338.66`, `+703.10` cal/life**, **`12.6×`** `v9`), out-earning `tuned-v10` after the first rule shift across all 6 panels (`+1,496.62` Solo / `+1,551.97` PVP).
>    - **De-Heuristicized Homeostatic Forgetting + Pain-Bounded TD Eliminate Wall Deadlocks & Harm Inflation (`16/16` Clusters, $p_{\text{corr}} = 0.000946$)**: Removing `v9`'s hand-coded `q >= -48` exploration clamp in favor of gene-governed homeostatic relaxation of unselected negative valuations + cumulative block costs slashes post-shift wall-bump rate from **`62.66% / 62.40%` (`v9`) -> `11.37% / 11.59%` (`v10`)** and same-wall repeats from **`89.28% / 88.88% -> 6.52% / 6.61%`** (`0` 56-tick wall locks, max streak `7` ticks; `no_relax` ablation restores `43,869 / 31,899` 56-tick bouts and drops $R$ by **`-21,997.5` / `-8,587.2` cal**!). Immediate pain-bounded `HARM` credit eliminates **100% (`0 / 484,396`)** of post-injury value inflations (`unbounded` ablation costs **`-10,612.3` / `-3,882.3` cal**), raising lifetime survival from `47.94% / 17.96%` -> **`90.54% / 52.99%`**.
>    - **First Positive Causal Pass for GRN Differentiation (`flatten_grn`) in 6-Player PVP ($p_{\text{corr}} = 0.0208$)**: Same-history GRN flattening reduces 6-player PVP surplus by **`-440.67` cal/life** (`12/16` clusters, simultaneous lower bound `+138.63 > 0`), alongside significant lifelong mitosis (`stop`: `+912.0` PVP, $p_{\text{corr}}=0.0132$), multi-cell coordination (`lone`: `+16,232.8` / `+8,555.4`), TD bootstrapping (`no_bootstrap`: `+15,221.8` / `+7,458.0`), self-echo cut (`echo`: `+16,593.1` / `+6,156.1`), `0 / 64` zero payload masks, and **`6 / 6` structural growth (`1.0 -> 19.29` cells, `0 -> 15.01` edges) & `complex -> comfort` dual recycling (`6,590` cell apoptoses + `5,466` edge snips, `+111.3 B` body + `+8.9 B` edges saved, `+45.04` cal)**.
> 2. **The `v9` vs. `v10` Cranial-Capacity Allocation Law Behind `opposite_b = 25.9%` ([D154 Mechanism Ledger](studies/d154_five_layer_holdout/MECHANISM.md))**:
>    - Inside a fixed `CAP = 20`-cell (`1,920 B` register-resident) pool where **1 cell = 1 discrete `8-bit` surface template (`skin`) + 1 `6`-action table**, `v9` (`11`-node ponds) spared `4.6–4.9` cells for silent memory interneurons (winning `nosynapse` + `singlespine` + `POOL_CTX` in both arenas, while starving `48`-node motor coverage), whereas `v10` (`28–40`-node multi-room ponds) shifted `motor` bias from `-35` to **`+18.44`**, filling **`19.28 / 20` slots (`85.4%` pool-full)** with motor specialists to beat `tuned-v10`—leaving only `0.11` silent cells (`96%` of `b` departures had `0` silent cells available). This cleanly establishes the representational ceiling of localist `8-bit` 1-room-per-cell tables and motivates **Stage 3 distributed continuous-vector multicellular genomes**.

---

## 1. Audited Results Summary (`D151–D154`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D151`** | [`studies/d151_homeostatic_pain_bounded_primitives/`](studies/d151_homeostatic_pain_bounded_primitives/REPORT.md) | `1,920 B` (`20 × 94 B` cell, `0`-spill CUDA kernel) body, `120 B` DNA, removal of `-48` exploration clamp, homeostatic unselected-negative relaxation, pain-bounded `HARM` settlement, refractory silent latches, and `28–40`-node ponds. | **`116/116`** C++17 + ASan/UBSan assertions (`[-307,-41,-265,...]` 5-bump unlock, `Q=4245 -> -1498` toxin drop, `35`-step corridor clutter immunity + `3`-permutation `b XOR c`); `1.55M × 1,920 B` dual-GPU/C++17 checks (`0` diffs). |
| **`D152`** | [`studies/d152_multiroom_pvp_evolution/`](studies/d152_multiroom_pvp_evolution/REPORT.md) | True-parallel dual-GPU evolution (`84` lineages `5080` + `44` `A100` + `4` C++17 canaries) across `128` lineages × `256` gens (**`402.65M` births** in `28–40`-node + `20–35`-step corridor 4-player PVP; sole fitness $R$). | `1,024` canary gens `0` diffs; **`0 / 64` zero payload masks** preserved; multi-room pressure drives `motor` bias `-1.56 -> +18.44` and homeostatic relaxation numerator `48.2 -> 94.1`. |
| **`D153`** | [`studies/d153_calibration_observer/`](studies/d153_calibration_observer/REPORT.md) | Parallel `32,768`-genome grid sweep per founder (`33.55M` births) across solo + 4-player PVP; freezes `v10.i8` (`1,920 B`), `FROZEN.json`, and zero-dependency C++17 observer (`mg10_shadow.py`). | Freezes `16 × 10 × 120 B` deployment bank and standalone C++17 contact observer (`0` diffs) prior to writing `D154` holdout terrain. |
| **`D154`** | [`studies/d154_five_layer_holdout/`](studies/d154_five_layer_holdout/REPORT.md) | **Zero-shot 5-layer `27–51`-tick corridor + dual-latch + `b ⊕ c` holdout** (`7,152` worlds, `4.23B` positions, `79.85M × 1,920 B` 30-thread C++17 checks + `49` cross-card block checks + `128` observer streams `0` diffs). | **Passes `25/62` gates (`57m 13s` runtime)**: **beats `tuned-v10` in 6-Player PVP (`10,303 vs 8,971`, $p_{\text{corr}}=0.0473$) & leads Solo mean (`29,042 vs 28,339`)**, slashes wall-bumping **`62.6% -> 11.4%`** (`+21,998 / +8,587` cal), zeroes harm inflation (`0/484,396`), passes PVP `flatten_grn` (`+441`, $p_{\text{corr}}=0.0208$), and reveals the 20-cell motor-vs-silent capacity trade-off (`19.3` motor vs `0.11` silent cells). |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run standalone C++17 observer replay + D151 116-assertion unit suite + D154 world & 33-step dual-spine XOR readout checks:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone observer directly (Python stdlib + C++17 only):
python3 -I -B observer/mg10_shadow.py
```

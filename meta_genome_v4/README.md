# `meta_genome_v4`: Single-Zygote Multicellular Mitosis, Adaptive Apoptosis & Preplay Survival (`D127–D130`)

> **Evolutionary Milestone ([North Star 2.0 §5.1 Stage 2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_v4` (`304-byte` signed `int8` genome shared identically by every living cell inside a `2,040-byte` unified tissue pool of up to `44 × 40 B` cells, `v4.i8` = `16 × 304 B`) **dismantles fixed layer/role slot quotas**: every organism is born as **a single `1`-cell zygote** with zero inherited memory, zero cell-count reward, and zero lookahead KPI—selected solely by lifetime net reproductive energy surplus $R = \max(E_{\text{end}} - 720, 0)$ across **`1.07 billion` births (`986.65 billion` charged ticks / `386.62 billion` actions)** (`D128`).
>
> Tested zero-shot on **`17,920` unseen four-layer dual-hidden-latch worlds** (`557,056` births, `2.07 billion` ticks, `4.22 TB` of `2,040 B` tissue-pool states verified at `0` byte mismatches across `RTX 5080`, `A100-SXM4-40GB`, and independent 30-thread / 12-thread C++17 scalar witnesses, `D130`), `meta_genome_v4` passes **`18 / 22` pre-registered family-wise-corrected hypothesis gates ($p_{\text{corr}} \le 0.0369$, `16/16` clusters at $p_{\text{corr}} = 0.000336$ on 16 gates)** while cleanly isolating the next structural bottleneck for `Meta-Genome v5`:
> 1. **Out-of-Distribution Multicellular Growth & Adaptive Apoptosis (`16/16` clusters, $p_{\text{corr}} = 0.000336$)**: Trained only on 1–2 layer worlds (`~5–9` cells), the 1-cell zygote spontaneously scales to **`25.34` cells (solo) / `25.03` cells (6-player PVP)** in unseen 4-layer relay worlds (`+24.13` cells over `1.00`-cell comfort habitats), crushes evolved single-cell specialists (`unicell-evo`: **`18,735.9 vs 10.8` cal, `89.02% vs 0.18%` 6-player PVP survival**), requires **lifelong post-bout mitosis** (`+26,809.5` solo / `+18,692.7` PVP over freezing mitosis after Bout 1), and **actively prunes `42,062` cells (`24.76 -> 13.64` cells, saving `423.7 B` and gaining `+324.5` cal $R$)** when switched mid-life from 4-layer complexity to comfort.
> 2. **1-Step Internal Mental Preplay & Anti-Involution Empty-Plate Observability (`16/16` clusters, $p_{\text{corr}} = 0.000336$)**: Unlike `v3-main` where blind `y = 0` preemption suppressed cortical growth, observable empty-plate receipts (`0` calories without false-negative memory corruption across `7,023 / 7,026` matched preemptions) + early yolk synthesis buffering allow PVP champions to retain **paid 1-step internal preplay** (`6.47M` solo / `4.23M` PVP post-shift reroutes; ablating preplay drops $R$ by **`-19,692.3` solo / `-16,063.4` PVP** and saves `2,084` PVP lives).
> 3. **Honest Dual-Arena Ceiling & Flat-Directory Wiring Diagnosis (`4` failed gates -> `Meta-Genome v5`)**: `v4-main` achieves **`+15.68 pp` higher 6-player PVP survival (`89.02% vs 73.34%`)** and faster contested arrivals (`+933.3` cal) than the `65,536`-grid joint rule baseline (`tuned-v4`), and beats `tuned-v4` `16/16` on 1–2 layer dev PVP (`+792.6` cal, `D129`), yet trails `tuned-v4` on unseen 4-layer dual-latch total $R$ (`-12,236.8` solo `0/16`; `-2,157.0` 6-player PVP `4/16`, `6/8` dual-arena gates) because **`v4`'s single-parent-pointer direct wiring contributes almost nothing (`+174.1` solo / `+154.3` PVP, non-significant)**—revealing that 1–2 layer training bred a **flat 25-cell sensory directory queried by 1-step preplay (`69.25%` safe shallow poor-plate bias)** rather than deep multi-hop synaptic chains (`1.89 vs 9.21` 4-layer rich-gate unlocks / 100 bouts).

---

## 1. Audited Results Summary (`D127–D130`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D127`** | [`studies/d127_zygote_primitives/`](studies/d127_zygote_primitives/REPORT.md) | `1`-cell zygote birth in a `2,040 B` (`44 × 40 B` cell) unified pool, `304 B` 12-head genome, real-step earliest-arrival ration partitioning with observable empty plates, early yolk synthesis credit (up to 8 divisions in ticks `<= 128`), and apoptosis slot recycling. | **`22/22`** C++17 + ASan/UBSan primitive unit tests; **`2.21 GB`** pool bytes & **`69.2M`** event fields bit-exact (`0` diffs) across `RTX 5080` (`1.29B–1.45B` moves/s) & `A100` (`0.79B` moves/s). |
| **`D128`** | [`studies/d128_zygote_pvp_evolution/`](studies/d128_zygote_pvp_evolution/REPORT.md) | `128` paired lineages (`16` founders × `8` institutional conditions: `main`, `sham`, `unicell`, `private`, `blind`, `dry`, `both`, `nonplan`) × `256` generations (**`1.07B` births, `386.62B` actions**; sole fitness $R$). | **`32,768/32,768`** generation SHA-256 digests & **`1,152/1,152`** arrays bit-identical across dual GPUs + 30-thread C++17 replay. First-opportunity mitosis rises `47.5% -> 100%` (`4,096/4,096`); `0` empty-plate negative corruptions across `16,439` late arrivals (vs `18,623` in `blind`). |
| **`D129`** | [`studies/d129_calibration_observer/`](studies/d129_calibration_observer/REPORT.md) | Sweeps `65,536` `304 B` hand-parameterized genomes (`134.2M` candidate births) across solo + 4-player PVP to freeze `tuned-v4` and zero-dependency C++17 observer (`mg4_shadow.py`) prior to implementing `D130`. | On unseen 1–2 layer 4-player PVP dev worlds, **`v4-main` (`4,654.65`) beats `tuned-v4` (`3,862.09`, `+792.56` cal) across `16/16` clusters** (`unicell`: `409.53`); observer verifies **`268.4M` ticks × `2,040 B`** at `0` diffs. |
| **`D130`** | [`studies/d130_four_layer_pvp_holdout/`](studies/d130_four_layer_pvp_holdout/REPORT.md) | **Zero-shot 1–2 layer -> 4-layer dual-hidden-latch + history-switch transfer** across solo & **6-player seat-rotated PVP** (`ABA`, `ABABABA`, `ABC`) + complex-to-comfort pruning (`557,056` births, `2.07B` ticks, `4.22 TB` pool bytes `0` mismatches). | **Passes `18/22` hypothesis gates** (`6/8` dual-arena): **lifelong mitosis (`+26,809` / `+18,693`)**, **multicellular capacity (`+21,911` / `+16,067`)**, **1-step preplay (`+19,692` / `+16,063`)**, **OOD growth (`+24.13` cells)**, and **apoptosis economy (`+423.7 B`, `+324.5` cal)** all pass `16/16` ($p_{\text{corr}}=0.000336$); **direct parent-pointer wiring (`unwire`) and 4-layer `tuned-v4` total $R$ fail**, motivating **`Meta-Genome v5` chemical receptor/ligand synaptogenesis**. |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run 128-history (131,072 x 2,296B) standalone observer + D130 4-layer trace replay + D127 22-suite C++17 zygote unit tests:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone observer directly (Python stdlib + C++17 only):
python3 -I -B observer/mg4_shadow.py
```

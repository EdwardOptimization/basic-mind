# `meta_genome_v9`: Shared-Trunk Zero-Sum Context Residuals, `0/64` Zero-Mask Reversal, Dual-Arena `nosynapse` & `singlespine` Victory, and Wall-Deadlock / Scale-Aliasing Diagnostics (`D147–D150`)

> **Major Mechanistic Leap & Forensic Final-Mile Diagnostic ([North Star 2.0 §5.1 Stage 2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_v9` (`120-byte` signed `int8` genome shared across up to `20 × 94 B` cells—each carrying `6` GRN registers, `4` multi-spine incoming dendrites, a shared somatic baseline `q_base[6]` + `tries_base`, and `4` zero-sum synaptic context residual rows `dq[0..3][6]` inside a **`1,920-byte` zero-register-spill unified private pool**, `v9.i8` = `16 × 120 B`) completes `D147–D150` in **`~60 minutes`** (`402.65M` scored births in `D148`; `63.37M × 1,920 B` 30-thread C++17 holdout checks + `128` standalone observer streams at **`0` byte differences** across `3.35B` total `D150` positions).
>
> **Audited Scientific Outcome (`35 / 54` pre-registered gates passed [more than double `v8`'s `16/50`]; `8 / 14` dual-arena opponent gates, `19 / 26` same-history causal gates, `6 / 6` structural & dual-recycling gates)**:
> 1. **Four Major Breakthroughs Under Pure Net-Reproductive-Surplus ($R$) Selection**:
>    - **Payload-Mask Collapse 100% Reversed (`43 / 64` Zero Masks in `v8` -> `0 / 64` in `v9`!)**: Refactoring `q[5][6]` into shared `q_base[6]` + zero-sum context residuals `dq[4][6]` + shared `tries_base` (`0` extra bytes) flips generational zero-mask selection pressure from `+2.938 pp/gen` (`v8`) to **`-0.071 pp/gen` (`v9`)**, reducing Gen-255 population zero masks from **`58.39%` (`7,175/12,288`) -> `0.244%` (`30/12,288`)** and preserving **`64 / 64` non-zero masks** across all 16 deployed champions!
>    - **First Dual-Arena Victory Over Independently Evolved `nosynapse-evo` AND `singlespine-evo` Since `v5`**: `v9-main` significantly defeats independently evolved **`nosynapse-evo` (`+1,732.46` Solo `15/16` $p_{\text{corr}}=0.0140$; `+639.49` PVP `15/16` $p_{\text{corr}}=0.0214$)**, **`singlespine-evo` (`+956.08` Solo `14/16` $p_{\text{corr}}=0.0082$; `+355.13` PVP `13/16` $p_{\text{corr}}=0.0478$)**, **`unicell-evo` (`+2,274.29` / `+861.74`, `16/16`)**, and **`sham` (`+2,101.91` / `+804.53`, `15/16`)** across both arenas.
>    - **All 5 Targeted Same-History Causal Mechanisms Pass in Both Arenas ($p_{\text{corr}} \le 0.001648$)**: Context residual `POOL_CTX` (**`+1,622.57` / `+618.40`**, `16/16`), cross-cell synapses `OFF` (**`+1,545.63` / `+587.73`**, `16/16`), multi-spine integration `ONE` (**`+842.95` / `+373.75`**, `16/16`), local physical TD `NO_BOOT` (**`+1,428.43` / `+580.75`**, `16/16`), and non-progress self-echo closure `ECHO` (**`+635.97` / `+295.34`**, `15/16` & `16/16`), alongside `6/6` dual cell-and-synapse scaling (`1.0 -> 10.51` cells, `0 -> 16.44` edges) & `complex -> comfort` active dual pruning (`407` cells + `3,937` edges pruned, `+16.42` cal).
>    - **Dead-End Loops Slashed `6.5×` & Silent Interneurons Take Over Distant-Cue Routing**: Dead-end action waste drops from **`26.55% / 26.23% -> 4.22% / 3.89%`** (`87.0% / 85.5% -> 39.8% / 36.1%` immediate re-entry), post-shift PVP bout survival rises **`15.71% -> 23.37%`**, silent-source share of distant `b` reads jumps from **`21.05% / 0% -> 69.51% / 61.21%`**, same-tick `b & c` co-reads increase **`14×` (`4/3 -> 59/38`)**, and 2D-sensitive dual-flip reads rise from **`0/0 -> 21/7`**.
> 2. **Three Exact Diagnostics Behind Trailing `tuned-v9` (`2,296 vs 7,797` Solo; `766 vs 3,819` PVP) & Long-Corridor XOR (`18.8% / 24.3%`) ([D150 Mechanism Ledger](studies/d150_five_layer_holdout/MECHANISM.md))**:
>    - **Discovery A — `11`-Node Training Pond vs. `48`-Node 5-Layer Holdout Motor-Cell Aliasing**: On `11`-node `Meadow`, `v9-main` beat `tuned` (`2,216 vs 1,860` cal) by evolving strong silent bias (`motor = -28..-47`), leaving only a few motor cells; in `48`-node `Vault`, those few motor cells collided across Layers 1–2 (`79.7%` of wall bumps, losing `-2,144 / -1,429` cal *before* the first shift; `flatten_grn` restoring motor eligibility recovered `+1,400 / +566` cal).
>    - **Discovery B — Hand-Coded `q >= -48` Micro-Exploration Clamp (`brain.h:341`) & High-$\gamma$ Harm Dilution**: Once `Q(BUMP)` converged to `-41` (`0` TD error) while stale/aliased alternatives sat at `-265..-470` below the `-48` exploration clamp—with zero homeostatic forgetting on untried actions—organisms headbutted the same wall for **56 consecutive ticks (`62.66% / 62.40%` post-shift `BUMP` share!)**, while $\gamma = 63/64$ allowed `+5,841` entry values to outweigh `-48` cal toxin damage.
>    - **Discovery C — Hamming-Wallpaper Silent Overwrite**: `81/105` (Solo) and `143/151` (PVP) in-window silent-latch overwrites came from uninformative corridor textures that happened to sit closer in random 8-bit Hamming distance to `p.skin` than `b`—motivating **de-heuristicized homeostatic decay, surprise/salience latch protection, and scale-matched room diversity** in `Meta-Genome v10`.

---

## 1. Audited Results Summary (`D147–D150`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D147`** | [`studies/d147_shared_residual_closure_primitives/`](studies/d147_shared_residual_closure_primitives/REPORT.md) | `1,920 B` (`20 × 94 B` cell, `0`-spill CUDA kernel) body, `120 B` DNA, `q_base[6] + dq[4][6]` zero-sum residual projection, 2-step surface-confirmed `REBOUND` closure, and widened silent receptive fields. | **`98/98`** C++17 + ASan/UBSan assertions (1-trial cross-context toxin immunity, `+557 vs -137` 2-visit dead-end switch, `34`-step `b XOR c` across `3` permutations); `1.55M × 1,920 B` dual-GPU/C++17 checks (`0` diffs). |
| **`D148`** | [`studies/d148_zero_mask_reversal_evolution/`](studies/d148_zero_mask_reversal_evolution/REPORT.md) | True-parallel dual-GPU evolution (`84` lineages `5080` + `44` `A100` + `4` C++17 canaries) across `128` lineages × `256` gens (**`402.65M` births** in `48`-bout 4-player PVP; sole fitness $R$). | Completed in **~4 minutes** (`1,024` canary gens `0` diffs). **Zero payload masks drop to `0 / 64` across all 16 deployed champions (`0.244%` population-wide)!** |
| **`D149`** | [`studies/d149_calibration_observer/`](studies/d149_calibration_observer/REPORT.md) | Parallel `32,768`-genome grid sweep per founder (`33.55M` births) across solo + 4-player PVP; freezes `v9.i8` (`1,920 B`), `FROZEN.json`, and zero-dependency C++17 observer (`mg9_shadow.py`). | Freezes `16 × 10 × 120 B` deployment bank and standalone C++17 contact observer (`64` dev streams, `0` diffs) prior to writing `D150` holdout terrain. |
| **`D150`** | [`studies/d150_five_layer_holdout/`](studies/d150_five_layer_holdout/REPORT.md) | **Zero-shot 5-layer `27–51`-tick corridor + dual-latch + `b ⊕ c` holdout** (`7,152` worlds, `3.35B` positions, `63.37M × 1,920 B` 30-thread C++17 checks + `49` cross-card block checks + `128` observer streams `0` diffs). | **Passes `35/54` gates (`~60m` runtime)**: beats `nosynapse` (`+1,732 / +639`), `singlespine` (`+956 / +355`), `unicell`, & `sham` in both arenas; proves `POOL_CTX`, `OFF`, `ONE`, `NO_BOOT`, `ECHO`, & `6/6` dual recycling; isolates `62.6%` `-41 vs -265` wall deadlock + `11 -> 48` node motor aliasing + corridor Hamming overwrite. |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run standalone C++17 observer replay + D147 98-assertion unit suite + D150 world & 33-step dual-spine XOR readout checks:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone observer directly (Python stdlib + C++17 only):
python3 -I -B observer/mg9_shadow.py
```

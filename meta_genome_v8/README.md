# `meta_genome_v8`: Revived Synaptogenesis, Local Physical-Energy TD Bootstrapping, `6/6` Dual Cell-and-Synapse Recycling & Payload-Mask Collapse Diagnostics (`D143–D146`)

> **Mechanistic Revival & Forensic Evolutionary Diagnostic ([North Star 2.0 §5.1 Stage 2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_v8` (`120-byte` signed `int8` genome shared across up to `20` cells—each carrying `6` GRN registers, `4` multi-spine incoming dendrites, and `5 × 6` plastic context-indexed action-value rows `q[0..4][6]` inside a **`1,988-byte` zero-register-spill unified private pool**, `v8.i8` = `16 × 120 B`) completes `D143–D146` in **`~55 minutes`** (`402.65M` scored births in `D144`; `55.13M × 1,988 B` 30-thread C++17 holdout checks + `128` standalone observer streams at **`0` byte differences** across `2.91B` total `D146` positions).
>
> **Audited Scientific Outcome (`16 / 50` pre-registered gates passed; `4 / 14` dual-arena opponent gates — FAILS dual-arena vs. `tuned-v8` & `nosynapse-evo`)**:
> 1. **Three Major Mechanistic Breakthroughs (`16` passed gates)**:
>    - **Synaptogenesis & Pure Silent Non-Motor Interneurons Revived (`16/16` & `15/16` clusters)**: Extending rule phases to `16–24` bouts (`48` bouts/life) + replacing frozen action maps with online-plastic context rows `q[0..4][6]` restores lifetime synaptogenesis from `0` (`v7`) to **`663,066` (Solo) / `538,013` (6-Player PVP)** (`0` champions hit `v7`'s shutdown condition), revives pure silent interneuron writes (`motor == 0`) from `0` to **`111,080` / `101,538`**, and restores Layer-5 same-tick `b & c` co-reads from `0%` -> **`2.05%` (`4/195`) / `2.61%` (`3/115`)**.
>    - **Local Physical-Energy TD Bootstrapping Passes `16 / 16` Clusters in Both Arenas ($p_{\text{corr}} = 0.000763$)**: All `16/16` evolved champions converge to $\gamma = 63/64$; ablating downstream value bootstrapping (`no_bootstrap`) drops $R$ by **`-780.45` Solo / `-185.40` PVP** (causing post-shift idling to surge from `10.87% / 10.16%` to `80.40% / 76.53%`), while cutting `v7`'s dead-end ping-pong action waste **in half (`53.47% / 57.02% -> 26.55% / 26.23%`)**.
>    - **First-Ever `6 / 6` (`16 / 16` Clusters, $p_{\text{corr}} = 0.000763$) Dual Cell-AND-Synapse Scaling & Active Recycling**: Comfort worlds stay at **`1.00` cell / `0.00` synapses** across all `1,536` lives while complex worlds grow to **`5.54` cells / `11.18` synapses**; shifting `complex -> comfort` actively deletes **`492` cells (`+35.09 B` saved) AND snips `2,288` synapses (`+8.92 B` saved)**, increasing reproductive surplus $R$ by **`+19.16` cal** (`16/16` clusters).
> 2. **Three Coupled Forensic Discoveries Explaining Why `v8` Trails `tuned-v8` (`868.0 vs 3,178.9` Solo; `193.0 vs 1,294.1` PVP) ([D146 Mechanism Ledger](studies/d146_five_layer_holdout/MECHANISM.md))**:
>    - **Discovery A — Unshared `q[0..4][6]` + `tries[0..4]` Sample-Splitting Tax Drove Evolution to Zero Out `43 / 64` Payload Masks (`1.92% -> 58.39%`)**: Because 95% of junctions have context-invariant walls, deadly toxins, and corridors, isolating `ctx = 1..4` into 4 unshared Q-rows and 4 unshared curiosity bitmasks forced non-zero-mask organisms to step on deadly toxins up to `4×` per room! Natural selection therefore exerted a **`+2.938 pp/gen` directional pressure** toward `g[112+j] = 0` (`43/64` champion masks zeroed, collapsing active inputs to row `1` to share toxin memory; whereas calorie-rich solo `private` evolution kept **`99.86%` non-zero masks**!).
>    - **Discovery B — 2-Step Cyclic TD Self-Bootstrapping on `REBOUND` (`87.04% / 85.51%` Immediate Dead-End Re-Entry)**: After a rule shift turns a formerly rich exit (`Q = +557`) into a dead-end (`s -> s_dead -> s`), `V(s_dead) = +546` echoes `s`'s own stale `+557` back with $\gamma = 63/64$ (`goal = +500`, updating `Q: 557 -> 518 -> 472` vs `-137` alternatives), burning 15–18 consecutive bounces and starving **`84.29%` of post-shift PVP bouts** before reaching Layer 5 (`only 15.71%` started alive).
>    - **Discovery C — Hand-Coded `gap == 0` Silent-Cell Lock Allowed Corridor Motor Overwrites (`70.5%` Distant-Cue Loss)**: Restricting silent non-motor latches (`!p.motor`) to exact 8-bit `skin == x` equality (`gap == 0`) forced motor cells (`i == k`) to write most `b` cues (`166` Solo / `98` PVP), which were then overwritten 2 ticks later when driving corridor moves (`only 49 / 34` survived to Layer 5)—directly motivating **`Q_base + ΔQ_ctx` shared-trunk residual tables, non-echoing `BUMP`/`REBOUND` TD targets, and unified silent-latch receptive fields** in `Meta-Genome v9`.

---

## 1. Audited Results Summary (`D143–D146`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D143`** | [`studies/d143_combinatorial_td_primitives/`](studies/d143_combinatorial_td_primitives/REPORT.md) | `1,988 B` (`20`-cell × `4`-spine × `5`-row `q[0..4][6]`, `0`-spill online CUDA kernel) body, `120 B` DNA, learned parity/place-value context projection, and 8-tick physical-energy TD bootstrapping. | **`62/62`** C++17 + ASan/UBSan assertions (incl. online zero-prior `b XOR c` across `26` distracting steps & `3` random door permutations); `1.55M × 1,988 B` dual-GPU/C++17 checks (`0` diffs). |
| **`D144`** | [`studies/d144_extended_phase_evolution/`](studies/d144_extended_phase_evolution/REPORT.md) | True-parallel dual-GPU evolution (`84` lineages `5080` + `44` `A100` + `4` C++17 canaries) across `128` lineages × `256` gens (**`402.65M` births** in `48`-bout / `16–24`-bout-phase 4-player PVP; sole fitness $R$). | `1,024` canary generations `0` diffs across `5080`, `A100`, and C++17. `16/16` main clusters revive synaptogenesis, while unshared `q[ctx][a]` toxin-splitting selects for `1.92% -> 58.39%` zero payload masks. |
| **`D145`** | [`studies/d145_calibration_observer/`](studies/d145_calibration_observer/REPORT.md) | Parallel `32,768`-genome grid sweep per founder (`33.55M` births) across solo + 4-player PVP; freezes `v8.i8` (`1,920 B`), `FROZEN.json`, and zero-dependency C++17 observer (`mg8_shadow.py`). | Freezes `16 × 10 × 120 B` deployment bank and standalone C++17 contact observer (`64` dev streams, `0` diffs) prior to writing `D146` holdout terrain. |
| **`D146`** | [`studies/d146_five_layer_holdout/`](studies/d146_five_layer_holdout/REPORT.md) | **Zero-shot 5-layer `27–51`-tick corridor + dual-latch + `b ⊕ c` holdout** (`7,152` worlds, `2.91B` positions, `55.13M × 1,988 B` 30-thread C++17 checks + `49` cross-card block checks + `128` observer streams `0` diffs). | **Passes `16/50` gates (`~55m` total runtime)**: revives `663k`/`538k` edges & `111k`/`102k` silent writes, proves **local TD (`+780.5` / `+185.4` cal, `16/16`, $p_{\text{corr}}=0.000763$)** & **`6/6` dual cell+edge recycling (`+19.16` cal)**, and isolates `43/64` zero-mask collapse + `87%` 2-cycle `REBOUND` self-echo + `gap==0` silent overwrite. |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run standalone C++17 observer replay + D143 62-assertion unit suite + D146 world & 33-step dual-spine XOR readout checks:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone observer directly (Python stdlib + C++17 only):
python3 -I -B observer/mg8_shadow.py
```

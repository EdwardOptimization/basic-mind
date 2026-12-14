# `meta_genome_v6`: Long-Horizon Intracellular Memory Persistence vs. Single-Sender Recency Retrieval Bottleneck (`D135–D138`)

> **Honest Diagnostic & Falsification Milestone ([North Star 2.0 §5.1 Stage 2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_v6` (`512-byte` signed `int8` genome shared identically across up to `32 × 94 B` cells—each carrying `6` plastic GRN regulatory registers and up to `5 × 10 B` directed incoming synapses inside a `3,040-byte` unified private pool, `v6.i8` = `16 × 512 B`) removes `v5`'s `256 B` surface-address directory and context-blind surface-successor preplay table, testing whether GRN regulatory states evolved across **`268.4 million` births** (`D136`) can both **retain** a distant Layer-2 cue `b` across `20–22` non-informative intervening corridor steps and **combine** it with a local Layer-5 cue `c` on **`6,720` unseen five-layer corridor-aliased worlds** (`405,504` births, `2.91 billion` positions, **`10.32 TB` uncompressed records verified at `0` byte mismatches** across `RTX 5080`, `A100`, and 30-thread / 12-thread C++17 scalar witnesses, `D138`).
>
> **Audited Outcome (`22 / 48` pre-registered gates passed; dual-arena opponent gate `3 / 12` FAILED, independent GRN differentiation value NOT established)**:
> 1. **What Succeeded (`22` passed gates)**:
>    - **Physical `> 20`-Tick Memory Persistence Works (`95.85%` Solo / `97.32%` 6-Player PVP)**: Across `20–22` intervening non-cue corridor moves, **`95.85%` (Solo: `4,254 / 4,438`) and `97.32%` (PVP: `3,344 / 3,436`)** of written Layer-2 distant cues `b` remain alive and eligible to fire on the tick immediately preceding the Layer-5 lock.
>    - **Internal Synaptic-Circuit Tick Eliminates `v5`'s `-8,372` PVP Preplay Drag**: Replacing `v5`'s context-blind surface-hash preplay with an internal synaptic-circuit integration tick (`notick`) flips the 6-player PVP effect from `-8,372.4` cal (`v5`) to **`+394.5` cal PVP / `+824.4` cal Solo** (`10/14` active clusters positive).
>    - **Multicellular Mitosis, Synaptic Routing & Edge Pruning Persist**: Same-history ablations confirm lifelong mitosis (`stop`: `+8,128.8` / `+6,292.9`, `16/16`, $p_{\text{corr}}=0.00073$), multi-cell cooperation (`lone`: `+11,847.6` / `+8,115.7`, `16/16`), synaptic transmission (`unsynapse`: `+7,940.7` / `+5,562.5`, `15/16`, $p_{\text{corr}} \le 0.00293$), OOD scaling (`31.38 vs 1.00` cells), and active edge pruning (`+46.09 B`, `+37.30` cal, `7/8` structural gates).
> 2. **Forensic Root-Cause Discovery Behind the `26` Failed Gates ([D138 Mechanism Ledger](studies/d138_five_layer_corridor_holdout/MECHANISM.md))**:
>    - **Bottleneck A — Single-Sender `argmax` + Hand-Coded `105:1` Recency Override Choked Memory Retrieval (`96%` stored -> `1.1%` read -> `0.24%` combined!)**: `mg6`'s direct synaptic read selected **only `1` winning presynaptic sender per tick** using a hand-written score `strength + 2*persist - 2*age + affinity*(1 + integ/8) + 3*in_coupling*(age <= 1)`. On a `22`-tick-old distant memory `b`, hand-written age penalty (`+55.0` / `+55.4`) + last-tick bonus (`+50.1` / `+51.1`) gave `1`-tick-old local signals a **`+102.2 / +102.7` point override** against **`+0.55 / +1.01` points from chemical ligand–receptor affinity**! Consequently, surviving `b` memories lost sender competition `98.7%` of the time (`4,197 / 4,254`), reading `b` only `75 / 6,968` (`1.08%`) and **co-reading `b` and `c` on the same tick only `17` (Solo) and `13` (PVP) times** (`0 / 0` even for `tuned-v6`!).
>    - **Bottleneck B — Hand-Written Local Target Bias (`REBOUND = -80.9` vs `STALL = -40.9`) Induced Dead-End Paralysis**: In `D138` dead-end alcoves where any non-zero move safely returns to the junction (`REBOUND`), a human-written local target penalized safe escape twice as harshly as standing still (`STALL`), trapping `73.3% / 74.5%` of all post-shift idle ticks (`8.95M` / `4.83M` ticks) in dead-end return tiles.
>    - **Bottleneck C — No Pure Non-Motor Interneurons (`0 / 49,028` lifetimes exempt from motor-actor duty) + `4×` Smaller Evolution Budget (`268M` vs `1.07B` births on a larger `512 B` DNA)**: `71%` of GRN registers saturated at `±32` rails while `nodiff-evo` (`21,612` / `16,424`) and homogeneous-subgrid `tuned-v6` (`48,264` / `34,356`) outperformed `v6-main` (`13,775` / `8,606`)—directly motivating **parallel multi-spine dendritic integration, genome-encoded local contact valences, silent non-motor interneurons, and full `1B`-birth search** in `Meta-Genome v7`.

---

## 1. Audited Results Summary (`D135–D138`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D135`** | [`studies/d135_grn_primitives/`](studies/d135_grn_primitives/REPORT.md) | `1`-cell / `0`-synapse zygote in a `3,040 B` (`32 × 94 B`) unified pool, `512 B` DNA, `6` GRN regulatory registers + `5 × 10 B` incoming edges per cell, background off-actor synaptic write, and internal circuit integration tick. | **`31/31`** C++17 + ASan/UBSan unit suites (`6,144` paired 12–24 step corridor tests + `294,701`-tick adversarial fuzzing + revisit conservation check); **`5.14 GB`** dual-GPU pool parity (`0` diffs). |
| **`D136`** | [`studies/d136_grn_pvp_evolution/`](studies/d136_grn_pvp_evolution/REPORT.md) | `128` paired lineages (`16` founders × `8` regimes: `main`, `sham`, `unicell`, `nosynapse`, `nodiff`, `private`, `notick`, `neutral`) × `256` generations (**`268.4M` births, `509.6B` paid ticks**; sole fitness $R$). | **`32,768/32,768`** generation digests & **`188.7M × 3,040 B`** champion 4-player pool positions bit-exact (`0` diffs); `86.1%` multi-phenotype ticks & `44.4` `>20`-tick transmissions/life, yet `98.7%–100%` motor-role overlap. |
| **`D137`** | [`studies/d137_calibration_observer/`](studies/d137_calibration_observer/REPORT.md) | Sweeps `32,768` `512 B` same-architecture genomes per founder (`2.10M` births/cluster) across solo + 4-player PVP to freeze `tuned-v6` and zero-dependency C++17 GRN+synapse observer (`mg6_shadow.py` + `MICROSCOPE.html`). | All `16` `tuned-v6` joint champions land in the `nodiff` sub-grid; observer verifies `128` packaged histories (`3,552 B`/tick) & `90.8M` holdout positions at `0` diffs. |
| **`D138`** | [`studies/d138_five_layer_corridor_holdout/`](studies/d138_five_layer_corridor_holdout/REPORT.md) | **Zero-shot 5-layer `20–22`-step distraction corridor + dual-latch + `b ⊕ c` joint-cue transfer** across solo & **6-player seat-rotated PVP** (`405,504` births, `2.91B` positions, **`10.32 TB` bytes `0` mismatches**). | **Passes `22/48` gates (`3/12` opponents — FAILS dual-arena & GRN differentiation gates)**: isolates **`95.9% / 97.3%` `>20`-tick memory survival vs `1.1%` retrieval (`102.5`-pt hand-coded recency choke)** and **`-81 vs -41` hand-coded `REBOUND` target stall bias**. |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and an OpenMP-capable `C++17` compiler (`g++`):

```bash
# Run 128-history standalone GRN+synapse observer + graph JSONL export + D135 31-suite & revisit C++17 parity:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone observer directly (Python stdlib + C++17 only):
python3 -I -B observer/mg6_shadow.py
```

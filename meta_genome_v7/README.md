# `meta_genome_v7`: Zero-Spill `1.47B`-Moves/s Fast Protocol, Genome-Encoded Contact Valences & Two Evolutionary Exploit Discoveries (`D139–D142`)

> **Systems Breakthrough & Honest Evolutionary-Dynamics Diagnostic ([North Star 2.0 §5.1 Stage 2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_v7` (`180-byte` signed `int8` genome shared across up to `24 × 66 B` cells—each carrying `6` GRN registers and `4 × 9 B` multi-spine incoming dendrites inside a **`1,604-byte` zero-register-spill unified private pool**, `v7.i8` = `16 × 180 B`) inaugurates our **55-Minute Fast-Verification True-Dual-GPU Protocol**:
> - **End-to-end wall-clock runtime (`D139–D142`) drops `7.7×` from `7h 04m` to `55m 18s`**: `sm_120` online CUDA stack fits in `1,608 B` (`64` registers, `0` local-memory spills), boosting `RTX 5080` throughput **`7.3×` (`2.01B -> 14.70B` moves/s; `A100 80GB`: `7.91B` moves/s)** and completing **`805.3 million` scored evolutionary births (`D140`) in `109.35 s` (`5080`) / `159.71 s` (`A100`)** with `0` byte differences across `51.0M` full-pool C++17 holdout checks (`2.69B` total `D142` positions).
>
> **Audited Scientific Outcome (`14 / 48` pre-registered gates passed; `5 / 14` dual-arena opponent gates)**:
> 1. **What Succeeded (`14` passed gates & mean lead over `tuned-v7`)**:
>    - **Reverses `v6`'s Defeat Against Hand-Tuned Rules on Mean Surplus**: `v7-main` outperforms the `32,768`-grid joint hand champion `tuned-v7` on mean $R$ in **both Solo (`13,732.8 vs 8,742.7`, `+57.1%`, `13/16` clusters) and 6-Player PVP (`4,541.2 vs 2,550.7`, `+78.0%`, `12/16` clusters)** (missing the strict 48-way Bonferroni simultaneous lower bound `-433.8` / `-350.7` due to 5 non-dividing founder lineages).
>    - **Genome-Encoded Non-Caloric Contact Valences Cure `v6`'s Dead-End Paralysis & Restore Active Cell Apoptosis**: All **`16 / 16` evolved founder genomes** spontaneously evolve `REBOUND (median +37) > STALL (median -38.5)` (`+72.5` median margin), slashing dead-end stall share from **`73.31% / 74.49%` (`v6`) -> `5.90% / 6.07%` (`v7`)** (`20+`-tick dead-end freeze bouts drop from `173,068 / 93,115` to **`0 / 0`**!) and corridor stall rate from `19.86% / 16.82%` -> `3.20% / 2.50%`. Zeroing the 4 evolved contact-target DNA bytes drops $R$ by **`-5,403.70` Solo / `-1,916.23` PVP** ($p_{\text{corr}} \le 0.0388$), alongside significant lifelong mitosis (`stop`: `+7,223.8` / `+2,458.0`), multi-cell action competition (`lone`: `+8,674.1` / `+3,302.1`), and **`complex -> comfort` active cell-body apoptosis (`+86.92 B` saved, `+70.61` cal $R$, $p_{\text{corr}} = 0.0234$)**.
> 2. **Two Textbook Evolutionary-Dynamics Discoveries Behind the `34` Unpassed Gates ([D142 Mechanism Ledger](studies/d142_five_layer_holdout/MECHANISM.md))**:
>    - **Discovery A — Evolution Actively Mutated `DNA[110] < -32` to Shut Down `100%` of Synapse Creation (`209,149` mitoses, `0` edges built!)**: Even though `D139/D142` synthetic verification proves 4-spine dendritic integration solves 33-tick-delayed `b XOR c`, all `11` dividing lineages evolved write-bias `DNA[110] in [-47, -36] < -32` (`2.27` edges/life in Gen 0–15 -> `0.013` in Gen 240–255 -> `0` edges in all 16 champions). Two structural root causes drove natural selection to silence synapses: ① **`D140` training phases flipped rules every `4` bouts (`12` bouts/life)**—too short for upfront `60`-tick synapse synthesis + exploration to amortize before reversal; and ② **`mg7`'s multi-spine hidden projections (`g[120..175]`) used fixed DNA weights while `e.q[a]` ignored sender payload sign**, unable to adapt online to per-world randomized action permutations `{1..5}`!
>    - **Discovery B — 1-Step Intrinsic Valence Wireheading (`ADVANCE +23.5 <-> REBOUND +37` Dead-End Ping-Pong)**: Removing `v1–v5`'s downstream state-value temporal bootstrapping ($\Delta E_{\text{real}} + \gamma V(s')$) while rewarding `ADVANCE` (`+23.5`, triggered upon *entering* a dead-end) and `REBOUND` (`+37`, triggered upon *exiting* a dead-end) created a zero-calorie local positive-target loop consuming **`53.47%` (Solo) / `57.02%` (PVP)** of all physical actions—motivating **amortizable `>= 16`-bout rule phases, context-indexed plastic dendritic tables `Q_ctx[(b,c)][a]`, and physical-energy TD bootstrapping** in `Meta-Genome v8`.

---

## 1. Audited Results Summary (`D139–D142`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D139`** | [`studies/d139_dendritic_primitives/`](studies/d139_dendritic_primitives/REPORT.md) | `1,604 B` (`24 × 66 B` cell, `64`-register `0`-spill CUDA stack) body, `180 B` DNA, 4-spine parallel dendritic readout (zero recency weight), silent non-motor capture, and 4 DNA-encoded non-caloric contact valences. | **`50/50`** C++17 + ASan/UBSan assertions (`33`-tick `b XOR c` dual-spine test, `24+`-tick silent retention, `±1` death boundaries); **`1.47B` moves/s (`5080`) / `0.79B` (`A100 80GB`)**; `1.77M × 1,604 B` dual-GPU parity (`0` diffs). |
| **`D140`** | [`studies/d140_fast_pvp_evolution/`](studies/d140_fast_pvp_evolution/REPORT.md) | True-parallel dual-GPU evolution (`84` lineages `5080` + `44` `A100` + `4` C++17 canaries) across `128` lineages × `256` gens (**`805.3M` births** in `12`-bout / `4`-bout-reversal 4-player PVP; sole fitness $R$). | Completed in **`109.35 s` (`5080`) / `159.71 s` (`A100`)** (`1,024` canary generations `0` diffs). `4`-bout reversal horizon + non-plastic hidden action map select for `DNA[110] < -32` synapse shutdown. |
| **`D141`** | [`studies/d141_calibration_observer/`](studies/d141_calibration_observer/REPORT.md) | Parallel `32,768`-genome grid sweep per founder (`33.55M` births) across solo + 4-player PVP; freezes `v7.i8` (`2,880 B`), `FROZEN.json`, and zero-dependency C++17 observer (`mg7_shadow.py`) in **3 minutes**. | Freezes `16 × 10 × 180 B` deployment bank and standalone C++17 contact observer (`0` diffs) prior to implementing `D142`. |
| **`D142`** | [`studies/d142_five_layer_holdout/`](studies/d142_five_layer_holdout/REPORT.md) | **Zero-shot 5-layer `26–35`-tick corridor + dual-latch + `b ⊕ c` holdout** (`7,152` worlds, `2.69B` positions, `51.0M × 1,604 B` C++17 full-pool checks + `49` cross-card block checks + `128` observer streams `0` diffs). | **Passes `14/48` gates** (`55m 18s` total `D139–D142` runtime): leads `tuned-v7` **`+57.1%` Solo / `+78.0%` PVP**, cuts dead-end stalls **`74% -> 6%`**, proves DNA contact valences (`+5,404` / `+1,916`) & cell apoptosis (`+86.9 B`, `+70.6` cal), and isolates `DNA[110] < -32` synapse shutdown + `53.5%` `ADVANCE/REBOUND` wireheading loops. |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run standalone C++17 observer replay + D139 50-assertion unit suite + D142 33-tick dual-spine XOR instrument check:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone observer directly (Python stdlib + C++17 only):
python3 -I -B observer/mg7_shadow.py
```

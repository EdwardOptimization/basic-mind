# `meta_genome_v3`: Multi-Agent PVP Resource Competition & Spontaneous `r`- vs. `K`-Strategy Brain Bifurcation (`D123–D126`)

> **Evolutionary Milestone ([North Star 2.0](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_v3` (`284-byte` signed `int8` genome in a `964-byte` metabolic cell body, `v3_all.bin` = `16 × 284 B`) introduces **four-agent shared-arena PVP resource competition over depletable food**, **two-step directed state transitions (`y = 0` step 1 -> differentiated destination basins)**, **confidence-gated 1-step internal lookahead**, and **upfront slot-synthesis + basal dormant upkeep taxes with active apoptosis** across **`771.65 billion` contacts (`1.61 billion` births)** (`D124`).
>
> Tested zero-shot on **`35,840` unseen six-step dual-hidden-latch worlds** (`2.49 billion` moves across solo and **6-player head-to-head PVP arenas**, `D126`), `meta_genome_v3` uncovers a classic **evolutionary `r`- vs. `K`-strategy bifurcation**:
> 1. **6-Player PVP Champion (`v3-main`, Fast Reflex `r`-Strategist)**: Eliminates `v2`'s solo-PVE tardigrade `0`-action conservatism (**`9.26% -> 0.0022%`**), **significantly defeats the best of `32,768` hand-engineered rules (`tuned-v3`) head-to-head in 6-player PVP (`27,491.6 vs 22,981.6`, `15/16` universes, adjusted $p=0.00415$)**, and crushes `v2` by **`6.9×` (`27,491.6 vs 3,968.0`)**.
> 2. **Clean-Observability Deep-Puzzle Champion (`v3-private`, `358 B`-Cortex `K`-Strategist)**: Evolved in the exact same `D124` run without blind preemption (`y = 0` scramble ambiguity), `v3-private` spontaneously grows a **`357.9 B` second-layer memory/prediction cortex** (`136` lookahead queries & `42` active apoptosis events/life) and achieves **`75,560.9` on the unseen 6-step dual-latch solo holdout**—outperforming `tuned-v3` (`61,958.7`) and `v3-main` (`50,648.0`, `16/16` universes) with a **`67.90%` post-shift 6-step dual-latch solve rate**.

---

## 1. Audited Results Summary (`D123–D126`, Sealed)

All studies below are **100% completed, sealed, and verified bit-for-bit** across `RTX 5080`, `A100`, and zero-shared-header independent C++17 scalar witnesses (`check.h` / `stage126_ref.cc`).

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D123`** | [`studies/d123_primitives/`](studies/d123_primitives/REPORT.md) | 4-player depletable-inventory PVP arena, `284 B` 11-head genome / `964 B` body, upfront slot-synthesis tax (`128` ticks child / `32` parent) + basal dormant rent (`1` tick) + active apoptosis, confidence-gated lookahead (`0` blind vetoes). | **`16/16`** primitive unit suites & **`245,295 × 964 B`** full byte-image comparisons bit-exact; closes `v2` lineage-#3 zero-cost birth/sleep tax loophole. |
| **`D124`** | [`studies/d124_pvp_outer_evolution/`](studies/d124_pvp_outer_evolution/REPORT.md) | Outer-loop Darwinian evolution across `96` lineages × `256` generations (**`1.61B` births, `771.65B` contacts**; coarse + `±1` fine mutations; selected solely by $R = \max(E_{\text{end}} - 512, 0)$). | **`864/864`** scientific arrays bit-identical across `RTX 5080` & `A100`. PVP drives `0`-action rate to **`0.0092%`**; blind synchronous preemption (`52.95%` zeroed claims) drives `v3-main` toward lean `0.38 B` parent-ganglion reflexes while `static` (`211 B`, `159` queries/life) & `private` (`194 B`, `136` queries/life) grow full predictive cortices. |
| **`D125`** | [`studies/d125_calibration_delivery/`](studies/d125_calibration_delivery/REPORT.md) | Sweeps `32,768` explicit `284 B` rule genomes (`243.6B` contacts) in 4-player PVP to lock `tuned-v3`; seals `v3_all.bin` and dual-state-image C++17 observer (`mg3_shadow.py`) before building `D126`. | On unseen 2-step 4-player PVP dev worlds, **`v3` (`1,625.70`) beats `tuned-v3` (`1,568.82`) across `15/16` universes** (`static` PVP scores `1,791.82` with `95.5%` active lookahead usage). |
| **`D126`** | [`studies/d126_six_step_pvp_holdout/`](studies/d126_six_step_pvp_holdout/REPORT.md) | **Zero-shot 2-step -> 6-step dual-hidden-latch transfer** across solo (`24,576` worlds) & **6-player head-to-head PVP** (`18,432` seat-rotated lives) + complex-to-easy apoptosis panel (`2.49B` moves, `560/560` cross-GPU arrays bit-exact). | **Passes `8/17` pre-registered gates**: **wins 6-player PVP outright** against `tuned-v3` (**`+4,510.0`**, $p=0.00415$), `v2` (**`+23,523.6`**), `blank-v3`, and `sham-v3`, and slashes `0`-action retreat (`0.0003%` solo / `0.0022%` PVP). Loses solo 6-step puzzle transfer (`50,648 vs 61,959` `tuned-v3`), while `D124`'s `v3-private` lineage scores **`75,560.9`** (`67.9%` solve). |

---

## 2. Key Ecological & Architectural Takeaway for `Meta-Genome v4`

`D126` ([MECHANISM.md](studies/d126_six_step_pvp_holdout/MECHANISM.md)) pinpoints why synchronous blind-scramble PVP suppressed second-layer cortical growth whereas clean causal feedback (`v3-private`) grew a high-performing `358 B` predictive cortex:
1. **Observability of Preemption vs. Causal Failure**: In `D124/D126` PVP, solving a lock one priority tie behind a rival returned `y = 0`—indistinguishable from choosing the wrong route (`97.88%` of preempted valid claims altered synaptic estimates!). Real embodied competition distinguishes *"latch failed to open"* from *"latch opened, prey already taken"*.
2. **Time-to-Solve Priority & Neonatal Yolk**: When all agents step synchronously and split ties by coin flip while paying `128`-tick upfront cortical birth tax before eating (`3,163` extra `tuned-v3` early starvations), lean 1-layer reflexes outlive cortical builders. When **mental lookahead saves wasted physical steps so smarter brains arrive *earlier* at food** (paired with neonatal yolk buffering), `K`-selected multi-layer brains gain decisive PVP superiority—setting the stage for **`Meta-Genome v4` single-seed-cell mitosis & dynamic wiring**.

---

## 3. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run dual-state-image observer replay (64,119 action boundaries across 128 histories) + D123 245k-snapshot C++17 parity:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone observer directly (no NumPy/PyTorch/MuJoCo required):
python3 -I -B observer/mg3_shadow.py
```

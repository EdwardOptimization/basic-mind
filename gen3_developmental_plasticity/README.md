# `developmental-plasticity-adapt`

> **Self-contained dual-track open-source release** for zero-crutch, branch-free latent neuromodulation (**Track 1: V2**) and offline sleep developmental growth, zero-probe REM pruning, mid-life 5-DoF torque-wrist organ grafting, and template-free multi-step autoregressive world-model + `0.0 N` empty-hand shadow rehearsal (**Track 2: V3**) in **MuJoCo 4.0**.

CI workflow: [.github/workflows/ci.yml](.github/workflows/ci.yml)

---

## Core Architectural Pillars

1. **Zero-Crutch Sensory & Telemetry Contract (Bans 1–6)**
   - **Ban 1–3**: Zero privileged 3D object coordinates (`y_next`), zero `step_idx` timers, and zero `w_star` / regime-class labels in online policy inputs & Phase 6D ES fitness (historical 6A-bis ES training weighted fragile-world indices and 6D-1 WM pretraining collector read `spec.task_family`; see [docs/HONEST_SCOPE_AND_NON_CLAIMS.md](docs/HONEST_SCOPE_AND_NON_CLAIMS.md)).
   - **Ban 4**: Zero raw Wake vector caching after Sleep (`active_wake_buffer_size() == 0`).
   - **Ban 5**: Strict **`(0, 0, 0, 0)` AST** (`If, IfExp, Compare, BoolOp`) across all 11 online production control/feedback/step methods (`recurrent_neuromod_agent.py` 497 lines, `v3_developmental_agent.py` 537 lines, `v3_phase6d_agent.py` 466 lines, plus `Phase6D2Core.step` / `Phase6D2Agent.{act,on_step_feedback}`; the separately shipped `OnlineAdamDexterousBaseline` control baseline uses 1 `If` and 1 `Compare` in its feedback method).
   - **Ban 6 (Track 2 V3)**: Completely removes `2D task_cue` (166D pure proprio + tactile + 6×6×4 RGB-D), removes boolean `damaged_t` from `on_step_feedback`, replaces geom-name whitelists with `geom_bodyid` full-subtree contact telemetry (100% covering chamfers, walls, latches, caps), and enforces `<= 1e-6` open-loop function-preserving sleep growth & grafting on tested sensory trajectories.
2. **Track 1 (`embodied_v2/`) — Latent Neuromodulation & Single-Dense-Core Saturation Baseline**
   - Object-pose-free 60D geometric JEPA (robot proprioception + tactile + 6×6 depth; zero privileged object pose), live $O(12)$-invariant Jacobian projection (`max |Δu| <= 5.5e-7` across orthogonal rotations & reflections), branch-free CTRNN neuromodulator, 4D REM sleep consolidation, and hardware wrist-force safety guard `f_guard`.
   - Archives the **V2.3** Pareto safety milestone (`0.74%` damage, `65–66%` OOD, `100%` disguise robustness) and the **V2.6** bilateral tactile blind-peg bifurcation (`P4a/P4b`) & single-dense-core squeeze wall (`54.7%` chamfer-rescored P1 ceiling).
3. **Track 2 (`developmental_v3/`) — Offline Sleep Growth, Pruning, Mid-Life Organ Grafting & Multi-Step World-Model + 0.0 N Shadow Rehearsal**
   - **Phase 6A-bis (`v3b_strict_iso_trainer.py`)**: Exact `62,421` counted training episodes per trained arm/seed (`0` diff across trained arms; plus `48` separate growth-verification episodes across 24 events and `414` shared setup episodes/seed) comparing `Fixed_Infant`, `Fixed_Dense_Day0`, `Fixed_Expanded_Day0`, `WidthMitosis`, `SlowHierarchyStack`, and `DevGrow_Hybrid` under paired-physics visual clutter.
   - **Phase 6D-2 (`phase6d/v3_phase6d2_*.py`)**:
     - **6D-2A Zero-Extra-Probe Sleep Pruning**: `0` extra probe episodes, exact `1,832`-parameter parity and `3,130` episodes/arm; offline REM distillation protects immediate post-prune wakeup (`58/100 -> 58/100`, 1 new damage) vs raw pruning (`58/100 -> 53/100`, 7 new damages).
     - **6D-2B Regularized 5-DoF Torque-Wrist Organ Grafting**: Injects real coaxial `g_roll` + `act_roll` into all 6 legacy models + bayonet twist-lock vessels (`+8D` native wrist-torque/roll/shear, `+1D` 5th effector, L2/L1 bridge shrinkage); achieves **0 outcome flips & 0 new damages** on Day-1 wakeup (vs `NaiveRandomGraft` `15` flips / `11` new damages) and **`73/120 (60.8%)`** Post-Era-2 COLD performance (`+17` vs `NoGraft_LegacyBody`, `+19` vs `Retrain_Scratch`, `+11` & `-12` damage vs `NaiveRandomGraft`, and **`+9`** over test-time `Graft_ChannelAblated`).
   - **Phase 6D-1 (`phase6d/v3_phase6d_world_model.py`)**: Template-free CEM (`160` uniform-random initial proposals followed by 5 generations of `160` elite-fitted clipped-Gaussian draws; `0` hand-authored templates, `0` outcome booleans in `rehearse()`) over a self-supervised 64-unit autoregressive GRU contact world model (`31,627` params) + **`0.0 N` zero-collision** empty-hand shadow practice (`216,810` substeps, `0` contacts), achieving lowest damage of all 5 arms (`19/80`), **`+6/-2`** paired wins & **`-12`** net damage vs `MentalOnly`, and **`+15/-5`** paired wins & **`-22`** net damage vs `OneStep_Linear_Abl`.

---

## Headline Archived Metrics (Reproducible from `results/` + Documented V2.6 Chamfer Replay)

| Milestone | Key Arms / Comparison | Verified Result | Archived Artifact |
|---|---|---|---|
| **V2.3 (Track 1)** | `V23_Embodied_Full` vs `FrozenSlowBase` / `OnlineAdam` | P1 `72.6%` (`0.74%` dmg), OOD `65.0%`, Disguise `100%` | [v23_dexterous_benchmark_results.json](results/embodied_v2/v23_dexterous_benchmark_results.json) |
| **V2.6 (Track 1)** | `V26_Embodied_Full` (Archived / Chamfer-Rescored\*) | P1 `66.7%` (`10.0%` dmg) / **Rescored `54.7%` (`24.0%` dmg)**\*; `P4b` tact-freeze drop `26.7 pp` | [v26_dexterous_benchmark_results.json](results/embodied_v2/v26_dexterous_benchmark_results.json) |
| **V3 6A-bis (Track 2)** | `Fixed_Dense` vs `DevGrow_Hybrid` vs `Fixed_Expanded` (`62,421` eps/arm) | P1 `34.0%` vs `57.3%` (`0.34%` dmg) vs `61.7%`; Clean/Clutter OOD `25.6/24.4%` vs `38.8/36.9%` vs `50.0/50.0%` | [v3b_benchmark_results.json](results/developmental_v3/phase6a_bis/v3b_benchmark_results.json) |
| **V3 6D-2A (Track 2)** | `DistilledPrune` vs `RawPrune` vs `Fixed_Expanded` (`1,832p`, `0` probe eps) | Immediate Wakeup: **`58→58` (`1` newly dmg; `2` bidir)** vs `58→53` (`7` newly dmg; `9` bidir); Final COLD: `146/260` vs `156/260` vs `143/260` | [v3_6d2_benchmark_results.json](results/developmental_v3/phase6d/v3_6d2_benchmark_results.json) |
| **V3 6D-2B (Track 2)** | `SleepGraft_Reg` vs `Legacy` / `Naive` / `Ablated` (`2,870` Era-2 eps/arm) | Day-1: **`0` flips / `0` newly dmg** vs Naive `15/11`; Era-2 COLD: **`73/120 (d16)`** vs `56`, `62 (d28)`, `64 (d18)` | [v3_6d2_benchmark_results.json](results/developmental_v3/phase6d/v3_6d2_benchmark_results.json) |
| **V3 6D-1 (Track 2)** | `MultiStep+Shadow` vs `MentalOnly` / `OneStep` / `Fixed2Rule*` | **`16/80 (d19)`** vs `12/80 (d31)` vs `6/80 (d41)` vs `19/80 (d24)`; `0.0 N` across `803` shadow eps (`44/48` ex3) | [v3_6d1_benchmark_results.json](results/developmental_v3/phase6d/v3_6d1_benchmark_results.json) |

> \* Note: `v26_dexterous_benchmark_results.json` stores archived non-chamfer telemetry (`66.7% / 10.0% dmg`); the `54.7%` (`82/150`) / `24.0%` (`36/150`) chamfer-aware rescore comes from replaying V2.6 trajectories with all four collidable peg chamfers counted (plotted as an explicit reference line in Figure 1; see [docs/HONEST_SCOPE_AND_NON_CLAIMS.md](docs/HONEST_SCOPE_AND_NON_CLAIMS.md)).

---

## Figures (Deterministically Regenerated from Archived JSONs + V2.6 Chamfer Reference)

| | |
|---|---|
| ![Fig 1](figures/fig1_v2_dense_wall_and_fguard.png) | ![Fig 2](figures/fig2_v3_growth_and_pruning_tradeoff.png) |
| ![Fig 3](figures/fig3_v3_organ_grafting_causal.png) | ![Fig 4](figures/fig4_v3_multistep_wm_shadow_5arm.png) |

---

## Quickstart & Isolated Verification

This repository is **100% self-contained** (zero parent-directory imports; all 46 archived `.pt` checkpoints verified with `torch.load(..., weights_only=True)` and hashed in [results/SHA256SUMS.json](results/SHA256SUMS.json)):

```bash
pip install -r requirements.txt

# 1. Full contract, AST (0,0,0,0), O(12) invariance, 0.0 N shadow, Ban 6d zero-shock,
#    SHA-256 manifest, JSON summary recomputation, and live MuJoCo smoke verification:
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python -B scripts/verify_release.py

# 2. Run pytest suite:
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 pytest -q tests/test_release.py

# 3. Regenerate all 4 figures byte-identically (from archived JSONs + explicit V2.6 chamfer ref line):
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python -B scripts/generate_figures.py
```

---

## Documentation Index

- [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) — Dual-track architecture, mathematical formulation, and end-to-end experimental findings across V2.3, V2.6, 6A-bis, 6D-1, and 6D-2.
- [docs/BENCHMARK_AND_LEDGER_SPEC.md](docs/BENCHMARK_AND_LEDGER_SPEC.md) — Unified `GlobalSimLedger`, split PyTorch `FlopCounterMode` GEMM vs NumPy accounting, checkpoint schema, and bit-exact replay instructions.
- [docs/HONEST_SCOPE_AND_NON_CLAIMS.md](docs/HONEST_SCOPE_AND_NON_CLAIMS.md) — Dedicated transparent non-claims ledger disclosing every scientific limitation & boundary confirmed by independent read-only Codex audits.

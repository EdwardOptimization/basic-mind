# lifelong-plasticity-adapt

**Coordinate-equivariant fast-weight plasticity, self-supervised local Jacobians, mechanical impedance surprise, and zero-cache parametric Wake-Sleep REM consolidation in coupled 3-DoF MuJoCo contact.**

> **One-Sentence Summary**: When physical contact shifts require *generating new continuous motor actions* (actuator degradation, 75° actuator cross-mixing, eccentric 3D payloads, fragile glass blocks, high-friction heavy blocks), external half-space safety filters (`LHBMCoreV2`: `24.0%`) and naive online SGD/LoRA (`0.0%–34.4%`) fail. **Prototype 9** unifies coordinate-equivariant fast-weight adaptation + zero-cache parametric Wake-Sleep inside a **single 495-line controller (`0.668 ms` p95, `buf == 0`)**, achieving **`80.0%` zero-shot OOF-120 (`91.7%` on ES-excluded `load+compound`)**, **`2.5%` unseen fragile crush (`1/40`)**, **`+53.0 pp` tight-horizon Wake-Sleep gain (`+38.5 pp` REM dream causal gain)**, **`91.5%` standard-horizon `H=90` (`+2.5 pp`, zero negative transfer on 5/5 seeds)**, **`-41.8%` familiar fragile peak force (`1.77 N`, `0/40` crush)**, and **`0.000 pp`** conjugated Haar-rotation outcome drift across 5 untouched held-out seeds (`8100..8104`).

![Paradigm Comparison](figures/fig1_paradigm_comparison.png)

---

## 1. Key Results (5 Untouched Held-Out Seeds `8100..8104`, Independently Audited)

All numbers below are programmatically verified against [`results/lifelong_plasticity/prototype9_grand_slam_results.json`](results/lifelong_plasticity/prototype9_grand_slam_results.json) (Codex-audited: **122/122** summary values, **30/30** gate flags, **541/541** seed-8100 replay fields exact).

| Method | 10-St `H=90` | 10-St `H=60` | FamFrag `Ok / Crush / PeakCF / Imp5ms` | `P3A` ConjDrift | `OOF-120` (`LC-60` / FalseTrig) | UnseenFrag `Ok / Crush↓` | Disguise `E→D` | WakeBuf | Avg Ep p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FrozenSlowBase` | 10.0% | 10.5% | 0.0% / 95.0% / 9.62 N / 0.254 N·s | — | 0.0% (0.0% / —) | 5.0% / 92.5% | 0.0% | 0 | 0.070 ms |
| `OnlineAdam_LastLayer` | 0.0% | 0.5% | 0.0% / 100.0% / 18.82 N / 0.493 N·s | — | 0.8% (1.7% / —) | 0.0% / 100.0% | 2.5% | 0 | 0.433 ms |
| `Proto9_InEpOnly` | 89.0% | 0.5% | **97.5%** / 2.5% / 3.04 N / 0.416 N·s | **0.000 pp** | **80.0%** (**91.7%** / 0/120) | **92.5% / 2.5%** | **80.0%** | 0 | 0.604 ms |
| `Proto9_WakeSleep_NoDream_Abl` | 90.5% | 15.0% | 97.5% / 2.5% / 3.04 N / 0.416 N·s | — | 80.0% (91.7% / 0/120) | 92.5% / 2.5% | 80.0% | 0 | 0.632 ms |
| **`Proto9_GrandSlam_Full`** | **91.5%** | **53.5%** | 95.0% / **0.0%** / **1.77 N** (`-41.8%`) / **0.402 N·s** (`-3.3%`) | **0.000 pp**\* | **80.0%** (**91.7%** / **0/120**) | **92.5% / 2.5%** | 70.0% | **0** | **0.668 ms** |

![Safety vs OOF Evolution](figures/fig2_safety_vs_oof_evolution.png)
![Wake-Sleep REM Ablation](figures/fig3_wakesleep_rem_ablation.png)
![Fragile Force & Scorecard](figures/fig4_fragile_force_and_gates.png)

---

## 2. Core Architecture (Prototype 9: `495` Lines)

1. **Self-Supervised Local Jacobian & Gravity/Bias Compensation**: Trained strictly on Nominal motor-babbling transitions, `NominalJacobianNet` predicts $(J_{\text{nom}}(q), b_{\text{nom}}(q))$ and provides $O(3)$-equivariant gravity/bias feedforward $u_{\text{grav}} = -J_{\text{nom}}^+ b_{\text{nom}}$ plus an isotropic soft-threshold radial velocity governor.
2. **Coordinate-Equivariant Fast-Weight Plasticity + Online SVD-RLS**: A full `3×64` fast-weight matrix $W_{\text{fast}}$ updates online via a three-factor outer product modulated by a 351-parameter `Phase3GrandSlamModulator` (trained via uniform-visual Outcome-ES on seed `9100`, excluding `load` and `compound`, zero `w_star`, zero class labels), paired with isotropic `SVD-RLS` actuator-matrix inversion $A_{\text{rls}}$.
3. **Mechanical Impedance Surprise (`z_imp`, `z_stl`)**: Computes $O(3)$-invariant forward acceleration deficit and thrust-velocity stall so light fragile glass blocks stay gentle while heavy, high-friction, or eccentrically loaded blocks immediately ramp authority.
4. **Zero-Cache Parametric Wake-Sleep + REM Dreams**: `CorticalFamiliarityAE` + `CorticalStateAdapter(v, h_t)` consolidate Wake traces into parametric weights via spherical-attractor REM pseudo-rehearsal ($H_d \sim \mathcal{N}(\mu_h, \operatorname{diag}(\sigma_h^2))$), followed by `self._wake_hipp_buf.clear()` (`buf == 0` strictly asserted after every Sleep).

---

## 3. Quickstart & One-Command Verification

```bash
pip install -r requirements.txt

# 1. One-command release verification (AST 4-ban contract, SHA-256 provenance,
#    zero-error JSON summary recomputation, buf==0, exact conjugation check)
python3 -O scripts/verify_release.py

# 2. Run pytest verification suite
PYTHONPATH=. pytest

# 3. Regenerate all 4 figures from archived JSONs
python3 scripts/generate_figures.py

# 4. Run full 5-seed Prototype 9 benchmark (~7.5 min on 16 CPU cores)
PYTHONPATH=. python3 -m lifelong_plasticity.run_prototype9_benchmark

# 5. Run 2-DoF Planar Contact Crucible contrast (LHBMCoreV2 vs OnlineAdam/LoRA vs Proto 1)
PYTHONPATH=. python3 -m lifelong_plasticity.run_prototype1_crucible
```

---

## 4. Honest Scope & Non-Claims (Codex Peer-Review Ledger)

We explicitly separate **verified claims** from **limitations and non-claims** (full audit details in [`docs/AUDIT_AND_EVOLUTION.md`](docs/AUDIT_AND_EVOLUTION.md)):

1. **Not a 6/6 Grand Slam Sweep (Honest Gate Verdicts)**:
   - **Passed**: **G1** (`495 ≤ 500` lines, `buf == 0`, `0.668 ms` p95, 4/4 AST bans), **G3** (`80.0%` OOF-120, `91.7%` ES-excluded `load+compound`, `0/120` false triggers — accurately qualified as *ES-family-held-out, first interaction with these test worlds*), **G4A** (`2.5%` unseen fragile crush, `92.5%` Ok), **G5A** (`+53.0 pp` `H=60` gain, `+38.5 pp` REM dream gain).
   - **Outcome-Only Pass**: **G2** achieves `0.000 pp` paired-seed outcome drift at `H=60` and `H=90` with mathematically exact conjugation (`<= 1.07e-4` open-loop error), but chaotic heavy-block contact on one failed episode of seed `8102` (`S4_HeavyFF1`) amplified a `6.03e-7` finite-precision difference to `49.47` closed-loop action discrepancy (perturbing only the first unrotated action by `6.03e-7` amplified to `62.98`). End-to-end retrained `P3B` with coordinate-wise Adam shows `15.5 pp` (`H=90`) / `8.5 pp` (`H=60`) paired drift.
   - **Honest Shortfalls (Frozen Without Test-Seed Tuning)**: **G4B** identical-prototype disguise `E→D` scored **`70.0%`** (`< 85%` gate); **G5B** `H=90` gain was **`+2.5 pp`** (`0.5 pp` below `+3.0 pp` because `InEpOnly` reached `89.0%`); **G6** cut familiar fragile peak force by **`-41.8%`** (`0/40` crushes) and 5 ms impulse by **`-3.29%`**, but `FamFrag Ok` was `38/40 (95.0%)` vs `InEpOnly`'s `39/40 (97.5%)` (1 timeout difference).
2. **Coordinate-Equivariant Control With Hand-Set Scalar Switching Rules**: `prototype9_grand_slam.py` passes all 4 AST Anti-Crutch Bans (zero physical-axis indexing, zero `y_err_next` reads, zero `step_idx` gates, zero cached raw visual vectors after Sleep), **but** retains $O(3)$-invariant hand-set scalar switching thresholds (`caut_active > 0.40`, `a_shift > 0.25`, `imp_ema > 0.22`, `broken_t` shrinkage) and receives rotated 3D task coordinates $y_t$ from the environment. It should **not** be described as wholly end-to-end learned compliance without hand-set switching rules.
3. **ES Checkpoint Historical Score Provenance**: `results/lifelong_plasticity/prototype9_meta_modulator.pt` was trained on `seed=9100` (`SHA-256 = da06870d...`, uniform random visuals across all 18 worlds including Nominal) prior to dev-seed-`8000` controller refinements (`s_dist`, `w_leak`, `gov_k`, `u_grav_scale`). Replaying the trainer's candidate evaluator on the final controller yields `+1.2300 → +1.8285` (net `+0.5985` improvement by the saved weights) rather than the historical sidecar scores (`-0.6614 → +0.3588`).

---

## 5. Repository Structure

- [`lifelong_plasticity/`](lifelong_plasticity/) — 2-DoF Planar Contact Crucible (`contact_crucible_env.py`, `dendritic_plasticity_net.py`, `run_prototype1_crucible.py`) and 3-DoF Spatial Coupled Zero-Crutch Stack (Prototypes 5–9).
- [`fast_track/lhbm_v2/lhbm_core_v2.py`](fast_track/lhbm_v2/lhbm_core_v2.py) — Read-only bundled copy of `LHBMCoreV2` for standalone 2-DoF baseline comparison.
- [`results/lifelong_plasticity/`](results/lifelong_plasticity/) — Archived 5-seed JSON results, `weights_only=True` ES modulator checkpoints, and provenance manifests.
- [`docs/`](docs/) — [`TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md), [`AUDIT_AND_EVOLUTION.md`](docs/AUDIT_AND_EVOLUTION.md), [`BENCHMARK_SPEC.md`](docs/BENCHMARK_SPEC.md).
- [`scripts/`](scripts/) — [`verify_release.py`](scripts/verify_release.py) and [`generate_figures.py`](scripts/generate_figures.py).
- [`tests/`](tests/) — Deterministic `pytest` suite (`tests/test_release.py`).

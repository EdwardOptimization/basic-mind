# Independent Audit Ledger & Scientific Evolution (Prototypes 5 → 9)

Every Phase 2–3 prototype underwent a strictly read-only independent peer audit (`codex/gpt-6.2-astra`) checking AST Anti-Crutch compliance, provenance SHA-256 digests, numerical replay, and honest claim wording. Below is the complete, unredacted audit ledger.

## 1. Prototype 5 Audit
- **Verified**: All 90/90 five-seed summary metrics reproduced; exact conjugation `P2A` max discrepancy `<= 2.2e-6` (`75.0% vs 75.0%`); no axis indexing or hidden physics leakage.
- **Scientific Flaw Caught**: `y_err_next` tracked an environment-supplied teacher-like pushing waypoint with XY/Z asymmetry.
- **Fix Applied in Prototype 6**: Deleted `y_err_next` completely (`del y_err_next`) and replaced it with self-supervised `TwinSensoryPredictor` reference velocity `v_ref`.

## 2. Prototype 6 Audit
- **Verified**: All 96/96 summary metrics reproduced; 78/78 seed-8100 fields exact; `HeldOutOOF` SHA-256 reproduced with zero `load` or `compound` worlds; `81.7%` OOF-120, `92.5%` Disguise `E→D`.
- **Flaws Caught**: File size `586 > 500` lines; `W_fast` update included leak, norm clipping, and `0.35` breakage shrinkage (must not be called a pure symmetric outer product); no lifelong Wake-Sleep consolidation yet.
- **Fix Applied in Prototype 7**: Trimmed to `485` lines (`<= 500`) and added zero-cache parametric Wake-Sleep (`buf == 0`).

## 3. Prototype 7 Audit
- **Verified**: 485 lines; all 130 summary entries exact; `buf == 0` after every Sleep; `0/120` OOF false triggers; `+33.0 pp` tight-horizon `H=68` / `+23.5 pp` REM dream gain; `0.000 pp` exact conjugated rotation.
- **Flaws Caught**: Initial `init_clearance = 0.072 m` was smaller than the `0.07750 m` nominal diagonal contact distance (causing `1.04–6.78 N` zero-torque contact spikes on fragile probes); unseen fragile crush remained `45.0%`; `H=90` Wake-Sleep showed `-7.0 pp` negative transfer; `P3B` retrained drift was `13.5 pp`.
- **Fix Applied in Prototype 8**: Explicitly passed `init_clearance = 0.088 m` (preserving `0.072 m` env default), added $O(3)$-equivariant gravity/bias compensation + velocity governor + `IsoAdam`.

## 4. Prototype 8 Audit
- **Verified**: 491 lines; 135/135 summary, 19/19 gates, 651/651 seed-8100 fields exact; unseen fragile crush dropped **9×** to `5.0%` (`2/40`); `0.000 pp` exact conjugated drift; `buf == 0`.
- **Flaws Caught**:
  1. `OOF-120` dropped to `47.5%` and `H=90` dropped `-9.5 pp` vs `InEpOnly`.
  2. `total_imp_Ns` summed `15 ms` control-step peak contact forces rather than `5 ms` MuJoCo physics substeps.
  3. ES training gave Nominal worlds the familiar nominal visual prototype while giving other worlds random vectors.
- **Fix Applied in Prototype 9**: Added true `5 ms` substep `contact_impulse_5ms`, mechanical impedance surprise (`z_imp`, `z_stl`), state-dependent `CorticalStateAdapter(v, h_t)`, and 100% uniform random visuals for ALL 18 ES training worlds including Nominal.

## 5. Prototype 9 Final Independent Audit (Unredacted Findings)
- **Exact Reproducibility**: All **122/122** five-seed summary values and **30/30** gate values recomputed identically; full read-only seed-8100 replay matched **541/541** non-timing fields (`0.663 ms` replay vs `0.698 ms` saved).
- **Ban 3 (Uniform Visuals + Held-Out Families)**: `weights_only=True`, 351 params, SHA-256 `da06870d537cdac5c979513a8db38e91193b8894e4d4a04e2c78b8418e05eb24` reproduced; 0 `load`, 0 `compound`; all 18 worlds including all 3 Nominal worlds received distinct unit-norm Gaussian visuals (`2.22e-16` max norm error); zero `w_star` or class labels.
- **ES Historical Score Discrepancy**: Replaying the trainer's candidate evaluator on the final dev-calibrated controller gives `+1.2300` (init) → `+1.8285` (saved weights, net `+0.5985` gain), whereas the checkpoint sidecar records `-0.6614 → +0.3588` from the pre-calibration controller state at training time.
- **P3A Conjugation vs Closed-Loop Chaos**: Conjugation algebra is exact (`<= 1.07e-4` open-loop error when fed identical history). Seed-8100 closed-loop max error is `5.38e-5`; Seed-8102's `49.47` on failed `S4_HeavyFF1` (ep `8685`) is chaotic contact amplification of `6.03e-7` float32 rounding (perturbing only the first unrotated action by `6.03e-7` amplified to `62.98`). Paired outcome drift is `0.000 pp` at both `H=60` and `H=90`.
- **Bans 1, 2, 4 & Honest Wording**: Zero physical-axis indexing, zero `y_err_next` reads, zero `step_idx` gates, zero cached raw vectors after Sleep (`buf == 0`), exact `5 ms` substep impulse (`1.4597000854 N·s` matched over 189 samples). Accurately described as *coordinate-equivariant control with hand-set scalar switching rules*, not wholly end-to-end learned compliance.
- **Final 6-Gate Verdict**: **G1 PASS**, **G2 Outcome Pass Only** (action-error caveat), **G3 PASS** (with ES-family holdout qualification), **G4A PASS (`2.5%` crush) / G4B FAIL (`70.0% < 85%`)**, **G5A PASS (`+53.0 pp` H60) / G5B Near-Miss (`+2.5 pp < +3.0 pp` H90)**, **G6 Near-Miss (`-41.8%` PeakCF & `0%` crush, `38/40 vs 39/40` Ok)**.

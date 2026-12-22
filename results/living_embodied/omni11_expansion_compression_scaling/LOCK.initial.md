# Omni-11 Pre-Registered Research Lock (LOCK.initial.md)

**Experiment**: `omni11_expansion_compression_scaling` — **Expansion Pressure × Compression Pressure Adversarial Tension: Zero-Shot Compositional Abstraction + Hierarchical `L1 × L3` Co-Scaling (`cap = 8 -> 4096`)**
**Track**: Pure Vision–Hearing–Speaking (`AV-StreamDNA`, ZERO limbs, ZERO motor body)
**Date**: 2026-12-22

## 1. Scientific Hypotheses
1. **Compression Pressure Forces Zero-Shot Compositional Abstraction (Defeating Rote Memorization)**:
   - On a `3 Colors × 3 Shapes = 9` visual world (`6` Latin-square training combos, `3` strictly UNSEEN zero-shot combos per life, randomized per life!), the caregiver teaches natural 2-word descriptions (`Color_word ... Shape_word`) and then plays a sparse long-delay (`2.0 s` + 100% held-out `3.5 s`) Question Game (`"/mi/"` vs `"/su/"`, per-life random `flip_rule` asking Color vs Shape, single-tick smile `+1` / head-shake `-1`).
   - Under **multiplicative metabolic ATP on active columns** + dual-pathway cortical organization (`L3_fac` compressed attribute primitives + `L3_exp` co-scaling residual expansion), pure cross-modal divisive inhibition (`vis_div = 1 / (1 + 16*a_tr2)`) shifts attention from Color (Hop 0) to Shape (Hop 1) silently (`u_throat == 0.0`) under `SlowCritic` self-verification — solving **NEVER-SEEN `(Color, Shape)` combinations ZERO-SHOT** while cutting column count vs rote holistic `A_ExpandOnly_NoCompress`!
2. **Expansion Pressure + Hierarchical `L1 × L3` Co-Scaling Breaks `Omni-10`'s `30.7`-Column Plateau**:
   - Simultaneously, irreducible arbitrary-labeled objects (Stage 1B + Mid-Life Stage 2.5) prevent over-compression, while **`L1 × L3` co-scaling** (`l1_cap = 8 -> 16 -> 24 -> 48 -> 96 -> 128` alongside `l3_cap = 8 -> 16 -> 32 -> 64 -> 256 -> 4096`, L2-normalized `v_hol`) breaks `Omni-10`'s `L1=28` sensory ceiling — driving strictly monotonic zero-retrain scaling past `cap = 32 -> 64 -> 256 -> 4096` on the **72-object 12-wave continual curriculum** AND faster few-shot learning on Wave 12 at `p99(4096) < 0.05 ms`!

## 2. Three Causal Ablation Arms (ALL `<= 552 B`, ZERO Sign Priors)
1. **`A_ExpandOnly_NoCompress`** (`arm_id = 0`, `552 B`): Holistic `L3_exp` ONLY (NO `L3_fac` compression pathway, NO column ATP penalty in fitness), full `L1 × L3` expansion capacity.
2. **`B_CompressOnly_StarvedCap`** (`arm_id = 1`, `552 B`): Full `L3_fac + L3_exp` + column ATP compression, BUT starved expansion capacity (`l1_cap = 10`, `l3_cap = 8`).
3. **`C_Omni11_ExpandCompress`** (`arm_id = 2`, `552 B`): Full **Expansion × Compression Adversarial Tension** (`L3_fac` + co-scaling `L1 × L3_exp` + multiplicative column ATP + Closed-Loop Inner-Voice Critic).

## 3. Hard Non-Negotiable Audits (`verify.py`)
- **`0/13` banned tokens** inside `SlowIsoSheet + OmniField11`: `speaking_cycle`, `echo_imitate_mode`, `inner_thinking`, `inner_hops_done`, `echo_write`, `echo_len`, `echo_read`, `phase_tick`, `T_SYL`, `T_REF`, `flip_rule`, `tgt_0`, `tgt_1`.
- **100% Held-Out Zero-Shot Metrics**: `unseen_comp_2s`, `unseen_comp_35s` (never-seen `(Color, Shape)` combos at `2.0 s` & `3.5 s` silence!), and `Scaling72` (`cap = 8..4096`) are **100.0% HELD-OUT from `out.fitness`**!
- **100% FP64 Bit-Exact Replay**: `96/96` blind + `192/192` co-scaling72 (`288/288` total), `perm48 <= 1e-12`, `odd100k == 0.0`, `zero100k == 0.0`, `think_max_u == 0.0`, `p99(4096) < 0.05 ms`.

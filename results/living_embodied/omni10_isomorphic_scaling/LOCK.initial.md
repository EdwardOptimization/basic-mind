# Omni-10 Pre-Registered Research Lock (LOCK.initial.md)

**Experiment**: `omni10_isomorphic_scaling` — **Isomorphic Cortical Slimming (Single Unified Multimodal L1 Sheet + Unified Bus) & Zero-Retrain Cortical Growth Scaling Law (`cap = 8 -> 16 -> 32 -> 64 -> 256 -> 4096`)**
**Track**: Pure Vision–Hearing–Speaking (`AV-StreamDNA`, ZERO limbs, ZERO motor body)
**Date**: 2026-12-22

## 1. Scientific Hypotheses
1. **Isomorphic Cortical Slimming (Zero Performance Loss from Removing Modality-Split Sensory Sheets)**:
   - Delete hand-split `sheet_v1` and `sheet_a1` and hand-concatenated `[V1, A1]` bus (`L3_DIM = 2*L1_CAP`).
   - Replace with **ONE single undifferentiated sensory sheet (`shared_l1`, `L1_CAP = 28`)** processing BOTH 8D visual retinal patches AND 8D auditory spectro-temporal patches through the exact same column pool and feeding ONE unified `28D` multimodal bus (`l3_cue[j] = s_vis[j] * vis_div + a_trace[j]`).
   - Hypothesis: `C_Omni10_Unified_Iso` (`536 B`, `0/15` banned tokens including `sheet_v1` and `sheet_a1`) matches or beats modality-split `B_SplitCortex_Omni9` (`536 B`) on closed-loop counterfactual thinking (`2.0 s` + held-out `3.5 s`), exact-hop staircase (`0 < 1 < 2`), mid-life growth (`Obj 6`), and held-out zero-shot `Obj 6` thinking.
2. **Zero-Retrain Cortical Growth Scaling Law (`cap = 8 -> 16 -> 32 -> 64 -> 256 -> 4096`)**:
   - Take the **EXACT SAME evolved `536 B` `C_Omni10_Unified_Iso` genome** (evolved ONLY at `cap = 32`, **ZERO retraining!**) and scale ONLY cortical capacity `cap ∈ {8, 16, 32, 64, 256, 4096}` on an expanding lifelong 4-wave continual curriculum (`18` distinct visual-auditory objects + novel associative links without revisiting earlier waves).
   - Hypothesis: Enlarging `cap` with the exact same `536 B` genome monotonically improves:
     - (a) Lifelong continual retention & novel-wave accuracy (`cap=64/256/4096 > cap=16 > cap=8`),
     - (b) Few-shot sample efficiency on unfamiliar Wave-4 concepts (fewer exposures to reach mastery!),
     - (c) While keeping `O(1)` step latency `p99(4096) < 0.05 ms` via octant spatial hashing!

## 2. Three Causal Ablation Arms (ALL `<= 536 B`)
1. **`A_FixedSmallCap_NoHeadroom`** (`arm_id = 0`, `cap = 8`, `536 B`): Same unified isomorphic brain starved of growth capacity (`cap = 8`).
2. **`B_SplitCortex_Omni9`** (`arm_id = 1`, `cap = 32`, `536 B`): Hand-split `sheet_v1 + sheet_a1` reference architecture.
3. **`C_Omni10_Unified_Iso`** (`arm_id = 2`, `cap = 32`, `536 B`): Full single unified `shared_l1` + unified `l3_cue` bus + Closed-Loop Inner-Voice Critic + Live Mid-Life Growth.

## 3. Hard Non-Negotiable Audits (`verify.py`)
- **`0/15` banned tokens** inside `SlowIsoSheet + OmniField10`: `speaking_cycle`, `echo_imitate_mode`, `inner_thinking`, `inner_hops_done`, `echo_write`, `echo_len`, `echo_read`, `phase_tick`, `T_SYL`, `T_REF`, `flip_rule`, `tgt_0`, `tgt_1`, `sheet_v1`, `sheet_a1`.
- **100% FP64 Bit-Exact Replay** (`96/96` blind lives + `192/192` zero-retrain scaling lives across 6 capacities × 32 blind seeds!).
- **Math & Safety Audits**: `perm48 <= 1e-12`, `odd100k == 0.0`, `zero100k == 0.0`, `think_max_u == 0.0`, `p99(4096) < 0.05 ms`.

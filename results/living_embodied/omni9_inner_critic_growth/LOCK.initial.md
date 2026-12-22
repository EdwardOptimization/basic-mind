# Omni-9 Pre-Registered Research Lock (LOCK.initial.md)

**Experiment**: `omni9_inner_critic_growth` — **Closed-Loop Inner-Voice Self-Critique (`Think -> Inner-Evaluate -> Reject/Hop -> Speak`) + Live Mid-Life Cortical Growth Plugged Zero-Shot Into the Silent Thinking Loop**
**Track**: Pure Vision–Hearing–Speaking (`AV-StreamDNA`, ZERO limbs, ZERO motor body)
**Date**: 2026-12-22

## 1. Scientific Hypothesis & Mathematical Separation from `Omni-8`
- In `Omni-8`, `SlowIsoSheet` modulated `w_loop` **open-loop** (based only on the held spoken context cue, without listening to the Fast Cortex's own silently imagined candidate syllable `next_a`). That solved 2-mode Direct vs Reason switching (`69.5%`), but CANNOT stop cleanly at exact intermediate hop depths (`0` vs `1` vs `2` hops) when the required hop depth depends on BOTH the held context AND the starting visual object.
- **Mathematical Separation (`33.3%` Open-Loop Ceiling vs `100%` Closed-Loop Ceiling)**:
  - On a maximally acoustically orthogonal 3-node associative ring (`Obj 1 "pa" -> Obj 3 "shi" -> Obj 4 "di" -> Obj 1 "pa"`, all pairwise spectrogram cosines `<= 0.57`), every life randomly draws a secret ordered pair `(tgt_0, tgt_1)` from ALL 6 ordered pairs of `{1, 3, 4}` for spoken context cues `"/ma/"` vs `"/su/"`.
  - Under the EXACT SAME context cue, reaching `tgt` requires `0` silent hops from one starting object, `1` silent hop from another, and `2` silent hops from the third. Any open-loop policy (`Omni-8`) that ignores `next_a` maps `{1, 3, 4}` bijectively and has a strict theoretical ceiling of **`33.3%`**.
  - **Closed-Loop Inner-Voice Critic (`Omni-9`)**: `SlowIsoSheet` adds `K_SLOW x L1_CAP` local cortical synapses `W_crit` governed by the **EXACT SAME odd-symmetric `Gene::change` StreamDNA rule**, evaluating each silently imagined candidate `next_a` (`u_throat == 0.0`) via zero-centered lateral inhibition before releasing speech. Only the actually spoken candidate arms the slow synaptic tag (STC) for single-tick sparse caregiver smile (`+1`) / head-shake (`-1`) arriving `~3.5 s` after the cue.
- **Live Mid-Life Cortical Growth & Zero-Shot Plug-In (HELD-OUT FROM EVOLUTION FITNESS!)**:
  - After childhood (Stage 1B, `Obj 0..5`) and Social School (Stage 2), the adult brain sees a brand-new unseen visual object **`Obj 6` (white hollow ring, `"mi"`)** + associative link `"mi" -> "pa"` in Stage 2.5 (8 brief exposures, ZERO re-exposure to `Obj 0..5`, ZERO social reward trials on `Obj 6`!).
  - **`new_obj_think_acc`** (zero-shot silent thinking `Obj 6 "mi" -> "pa" -> "shi" -> "di"` to exact secret target) AND **`ring_acc_35s`** (unseen `3.5 s` silence delay, `~5.0 s` span) are **100% HELD-OUT from `out.fitness`**!

## 2. Three Causal Ablation Arms (ALL `<= 536 B`, ZERO Sign Priors on New Couplings)
1. **`A_OpenLoop_Omni8`** (`arm_id = 0`, `132 float32 = 528 B`): Faithful `Omni-8` Fast+Slow Open-Loop baseline (NO inner-voice evaluation of `next_a`).
2. **`B_ClosedLoop_NoInnerVoice`** (`arm_id = 1`, `131 float32 = 524 B`): Full `SlowCritic` (`W_crit`), NO silent inner-voice thinking loop (`use_loop = false`).
3. **`C_Omni9_InnerCritic_Growth`** (`arm_id = 2`, `134 float32 = 536 B`): Full Closed-Loop Inner-Voice Critic (`w_loop_ctx`, `w_loop_eval` initialized at `mu = 0.0`) + Silent Thinking Loop + Mid-Life Cortical Growth.

## 3. Hard Non-Negotiable Audits (`verify.py`)
- **`0/13` banned tokens** inside `SlowIsoSheet + OmniField9`: `speaking_cycle`, `echo_imitate_mode`, `inner_thinking`, `inner_hops_done`, `echo_write`, `echo_len`, `echo_read`, `phase_tick`, `T_SYL`, `T_REF`, `flip_rule`, `tgt_0`, `tgt_1`.
- **100% FP64 Bit-Exact Replay**: `96/96` blind lives (`3` arms × `32` seeds `14901..14932`, `max_diff == 0.0`, `hash_match == 96/96`).
- **Math & Safety Audits**: `perm48 <= 1e-12`, `odd100k == 0.0`, `zero100k == 0.0`, `think_max_u == 0.0`, `p99(4096) < 0.05 ms`.
- **Pre-Registered 14 Holm-Bonferroni Paired Contrasts** (32 blind seeds, Wilcoxon signed-rank, `alpha = 0.05`):
  1. `C_WithinLife_LateGtEarly`: `social_late > social_early`
  2. `C_Ring2s_GtChance`: `ring_acc_2s > 1/3`
  3. `C_Ring35s_ZeroShot_GtChance`: `ring_acc_35s > 1/3` *(100% held-out from fitness!)*
  4. `C_Ring2s_GtA`: `C.ring_acc_2s > A.ring_acc_2s`
  5. `C_Ring35s_GtA`: `C.ring_acc_35s > A.ring_acc_35s`
  6. `C_Ring2s_GtB`: `C.ring_acc_2s > B.ring_acc_2s`
  7. `C_Ring35s_GtB`: `C.ring_acc_35s > B.ring_acc_35s`
  8. `C_ExactHop_D1GtD0`: `C.hops_d1 > C.hops_d0` *(exact staircase!)*
  9. `C_ExactHop_D2GtD1`: `C.hops_d2 > C.hops_d1` *(exact staircase!)*
  10. `C_MidLife_ColsGrown_Gt0`: `C.cols_grown > 0`
  11. `C_NewObj_ZeroShotThink_GtChance`: `C.new_obj_think_acc > 1/3` *(100% held-out from fitness!)*
  12. `C_NewObj_ZeroShotThink_GtA`: `C.new_obj_think_acc > A.new_obj_think_acc`
  13. `C_EmergentTurn_EchoGtListen`: `C.turn_echo > C.turn_listen`
  14. `C_Fitness_GtA`: `C.fitness > A.fitness`

## 4. Compute & Hygiene Budget
- Colab 96GB G4 Blackwell (`g4`, locked, NEVER stopped): `3` arms × `3` reps × `130` gens × `160` pop × `4` seeds = **`748,800` lives** in ONE saturated `5,760`-thread CUDA batch per gen (`~15 min`).
- Local CPU ONLY (`CUDA_VISIBLE_DEVICES=""`) for all verification, FP64 blind exam, plotting, and sealing.

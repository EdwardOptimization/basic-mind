# Omni-9 Final Seal Lock (LOCK.md)

- **Experiment**: `omni9_inner_critic_growth`
- **Status**: COMPLETE, VERIFIED (`verify.py EXIT 0`), SEALED (`13/14` Holm significant)
- **Evolution Backend**: AutoDL 96GB NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.0), `748,800` lives (`3` arms × `3` reps × `130` gens × `160` pop × `4` seeds) in `1,086.3 s` (`18.1 min`) at `100%` GPU utilization (`5,760` concurrent threads).
- **Local Verification Backend**: CPU-only C++17 FP64 (`CUDA_VISIBLE_DEVICES=""`), `32` unseen blind seeds (`14901..14932`), `96/96` bit-exact hash matches (`max_diff = 5.000e-09` from CSV formatting), `0/13` banned tokens inside `SlowIsoSheet + OmniField9`, `perm48 = odd100k = zero100k = think_max_u = 0.0`, `p99(4096) = 0.0023 ms`.
- **Anti-Goodhart Iteration**: v1 exposed a "shout one fixed syllable everywhere" loophole (`50%` mean across 2 cues with `vis = 6%–19%`, `o6d = 0%`). v2 added per-cue harmonic mean `cue_f1 = F1(acc_cue0_2s, acc_cue1_2s)` and restricted `H3` strictly to `2.0 s` trials — killing single-syllable shortcuts to `0.00` and keeping BOTH `ring_acc_35s` AND `new_obj_think_acc` 100.0% held-out from evolution fitness.

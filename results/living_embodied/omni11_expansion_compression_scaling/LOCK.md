# Omni-11 Final Seal Lock (LOCK.md)

- **Experiment**: `omni11_expansion_compression_scaling`
- **Status**: COMPLETE, VERIFIED (`verify.py EXIT 0`), SEALED (`6/14` pre-registered `C` Holm + strong post-hoc bottleneck-compression `B > A` discovery)
- **Evolution Backend**: AutoDL 96GB NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.0), `748,800` lives (`3` arms × `3` reps × `130` gens × `160` pop × `4` seeds) in `1,003.8 s` (`16.7 min`) at `100%` GPU utilization (`5,760` concurrent threads).
- **Local Verification Backend**: CPU-only C++17 FP64 (`CUDA_VISIBLE_DEVICES=""`), `32` unseen blind seeds (`16901..16932`), `96/96` blind + `192/192` co-scaling72 (`288/288` total) bit-exact hash matches (`max_diff <= 4.99e-09`), `0/13` banned tokens inside `SlowIsoSheet + OmniField11`, `perm48 = odd100k = zero100k = think_max_u = 0.0`, `p99(4096) = 0.0058 ms`.

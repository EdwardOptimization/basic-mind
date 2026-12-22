# Omni-10 Final Seal Lock (LOCK.md)

- **Experiment**: `omni10_isomorphic_scaling`
- **Status**: COMPLETE, VERIFIED (`verify.py EXIT 0`), SEALED (`11/14` Holm significant)
- **Evolution Backend**: AutoDL 96GB NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.0), `748,800` lives (`3` arms × `3` reps × `130` gens × `160` pop × `4` seeds) in `1,048.3 s` (`17.5 min`) at `100%` GPU utilization (`5,760` concurrent threads).
- **Local Verification Backend**: CPU-only C++17 FP64 (`CUDA_VISIBLE_DEVICES=""`), `32` unseen blind seeds (`15901..15932`), `96/96` blind + `192/192` scaling72 (`288/288` total) bit-exact hash matches (`max_diff <= 5.00e-09`), `0/15` banned tokens inside `SlowIsoSheet + OmniField10` (incl. `sheet_v1` and `sheet_a1`), `perm48 = odd100k = zero100k = think_max_u = 0.0`, `p99(4096) = 0.0012 ms`.

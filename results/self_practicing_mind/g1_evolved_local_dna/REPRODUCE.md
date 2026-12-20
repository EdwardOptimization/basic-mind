# Reproduction

Run in the G1 directory, using the local Python environment in versions.txt. For the existing archive use `python3 -B verify.py`. It checks the full two-stream comparison receipt against every raw archive and independently integrates each main trajectory from actions and forces. It also runs fresh injected prefixes. To regenerate the entire injected run use counter.py on a clean reproduction after formal.log exists. The timing channel alone is excluded.

For a fresh experiment use a separate empty copy of the sources and LOCK.md inside the permitted root. Do not overwrite locked data. Set HOME, TMPDIR, XDG_CACHE_HOME to that directory, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1. Use python3 -B for each invocation below.

1. breed_arena.py then probe.py. The GPU graph requires CUDA. The archived pilot is not a parent. GPU and library differences can alter ES rankings.
2. For lr in .0003 .001 .003 run `DEV_ADAM=$lr python3 -B run_g1.py dev$lr` and check calibrate.py. Do not export DEV_ADAM for formal runs.
3. freeze.py then `python3 -B run_g1.py raw >formal.log`. Run counter.py, analysis.py, sweep.py, plot_g1.py and verify.py. Hash the final archive after metrics and report exist and verify again. Timings, serialization and generated file metadata vary.
4. Raw filenames use body 0 Arm / 1 Bot, mode index in LOCK.md, seed. Inherited stiff and maturity fields both record the recruitment proxy. SNR is recorded only for ECM and Static, with zero placeholders elsewhere. Use the contrasts table for inference. Probe columns are error, maximum ground depth, goal, action and clean state.

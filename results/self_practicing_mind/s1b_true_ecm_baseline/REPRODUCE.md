# S1b replication notes

Use Python with NumPy, SciPy, pandas, PyTorch, MuJoCo 4.0.0 and Matplotlib. Work in the S1b directory only. For analysis and verification of the sealed run use

```sh
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B verify.py
```

Verification checks the complete injection records against the trace hashes, freshly repeats ten injected prefixes including Static pretraining, replays every primary physics substep and recomputes all statistics. The full injected twin runs were performed by counter.py with formal.log as a completion signal. They compare all arrays byte for byte except wall time. The figure and tables can be regenerated with family.py and plot_s1b.py in a separate copy under this directory to preserve the sealed artifacts.

For a clean simulation replication in an empty subdirectory here, copy the locked sources, LOCK.md, calibration.log and frozen.json. Restore analysis.locked.txt under the name analysis.py for the simulation lock check. Run `python3 -B run_s1b.py raw >formal.log`, then `python3 -B counter.py >counter.log`. For analysis restore the corrected analysis.py and retain analysis.locked.txt. The correction after lock is exactly one malformed keyword argument in the descriptive first recruitment gap. verify.py validates the original SHA and the single-line substitution. No simulator, metric definition, primary contrast, or decision changed. Wall times and archive hashes depend on the run.

Each NPZ is body_mode_seed. Body 0 is Arm and body 1 Bot. Mode IDs are in LOCK.md. The first dimension is a frame at 50 Hz. Winner is recorded before action. Gate, stiffness, maturity, latest SNR, cumulative steps and predictor error follow observation. Sub holds four 5 ms samples of qpos, qvel and ground depth in meters, including the endpoint depth maximum on sample four. Probe holds 2 × 600 frames of error, depth, goal, action and clean observation. Stage boundaries are evaluation offsets only. A first0_ms of 15000 denotes censoring and zero may denote uninterrupted use of cell 0. diagnostics.py tests actual displacement before counting fast returns.

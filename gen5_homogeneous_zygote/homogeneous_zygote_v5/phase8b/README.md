# Phase 8B engine

From the workspace root run

```bash
python3 -B homogeneous_zygote_v5/phase8b/recheck_8b.py --readonly --full
```

The verifier has no GPU or Colab calls. It uses the original working tree for upstream verification, GCC/G++ 13, OpenMP, libcrypto, MuJoCo 4.0.0 headers and shared object from the Python distribution, Python 3.12, NumPy, pytest and libclang (set `LIBCLANG_PATH` to its shared object if necessary). Compilers, library paths and system binaries can change the frozen executable hashes. The full mode reconstructs the CPU training ledgers and compares the two 16-worker archived replays with another CPU pass, including the signed socket tests. Temporary files are outside the evidence tree. Use the supplied Python environment and keep assertions enabled. Checks of the pinned upstream tree require its original snapshot.

## Boundary

- `kernel.hpp` is the whole inherited mechanism. A DNA word has 16 bytes. Low nibble comes first, each decoded as unsigned value minus eight. `Body<NS,NA>` only reserves maximum storage for ports. Its runtime dimensions determine loop limits, never gene offsets. The online API takes an opaque array of signed samples, the program, a treatment mask, private randomness at birth, and one scalar net flux. There is no controller pointer to a plant.
- `nursery.hpp` defines generated food and mechanical dynamics in the selection domain only. `batch.cu` and `cpu.cpp` implement the four-entrant race using shuffle reductions or an independent C++ seat loop. Both share the integer development and training dynamics. `evolve.py` records all candidates, summed ledger terms and per-island per-line per-generation SHA-256 over the 96 × 64 individual accounts in common world order. `pedigree.py` independently reconstructs inheritance and the final runoff from the frozen initial random streams. `train_pair.py` is provenance for the original live GPU launch only.
- `plants.hpp` owns the held-out simulator, including the physical termination condition. `examine.cpp` owns the life ledger. `scratch.hpp` is the separate target-shaped linear ES baseline. It cannot act on behalf of an inherited candidate. `seal_inputs.py` only allowed primary creation after locking DNA, inputs, tests, binary hashes and world identifiers.
- `readout.py` produces the predeclared statistics. `diagnose.py` and `supplement.py` provide explicitly post-primary analysis. `visuals.py` generates local SVG and HTML. Online and scoring paths do not import any prior model.
- `unit.cpp` tests the homogeneous dynamics and metamorphic symmetry. `apparatus.cpp` scans known excitation of isolated mechanical fixtures. The latter knows the fixture geometry and is excluded from both training and the assay. `ast_gate.py` audits declarations, calls, references and Python imports. `tests/test_phase8b_audit.py` also rederives the exact paired test using grouped binomial factors. `tests/browser_check.py` is optional local visual QA.

## Data format

All paths below are relative to `results/homogeneous_zygote_v5/phase8b`.

- `selection/{local,cloud}/island_I.npz` contains `pop[128,2,96,16]`, `totals[128,2,96,12]` and `ledgers[128,2,32]`. See `selection/GENOMES.json` for the column order. SHA records cover the order-restored array of individual 12×int32 accounts. Each digest covers a full 64-world × 96-candidate slab in one island, line and generation. The duplicate site is not counted twice.
- `assay/panel.bin` has 185,856 rows of 512 bytes, each 60 little-endian binary64 fields and a 32-byte digest. The order is domain, world, arm, trial. H1/H2/H3 have seven arms. Pasture has one. See `readout.LAYOUT` for the schema. Dead slots carry cumulative status and exposure but never a fabricated action or trajectory. Hashes cover sampled input, command, after-delay actuation, physical substeps, scalar outcomes and the active network at each trial end. The binary stores exact per-trial ledgers and trajectory digests. Per-step states can be reconstructed by replay.
- `score/curves.csv` contains 33 points per series. `score/holm.csv` is the only primary inferential family. `score/cells.csv` uses budget −1 for each life's last observable trial, otherwise the number of prior trials, conditional on survival. A 16-component bundle is one ordered contact with 16 scalar weights and 16 eligibility traces. `score/microscope.json` also counts scalar contacts and excludes inactive slots.
- `assay/socket.csv` is the signed constant-goal bench. `diagnostic/balanced.csv` is the separate changing-input unit challenge. The supplementary reader in `passive.py` inserts only const observation calls in a disposable copy of the assay driver. Its results in `diagnostic/telemetry.csv` are accepted only after exact comparison of the entire original ledger. `ADDITIONAL_TEST.md` covers the changing-input bench. `OBSERVATION.md` covers the passive reader. `evidence.html` is a standalone interactive view.

## Limits

Solo test outcomes and the two paired clamps are results, not selection signals. A verifier PASS attests to reproducibility. The scientific decision on §7.2 is reported separately. No further training or scaling experiment is part of the recheck.

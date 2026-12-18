# Data and verification guide

[Results](README.md) · [中文索引](index.zh-CN.md) · [Release hashes](artifacts.sha256)

This is a portable **evidence subset** of the Gen 5 studies from 11B through 49P. It includes the episode ledgers for the two most recent studies, selected older tables, implementation files, frozen weights and edited study notes. Full trajectories, every intermediate checkpoint, machine-specific run controls, correspondence, private drafts and unused evaluation data stay outside the distribution.

## Provenance

- [Original archive fingerprints](seals.csv) identify the source archives, including interrupted attempts. 11B and 11C use the original upstream tree fingerprint. Subsequent entries identify each laboratory SHA256SUMS file. Those hashes refer to the original sets and cannot be regenerated from this subset.
- [Public SHA-256 list](artifacts.sha256) covers the data, source extracts, study notes and offline verification code shipped in this update. Its paths are relative to `gen5_homogeneous_zygote/`. Markdown has been edited for standalone reading. CSV text uses LF. The compiled-source inputs and program bytes retain their original content.
- [Variant inventory](variants.csv) maps 1,475 files in 124 historical build configurations to their source copies. Repeated files share one copy. A variant named `.` denotes the top of its build directory. The source folders also hold phase-specific probes. The map describes selected source and gene files, excluding executables, private orchestration and build logs.
- [48E plan](../../results/homogeneous_zygote_v5/phase48e_comprule/PLAN.public.json) · [48E lock](../../results/homogeneous_zygote_v5/phase48e_comprule/RECHECK_LOCK.public.json) · [49P plan](../../results/homogeneous_zygote_v5/phase49p_capcost/PLAN.public.json) · [49P lock](../../results/homogeneous_zygote_v5/phase49p_capcost/RECHECK_LOCK.public.json) are public excerpts. The original digests identify the full records. The clocks, original locking chronology and the full upstream tree require the laboratory archive.

## Commands

Run from `gen5_homogeneous_zygote/`. `verify_studies.py` uses only Python's standard library. `verify_capacity.py` also needs NumPy. Python optimizations disable assertions and are rejected by the capacity verifier.

```bash
python3 -B scripts/verify_studies.py
python3 -IB scripts/verify_capacity.py
```

To inspect the frozen W34 build inputs in a new directory, optionally run

```bash
python3 -B scripts/verify_studies.py --extract phase36p_learncurve W34 ./W34-source
```

The destination must be new. The extractor copies files and does not compile or execute them. For a stand-alone copy of the plot, use `python3 -B scripts/plot_payback.py > payback.svg`.

## Episode ledgers

[48E schema](../../results/homogeneous_zygote_v5/phase48e_comprule/SCHEMA.json) · [49P schema](../../results/homogeneous_zygote_v5/phase49p_capcost/SCHEMA.json) · [Independent verifier](../../scripts/verify_capacity.py)

Under `results/homogeneous_zygote_v5/` the two studies are `phase48e_comprule` and `phase49p_capcost`. In each, `dev` is the original screening set and `fresh` is the locked recheck. For 48E the ledger files are directly under each split. For 49P they are under `A` for snapshots and `B` for sequential histories.

Each `ledgers.xz` is the lossless concatenation of the original `.book` files in `grid.txt` order. `ledgers.csv` gives the slice identifier, uncompressed byte count and original SHA-256 for each member. Slice IDs in a recheck can have gaps. Decode as little-endian 64-bit floats with 25 columns. Record definitions match the [C++ ledger](../../homogeneous_zygote_v5/phase49p_capcost/arena.hpp). For example, this reads the first snapshot slice of 49P from the Gen 5 directory.

```python
import csv
import hashlib
import lzma
from pathlib import Path

import numpy as np

base = Path("results/homogeneous_zygote_v5/phase49p_capcost/fresh/A")
with (base / "ledgers.csv").open(newline="") as f:
    meta = next(csv.DictReader(f))
with lzma.open(base / "ledgers.xz") as f:
    data = f.read(int(meta["bytes"]))
assert hashlib.sha256(data).hexdigest() == meta["sha256"]
episodes = np.frombuffer(data, "<f8").reshape(128, 2, -1, 25)
```

- Snapshot axes are base world, rule sign in 49P only, physical episode and field. Main slices start with five demonstration records followed by the seen query and the unseen branches. The clone has one demonstration. The independent-outcome marginal averages two physical alternatives for each unseen query. The independent draw picks one using `assignment.csv`. Neither adds worlds.
- Sequential ledgers contain 256 rows of 47 records per slice. Each row starts with one demonstration and alternates 23 question records with 23 paid dark intervals. `delivery.xz` concatenates signed int8 feedback for the same slices, shaped `[slices,256,23,50]`. The last intake before reset still changes energy but never reaches another decision. The verifier checks this distinction.
- `hand_states.npz` contains NumPy arrays with no pickled objects. For each load `M`, `demo_M` holds the 4-channel right-hand spectra at the delivery tick of the M+1 demonstrations. `a_query_M` and `b_query` hold the initial right-hand test cues. `a_state_M_N` is the post-demonstration state with shape `[256,N,10]`. `b_state_4`, `b_state_8` and `b_state_11` are 24 boundary states per history for the 16-cell and 36-cell shared runs and the 36-cell misleading run. These slices support post hoc storage and readout checks.
- Other `.csv.xz` files are ordinary XZ-compressed CSVs. The schema and column lists describe the original formats, including fields or large artifacts outside this edition. Use the file inventory for actual availability.

## What the checks cover

`verify_capacity.py` regenerates the hand program using [its exact builder](../../homogeneous_zygote_v5/phase48e_comprule/hand.py), compares both training arms with the archived initial and final quantized weights, and re-estimates the reported contrasts from ledger entries. It checks the 23 levels of the energy curve and recomputes the 80% feedback budgets from the paid histories. It verifies the sign-balanced comparisons using 128 base worlds, and checks the smaller model's 15 ready queries per life against stored states.

The verifier never simulates a new world or retrains a controller. It checks the archived outputs and selected state evidence. Independent replay of every optimizer step, every noisy input, the complete trajectories and all historical tests would need additional assets. The 48E and 49P C++ and Python method sources document what ran. Their `guard.py` is a publication-only adapter for reading files. The published `keys.py` contains the corresponding block constants. The laboratory launchers are omitted.

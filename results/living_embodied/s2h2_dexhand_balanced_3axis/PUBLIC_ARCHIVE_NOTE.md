# Public Archive Note (`s2h2_dexhand_balanced_3axis`)

To keep this public GitHub repository compact, **227** regenerable per-tick raw trajectory dump arrays under `raw/` (`>= 2 MiB` each, totaling **1591.0 MiB**) are omitted from the Git tree while keeping the original `checksums.sha256` manifest intact.

All other **90 / 90** archived files (41.9 MiB) — including 100% of C++17/Python/Warp source code, MuJoCo XML hand/object models, lock files, frozen 256 B champion DNAs, 120-gen PGPE records, full `results/*.csv` / `*.json` tables (including 1,968 Holm tests & 183,936 trajectory SHA-256 hash ledgers), publication figure, `verify.py`, `SOLVER.md`, and `REPORT.md` — match `checksums.sha256` bit-for-bit.

Every omitted native trajectory dump can be deterministically regenerated locally from the included C++17 source, XML bodies, and frozen champion DNAs.

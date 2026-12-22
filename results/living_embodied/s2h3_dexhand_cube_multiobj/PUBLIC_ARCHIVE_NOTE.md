# Public Archive Note (`s2h3_dexhand_cube_multiobj`)

To keep this public GitHub repository compact, **398** regenerable per-tick raw trajectory dump arrays under `raw/` (`>= 2 MiB` each, totaling **2360.6 MiB**) are omitted from the Git tree while keeping the original `checksums.sha256` manifest intact.

All other **203 / 203** archived files (84.1 MiB) — including 100% of C++17/Python/Warp source code, MuJoCo XML hand & non-spherical object models, lock files, frozen 256 B champion DNAs, PGPE generation records, `attempt1/` audit, full `results/*.csv` / `*.json` tables (1,004 Holm tests & 219,648 trajectory SHA-256 hash ledgers), publication figure, `verify.py`, and `REPORT.md` — match `checksums.sha256` bit-for-bit.

Every omitted native trajectory dump can be deterministically regenerated locally from the included C++17 source, XML bodies, and frozen champion DNAs.

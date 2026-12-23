# Public Archive Note (`s2h3b_phylo_cube_multiobj`)

To keep this public GitHub repository compact, **386** regenerable per-tick raw trajectory dump arrays under `raw/` (`>= 2 MiB` each, totaling **2622.4 MiB**) are omitted from the Git tree while keeping the original `checksums.sha256` manifest intact.

All other **110 / 110** archived files (60.0 MiB) — including 100% of C++17/Python/Warp source code, MuJoCo XML hand & non-spherical object models, lock files, frozen 256 B champion DNAs, 90-gen adaptive PGPE records, full `results/*.csv` / `*.json` tables (1,480 Holm tests & 273,120 trajectory SHA-256 hash ledgers), publication figure, `verify.py`, and `REPORT.md` — match `checksums.sha256` bit-for-bit.

Every omitted native trajectory dump can be deterministically regenerated locally from the included C++17 source, XML bodies, and frozen champion DNAs.

# Public Archive Note (`s15r9b_basal_atp_blind`)

Because GitHub enforces a 100 MiB single-file limit, two uncompressed raw trajectory dumps listed in `checksums.sha256` are intentionally omitted from this public Git repository:

- `raw/records.npy` (192.15 MiB) — SHA-256: `247691759c548c6913f901f8fdc988c0e919c59708dec78ba7c509fc4434d406`
- `raw/timing.npy` (234.01 MiB) — SHA-256: `0d03a6615607e469bc2ef4404a6519457b46cf5df72d09013b3d40cff78652e2`

All other **62 / 62** files — including all native C++17 source code, XML bodies, frozen champions (`armA/B/C.f32`), lock files, `results/*.csv`, `results/summary.json`, `results/audit.json`, `figures/s15r9b_basal_atp_blind.png`, and `REPORT.md` — match `checksums.sha256` bit-for-bit. Both omitted arrays can be deterministically regenerated locally via the included C++17 native binary (`build.sh` + `pipeline.py`).

"""Byte-level pins for original V4 dependencies and manifest-level pins for the large 2D archives."""

from pathlib import Path
import hashlib
import json
import subprocess

BASE = Path(__file__).resolve().parents[2]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot():
    files = {}
    release = subprocess.check_output(
        ["git", "-C", str(BASE / "release/basic-mind"), "rev-parse", "HEAD"], text=True
    ).strip()
    assert release == "f31ddf68dff64194f9cfd84b2b6b6ed7799283ac"
    for stem in ("native_embodied_brain_v4", "results/native_embodied_brain_v4"):
        for path in sorted((BASE / stem).rglob("*")):
            if "phase7d" not in path.relative_to(BASE / stem).parts and path.is_file():
                files[str(path.relative_to(BASE))] = digest(path)
    for p in [
        BASE / "docs" / "NORTH_STAR_V2_DIGITAL_GENOME.md",
        BASE / "docs" / "NATIVE_EMBODIED_BRAIN_V4_PHASE7C_BIS_REPORT.md",
    ]:
        files[str(p.relative_to(BASE))] = digest(p)
    dirs = {}
    root = BASE / "results/fast_track/embodied_cell_evolution"
    stages = [next(iter(root.glob(f"development_d{i}_*"))) for i in range(1, 171)]
    stages += [BASE / "fast_track/embodied_cell_evolution/development" / f"cmg{i}" for i in range(1, 5)]
    for p in stages:
        dirs[str(p.relative_to(BASE))] = [
            p.stat().st_mode & 511,
            digest(p / "SHA256SUMS") if (p / "SHA256SUMS").exists() else None,
        ]
    return dict(release=release, files=files, archives=dirs)


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2, sort_keys=True))

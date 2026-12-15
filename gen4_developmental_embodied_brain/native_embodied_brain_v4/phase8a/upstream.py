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
    assert release == "050865323a5385d8b667bc7e22ed77101b90720e"
    for stem in ("native_embodied_brain_v4", "results/native_embodied_brain_v4"):
        for path in sorted((BASE / stem).rglob("*")):
            if "phase8a" not in path.relative_to(BASE / stem).parts and path.is_file():
                files[str(path.relative_to(BASE))] = digest(path)
    for p in [
        BASE / "docs" / "V4_PHASE7D1_HANDOFF.md",
        BASE / "docs" / "V4_PHASE7D2_HANDOFF.md",
        BASE / "docs" / "V4_PHASE7D4_HANDOFF.md",
        BASE / "docs" / "V4_PHASE7D3_HANDOFF.md",
        BASE / "docs" / "CONTINUOUS_META_GENOME_C9_HANDOFF.md",
        BASE / "docs" / "CONTINUOUS_META_GENOME_C10_HANDOFF.md",
        BASE / "docs" / "NORTH_STAR_V2_DIGITAL_GENOME.md",
        BASE / "docs" / "NATIVE_EMBODIED_BRAIN_V4_PHASE7C_BIS_REPORT.md",
    ]:
        files[str(p.relative_to(BASE))] = digest(p)
    dirs = {}
    root = BASE / "results/fast_track/embodied_cell_evolution"
    stages = [next(iter(root.glob(f"development_d{i}_*"))) for i in range(1, 195)]
    stages += [
        BASE / "fast_track/embodied_cell_evolution/development" / f"cmg{i}"
        for i in range(1, 11)
    ]
    for p in stages:
        dirs[str(p.relative_to(BASE))] = [
            p.stat().st_mode & 511,
            digest(p / "SHA256SUMS") if (p / "SHA256SUMS").exists() else None,
        ]
    validated = {}
    for phase in ("phase7d", "phase7d2", "phase7d3", "phase7d4"):
        path = BASE / "results/native_embodied_brain_v4" / phase / "SHA256SUMS"
        lines = path.read_text().splitlines()
        for line in lines:
            sha, fname = line.split(maxsplit=1)
            assert (files[fname] if fname in files else digest(BASE / fname)) == sha, (
                fname
            )
        validated[phase] = len(lines)
    assert validated["phase7d2"] == 231 and validated["phase7d3"] == 298
    assert validated["phase7d4"] == 378
    cmg = {
        str(q.relative_to(BASE)): digest(q)
        for d in stages[-10:]
        for q in sorted(d.rglob("*"))
        if q.is_file()
    }
    return dict(
        release=release, cmg=cmg, files=files, archives=dirs, validated=validated
    )


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2, sort_keys=True))

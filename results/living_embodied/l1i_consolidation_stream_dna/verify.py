"""Recompute development audits and check the integrity manifest. Run with -B."""

from audit import *

if not __debug__:
    raise RuntimeError("assertions must be on")


def main():
    import subprocess

    subprocess.run(["bash", "check_build.sh"], check=True)
    lines = Path("checksums.sha256").read_text().splitlines()
    for line in lines:
        expected, p = line.split("  ", 1)
        if digest(p) != expected:
            raise RuntimeError(f"checksum mismatch {p}")
    record = json.loads(Path("results/audit.json").read_text())
    assert not any(
        Path(p).exists()
        for p in [
            "LOCK.md",
            "results/summary.csv",
            "results/unseen_rear_summary.csv",
            "results/contrasts.csv",
        ]
    )
    fresh = audit(record["run"])
    assert record == fresh
    assert not fresh["dev_pass"], "Protocol branch requires lock and formal testing"
    print(
        "Integrity and development audits PASS. Full physics replay max error",
        fresh["independent_replay_max_mm_s"],
        "mm/s",
    )
    print("Pre-gate failed:", [k for k, g in fresh["gates"].items() if not g["pass"]])
    print("No formal or unseen rear runs.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

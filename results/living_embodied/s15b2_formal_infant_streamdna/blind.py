"""One-shot formal entry. No formal inputs are inspected until all locks exist."""

import json
from pathlib import Path
from evolve import check, R


def admission():
    if not Path("LOCK.md").is_file():
        raise SystemExit("SEALED: no LOCK.md")
    for name in (
        "initial",
        "protocol",
        "training",
        "frozen",
        "dev",
        "analysis",
        "gate1",
        "lock",
    ):
        check(name)
    a = json.loads((R / "gate1_audit.json").read_text())
    s = json.loads((R / "gate1_summary.json").read_text())
    assert __debug__ and a["engineering_pass"] and a["gate1_pass"]
    assert s["gate1"]["science_pass"] and all(s["gate1"]["criteria"].values())
    assert not s["blind_opened"] and a["dev_digest_matches"] == 96
    assert max(a["max_original_p99_ms"], a["max_replay_p99_ms"]) < 0.2


if __name__ == "__main__":
    admission()
    check("formal")
    from formal import run_once

    with open("blind.started", "x") as marker:
        marker.write(Path("lock.sha256").read_text())
    run_once()

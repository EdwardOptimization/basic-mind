"""Wait for an event without sending intermediate output to the conversation."""

import sys, time
from pathlib import Path

generation = int(sys.argv[1])
while True:
    event = Path(f"raw/generations/v{generation:03d}.npz")
    log = Path("raw/evolution.log").read_text()
    if "Traceback" in log:
        raise SystemExit(log)
    if event.exists():
        print("completed", generation, "search lives", generation * 192)
        break
    time.sleep(10)

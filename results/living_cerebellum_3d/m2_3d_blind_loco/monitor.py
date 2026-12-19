"""Replay complete batches in order while the GPU continues."""

from audit import *
import time, zipfile

isolate()
checks = []
for s in range(31, 36):
    for name in names:
        p = Path(f"raw/{s}_{name}.npz")
        deadline = time.monotonic() + 300
        while not zipfile.is_zipfile(p):
            if time.monotonic() > deadline:
                raise TimeoutError(p)
            time.sleep(3)
        checks.append(replay(p))
        print(checks[-1], flush=True)
Path("results/audit.json").write_text(
    json.dumps(summarize(sorted(checks, key=lambda z: z["file"])), indent=2)
)

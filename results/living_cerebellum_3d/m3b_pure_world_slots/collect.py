"""Replay completed files as they arrive, then assemble the audit."""

import time, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from replay import replay
from audit import *


def collect():
    futures = {}
    with ProcessPoolExecutor(4) as pool:
        while True:
            for f in sorted(Path("raw").glob("*.npz")):
                if f not in futures and time.time() - f.stat().st_mtime > 2:
                    futures[f] = pool.submit(replay, f)
            if len(futures) == 10:
                break
            time.sleep(3)
        for f, task in futures.items():
            print("replayed", task.result(), flush=True)
    for file in ["analysis_checked.py", "stages.py"]:
        subprocess.run([sys.executable, "-B", file], check=True)
    from independent import verify_tables

    audit = inspect_raw()
    verify_tables()
    audit["replay_files"] = len(futures)
    from counter_checked import counter

    audit["counter"] = counter()
    Path("results/audit.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    collect()

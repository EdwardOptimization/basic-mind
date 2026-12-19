"""Record GPU observations for the remaining duration of the one formal process."""

import subprocess, time, csv, sys
from pathlib import Path

pid = sys.argv[1]
with open("gpu.csv", "w") as f:
    out = csv.writer(f)
    out.writerow(["timestamp", "device_MiB"])
    while Path("/proc/" + pid).exists():
        v = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        out.writerow(v.split(", "))
        f.flush()
        time.sleep(5)

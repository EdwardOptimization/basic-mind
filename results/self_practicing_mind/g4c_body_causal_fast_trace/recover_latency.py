"""Rebuild latency summary from the completed traces after tuple unpack failure."""

from eval_g4c import *

d = locked()
rows = [
    (i, dict(np.load(path(i, n, s)))) for s in d["seeds"] for n in NS for i in range(5)
]
stats = dict(
    p99_ms={
        ARMS[i]: np.percentile([r["ns"] for j, r in rows if j == i], 99) / 1e6
        for i in range(4)
    },
    frozen_weight_changes=sum(int(r["changes"]) for j, r in rows),
    device="CPU",
    peak_reserved_bytes=0,
    mujoco=mj.__version__,
    torch=str(torch.__version__),
)
print(stats)
json.dump(stats, open("results/latency_memory.json", "x"), indent=2)

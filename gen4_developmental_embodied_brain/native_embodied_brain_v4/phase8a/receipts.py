"""Create the offline receipts after the last independent process has exited."""

import json
import os
from .panel import R, MODEL
from .evidence import audit
from .upstream import snapshot
from .analysis import export


def latency():
    import torch
    import numpy as np
    from native_embodied_brain_v4.phase7c_bis.run_phase7cbis_benchmark import (
        measure_1thread_cpu_latency_ms,
    )
    from native_embodied_brain_v4.phase7d4.checkpoint import safe, materialize

    torch.set_num_threads(1)
    s = materialize(safe(MODEL))
    with np.load(R / "primary/C00/tape.npz", allow_pickle=False) as tape:
        shared = tape["obs"][0, 0].copy()
    a = s.full_agent
    a.clear_consolidated_theta()
    return dict(
        mode="isolated synthetic repeated-input latency directly on frozen Full. No physics.",
        sample="primary/C00 first public row",
        cpus=sorted(os.sched_getaffinity(0)),
        trials=[
            measure_1thread_cpu_latency_ms(a, shared, n_warmup=30, n_steps=200)
            for _ in range(3)
        ],
    )


if __name__ == "__main__":
    perf = latency()
    print(perf["trials"], flush=True)
    receipts = audit()
    print(receipts["per_run"], flush=True)
    b = (R / "upstream.before.json").read_bytes()
    a = (json.dumps(snapshot(), indent=2, sort_keys=True) + "\n").encode()
    assert a == b
    (R / "upstream.after.json").write_bytes(a)
    export({"replay_audit.json": receipts, "isolated_cpu.json": perf})

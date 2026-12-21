"""Graph wall-clock timing after a complete healthy and storm prefix."""

import runtime
import gc, json, time
import numpy as np
import warp as wp
from gpu_engine import Engine, init

SIZES = (1024, 2048, 4096, 8192, 16384)


def once(body, W, mode):
    dev = wp.get_device("cuda:0")
    wp.synchronize()
    baseline = dev.total_memory - dev.free_memory
    e = Engine(body, W, mode, start=8201, storm_and_injury=True, audit=True)
    ids = np.arange(W)
    jobs = np.column_stack(
        (ids % 3 if body == "quad" else np.full(W, 3), ids % 16, np.zeros(W, int))
    )
    g = np.load(runtime.B2 / "raw/infant_streamdna.npz")["g"]
    dna = np.tile(g, (W, 1))
    if mode == "B":
        dna = np.column_stack((dna, np.linspace(-2, 2, W, dtype="f")))
    e.prepare(dna, jobs)
    e.launch(3000)
    wp.synchronize()
    used = [dev.total_memory - dev.free_memory]
    times = []
    for _ in range(3):
        t = time.perf_counter()
        e.launch(500)
        wp.synchronize()
        times.append(time.perf_counter() - t)
        used.append(dev.total_memory - dev.free_memory)
    e.collect(4500)
    assert e.stats["checks"] == int((jobs[:, 0] != 2).sum()) * 1500 * 4 * 2
    assert np.isfinite(e.brain.syn.numpy()).all() and e.brain.syn.numpy()[0].any()
    if mode == "B":
        values = e.atlas.values.numpy()
        assert np.isfinite(values).all() and np.allclose(
            values[:, 0] * values[:, 1], values[:, 2]
        )
    rate = W * 6000 / sum(times) * 1e-6
    return dict(
        body=body,
        mode=mode,
        seconds=times,
        timed_ticks=1500,
        warmup=3000,
        msps=rate,
        speedup=rate / 3.33,
        vram_MiB=max(used) / 2**20,
        increment_MiB=(max(used) - baseline) / 2**20,
        **e.stats,
    )


def measure():
    init()
    rows = []
    for body in ("quad", "crawler"):
        for mode in "AB":
            for W in SIZES:
                gc.collect()
                wp.synchronize()
                limit = wp.get_mempool_release_threshold("cuda:0")
                wp.set_mempool_release_threshold("cuda:0", 0)
                wp.synchronize()
                wp.set_mempool_release_threshold("cuda:0", limit)
                row = once(body, W, mode)
                print(row, flush=True)
                rows.append(row)
                (runtime.ROOT / "results/throughput.json").write_text(
                    json.dumps(rows, indent=2)
                )
    return rows


if __name__ == "__main__":
    measure()

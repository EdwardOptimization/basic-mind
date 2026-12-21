"""Drive the independent XML batches on separate CUDA streams."""

import runtime
import numpy as np
import warp as wp
import time
from gpu_engine import Engine, init
from protocol import score


class Batch:
    def __init__(self, num, start):
        self.seed_count = 1 if start == 8201 else 8
        self.engines = []
        self.streams = []
        for body, width in [("quad", 3), ("crawler", 1)]:
            self.engines.append(
                Engine(body, num * width * self.seed_count, start=start)
            )
            self.streams.append(wp.Stream("cuda:0"))
        wp.synchronize()

    def run(self, genes, gen=0):
        n = self.seed_count
        for e, stream in zip(self.engines, self.streams):
            f = np.arange(3) if e.n == 8 else np.array([3])
            fields = np.tile(np.repeat(f, n), len(genes))
            seeds = (gen + 5 * fields) % 16 if n == 1 else np.arange(e.W) % n
            jobs = np.column_stack((fields, seeds, np.zeros(e.W, "i")))
            with wp.ScopedStream(stream):
                e.prepare(genes.repeat(len(f) * n, 0), jobs)
        wp.synchronize()
        # No array reads, writes or host-side phase changes within the rollout.
        a, b = self.engines
        sa, sb = self.streams
        events = [(wp.Event(), wp.Event()) for _ in range(2)]
        for block, offset in enumerate(range(0, 16500, 64)):
            ea, eb = events[block % 2]
            if block >= 2:
                while not (ea.is_complete and eb.is_complete):
                    time.sleep(0.003)
            for _ in range(min(64, 16500 - offset)):
                wp.capture_launch(a.graph, stream=sa)
                wp.capture_launch(b.graph, stream=sb)
            sa.record_event(ea)
            sb.record_event(eb)
        while not (sa.is_complete and sb.is_complete):
            time.sleep(0.003)
        wp.synchronize()
        c = np.concatenate(
            [e.collect().reshape(len(genes), -1, n, 10) for e in self.engines], 1
        )
        assert np.all(
            c[:, :, :, 9] == np.array([96000, 96000, 0, 96000])[None, :, None]
        )
        self.audit = [e.stats for e in self.engines]
        return c


def replay():
    g = np.load(runtime.B2 / "raw/infant_streamdna.npz")["g"]
    b = Batch(1, 8001)
    t = time.monotonic()
    c = b.run(g[None])
    print(time.monotonic() - t, b.audit, c, c.mean((0, 2)), score(c))
    return c, b.audit


if __name__ == "__main__":
    init()
    c, a = replay()
    np.save("results/gpu_replay.npy", c)
    import json

    open("results/gpu_replay.json", "w").write(json.dumps(a))

import runtime
import numpy as np
import gpu_engine as ge
from gpu_engine import wp
from streams import gpu_data


def batch(dna, L, g):
    assert L == 180 and dna.shape == (4, 2, 256, 208) and 1 <= g <= 75
    wx, go = gpu_data(g)
    f, a, r, c, s = np.indices((4, 4, 2, 256, 2)).reshape(5, -1)
    jobs = np.column_stack((f, 2 * r + s, a, np.full_like(a, L))).astype("i")
    data = dna[a, r, c]
    return [(data[k], jobs[k], wx, go) for k in [slice(12288), slice(12288, None)]]


def construct(args):
    engines = []
    for body, arg in zip(("quad", "crawler"), args):
        e = ge.Engine(body, len(arg[0]))
        e.capture(arg)
        engines.append(e)
    return engines


def launch(eng, key, ticks):
    for _ in range(ticks):
        for e in eng:
            wp.capture_launch(e.graph[key], stream=e.stream)
    wp.synchronize()

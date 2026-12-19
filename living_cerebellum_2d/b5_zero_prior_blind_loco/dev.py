from run_b5 import *

from scan4 import grid as g4
from scan5 import grid as g5

grid = [g4[4], g4[6], g4[8], g5[2], g5[13]] + [
    [a, w, h, 0.1, 0.001, 8, 0.08]
    for a, w, h in [(0.7, 12.57, 1.57), (0.9, 15, 1.4), (0.9, 14, 1.8), (1.2, 15, 1.65)]
]
if __name__ == "__main__":
    for seed in (1, 2):
        for n in (3, 4):
            f = episode(seed, "dev", n, 5100000 + seed * 1000 + n, grid)
            np.savez(f"dev/{seed}_{n}.npz", **f)
            v = f["data"][..., 0]
            print(
                seed,
                n,
                v[300:].mean((0, 2)).reshape(-1, 2),
                v.mean((0, 2)).reshape(-1, 2),
                flush=True,
            )

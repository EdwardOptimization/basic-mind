from run_b5 import *

grid = [
    [1.05, w, h, 0.1, b, pen, 0.10]
    for h in (1.55, 1.75)
    for w in [14, 16]
    for b, pen in [(0.0005, 2), (0.003, 8), (0.0002, 20)]
]
if __name__ == "__main__":
    for seed in (1,):
        for n in (3,):
            f = episode(seed, "dev", n, 5100000 + seed * 1000 + n, grid)
            np.savez(f"d6/{seed}_{n}.npz", **f)
            v = f["data"][..., 0]
            print(
                seed,
                n,
                v[300:].mean((0, 2)).reshape(-1, 2),
                v.mean((0, 2)).reshape(-1, 2),
                flush=True,
            )

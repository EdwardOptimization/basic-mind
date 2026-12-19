from run_b5 import *

grid = [
    [a, w, h, 0.08, 0.0005, pen, 0.10]
    for h in (1.55, 1.75)
    for a, w in [(0.85, 16), (1.05, 14), (1, 16), (1.15, 16)]
    for pen in [1, 16]
]
if __name__ == "__main__":
    for seed in (1,):
        for n in (3,):
            f = episode(seed, "dev", n, 5100000 + seed * 1000 + n, grid)
            np.savez(f"d5/{seed}_{n}.npz", **f)
            v = f["data"][..., 0]
            print(
                seed,
                n,
                v[300:].mean((0, 2)).reshape(-1, 2),
                v.mean((0, 2)).reshape(-1, 2),
                flush=True,
            )

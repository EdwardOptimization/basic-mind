from run_b5 import *

grid = [
    [1.05, 16, h, r, b, 8, 0.08]
    for h in (1.4, 1.65, 1.85)
    for r, b in [(0.1, 0.001), (0.1, 0.01), (0.5, 0.005), (1, 0.001)]
]
if __name__ == "__main__":
    for seed in (1,):
        for n in (3,):
            f = episode(seed, "dev", n, 5100000 + seed * 1000 + n, grid)
            np.savez(f"d4/{seed}_{n}.npz", **f)
            v = f["data"][..., 0]
            print(
                seed,
                n,
                v[300:].mean((0, 2)).reshape(-1, 2),
                v.mean((0, 2)).reshape(-1, 2),
                flush=True,
            )

from run_b5 import *

grid = [
    [1.2, w, h, 0.08, 0.0002, 0.3, 0.14]
    for h in (1.1, 1.45, 1.8, 2.1)
    for w in (12.56637, 15.7, 17)
]
if __name__ == "__main__":
    for seed in (1,):
        for n in (3,):
            f = episode(seed, "dev", n, 5100000 + seed * 1000 + n, grid)
            np.savez(f"d2/{seed}_{n}.npz", **f)
            v = f["data"][..., 0]
            print(
                seed,
                n,
                v[300:].mean((0, 2)).reshape(-1, 2),
                v.mean((0, 2)).reshape(-1, 2),
                flush=True,
            )

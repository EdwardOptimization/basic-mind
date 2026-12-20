from sim import *
import csv
from concurrent.futures import ThreadPoolExecutor

names = [
    "CrutchFree-StreamDNA",
    "Explore-Frozen",
    "RandomDNA",
    "Frozen-Base",
    "L1e-HandRef",
]


def trial(dna, random, tag):
    params()

    def task(pair):
        seed, k = pair
        if k == 4:
            z = np.load(f"raw/L1e-HandRef_{seed}.npy")
        else:
            z = life(random if k == 2 else dna, seed, mode=[0, 1, 0, 2][k])
        if k != 4:
            np.save(f"raw/{tag}_{names[k]}_{seed}.npy", z)
        return dict(arm=names[k], seed=seed, **summary(z))

    for seed in range(101, 105):
        streams(seed, 16500)
    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(task, [(s, k) for k in range(5) for s in range(101, 105)]))
    with open(f"results/dev_{tag}.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for name in names:
        print(
            name,
            *[
                f"{k}={np.mean([q[k] for q in rows if q['arm'] == name]):.2f}"
                for k in [
                    "healthy",
                    "storm",
                    "early",
                    "late",
                    "pure",
                    "rise",
                    "lag",
                    "fallen",
                    "duty",
                ]
            ],
        )


if __name__ == "__main__":
    tag = sys.argv[1]
    trial(
        np.load(f"raw/{tag}.npz")["dna"],
        np.load(f"raw/random_{tag[0]}.npz")["dna"],
        tag,
    )

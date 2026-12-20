from audit_data import *


def tables():
    data, a = compute()
    primary = np.genfromtxt("results/evolution.csv", delimiter=",", names=True)
    extra = np.genfromtxt("results/continuation.csv", delimiter=",", names=True)
    d = np.load("raw/evo_dna.npz")["dna"]
    e, t = load(arms[0])
    print("genes", d)
    print(
        "training s", primary["training_seconds"].sum(), extra["training_seconds"].sum()
    )
    print(
        "sps",
        30720 * 37000 / primary["training_seconds"].sum(),
        6144 * 66000 / extra["training_seconds"].sum(),
    )
    print(
        "extra",
        [
            (
                i,
                round(float(extra["validation_pure"][i]), 2),
                round(float(extra["validation_median"][i]), 2),
            )
            for i in [0, 16, 32, 48, 64]
        ],
    )
    print("extralast", extra["validation_pure"][-16:].mean())
    print(
        "dev by seed: healthy,early,late,pure,hits,fall,active,pure_active,return_ms,p99"
    )
    print(e[:, [0, 9, 8, 6, 7, 10, 14, 16, 4, 15]].round(4))
    print("per arm healthy,early,late,pure,median,falls,pure_caps,>=40")
    for k, m in data.items():
        print(
            k,
            m[:, [0, 9, 8, 6]].mean(0).round(3),
            np.median(m[:, 6]),
            m[:, 10].sum(),
            m[:, 7].sum(),
            (m[:, 6] >= 40).sum(),
        )
    print("training ablation")
    u = np.load("raw/ablation_full.npy")
    for name in ["full", "stateless", "dense"]:
        z = np.load("raw/ablation_" + name + ".npy")
        print(
            name,
            z[:, 6].mean(),
            np.median(z[:, 6]),
            (u[:, 6] > z[:, 6]).sum(),
            z[:, 10].sum(),
            z[:, 8].mean(),
        )
    print("track", np.load("raw/validation_final.npy")[:, 6])
    print("pure gate,weight,var,earliest fall, time at < 5 mm/s, state totals")
    for s, r in zip(seeds, t):
        p = r[13500:15000]
        fall = np.flatnonzero(r[:, 2] <= 0)
        print(
            s,
            np.round(
                [
                    p[:, 3].mean(),
                    p[:, 12].mean(),
                    p[:, 0].std(),
                    fall[0] / 50 if len(fall) else -1,
                    (abs(p[:, 0].reshape(30, 50).mean(1)) < 0.005).sum(),
                    p[:, 13].mean(),
                    p[:, 14].mean(),
                ],
                4,
            ),
        )
    print("damage windows", t[:, 3000:15000, 0].reshape(8, 8, 1500).mean((0, 2)) * 1000)
    print("C5", a["gate1"])


if __name__ == "__main__":
    tables()

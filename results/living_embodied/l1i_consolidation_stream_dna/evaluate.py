from lab import *
import csv, json

arms = [
    "Consol-StreamDNA",
    "NoConsol-StreamDNA",
    "Explore-Frozen",
    "RandomDNA",
    "Frozen-Base",
]


def params(seeds):
    pair = [np.load("raw/" + a + "_dna.npz")["dna"] for a in ["consol", "noconsol"]]
    return np.stack(
        pair
        + [
            initial
            + scale * np.random.default_rng([s, 9117]).standard_normal(44, dtype="f")
            for s in seeds
        ]
    )


def jobs_for(seeds):
    return [
        (k, i, front, a)
        for arm in range(5)
        for i in range(len(seeds))
        for k, a in [((0, 1, 0, i + 2, 0)[arm], (0, 1, 2, 0, 3)[arm])]
    ]


def extra(r):
    v = r[3000:15000, 0].astype("d")
    peak = np.max(np.convolve(v, np.ones(1500) / 1500, "valid"))
    return dict(
        peak_to_pure=v[-1500:].mean() / peak if peak > 0 else np.nan,
        sigma_first=r[3000:4500, 3].mean(),
        sigma_last=r[12000:13500, 3].mean(),
        p99_ms=np.percentile(r[:, 9], 99) / 1000,
    )


def evaluate(tag):
    assert not Path("LOCK.md").exists()
    seeds = dev
    dna = params(seeds)
    jobs = jobs_for(seeds)
    data = popdata(seeds)
    x, r = run(dna, data, jobs, True)
    np.savez(f"raw/dev{tag}.npz", dna=dna, x=x, r=r, seeds=seeds)
    with open(f"results/dev_summary{tag}.csv", "x") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", *cols, *extra(r[0])])
        for i, (y, h) in enumerate(zip(x, r)):
            w.writerow([arms[i // 8], seeds[i % 8], *y, *extra(h).values()])
    for a, arm in enumerate(arms):
        y = x[8 * a : 8 * a + 8]
        print(
            arm,
            "early/late/pure",
            y[:, 4:7].mean(0).round(1),
            "pure",
            y[:, 6].round(1),
            "med",
            np.median(y[:, 6]).round(1),
            "falls",
            y[:, 9].sum(),
            "switch",
            y[:, 8],
            "awake",
            y[:, 1:4].sum(0),
        )
    print("health", x[:8, 0].mean(), "p99 us", np.percentile(r[:8, :, 9], 99))
    Path(f"raw/dev_access{tag}.json").write_text(json.dumps(sorted(seen)))


if __name__ == "__main__":
    evaluate(int(sys.argv[1]))

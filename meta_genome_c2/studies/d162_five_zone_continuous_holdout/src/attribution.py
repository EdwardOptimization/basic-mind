"""Genetic accounting using the recorded D160 parent draws only."""

import numpy as np, csv
from evolve160 import *


def phen(population):
    p = population.astype("i4")
    # No actuation. Fixed comparison probes at the zygote's first b-band opportunity.
    # Arithmetic matches choose with no stress, n=1, mu=the initial observation.
    initial = np.array([116, 95, 95, 0, 0, 0, 0, 0])

    def chances(sign):
        sample = np.array([116, 95, 95, 115, 0, 0, 110 * sign, 0])
        projected = np.minimum(127, np.abs(p[:, 16:24] @ sample) // 32)
        gap = int(np.abs(sample - initial).sum())
        strength = (
            p[:, 92]
            + gap * (48 + p[:, 93]) // 256
            + np.trunc(projected * p[:, 95] / 64).astype(int)
        )
        threshold = (p[:, 96] + 48) // 32 + 16
        return np.clip(strength - threshold, 0, 64) / 64

    return np.stack(
        [
            (chances(1) + chances(-1)) / 2,
            p[:, 0],
            p[:, 9] - p[:, 10],
            p[:, 92],
            p[:, 95],
            (p[:, 106] + 48) // 3 + 1,
            np.count_nonzero(p[:, 108:112], axis=1),
            (226 + (p[:, 107] + 48) // 4) / 256,
            (p[:, 105] + 49),
            p[:, 22],
            p[:, 31],
        ],
        1,
    )


def evaluate(base, target):
    tags = [
        "cue_split_chance",
        "forward",
        "wall_weight_difference",
        "growth_bias",
        "salient_growth",
        "baseline_noise",
        "live_projections",
        "trace_retention",
        "gain_rate",
        "signal_z6",
        "receiver_z7",
    ]
    rows = []
    for c in range(16):
        k = 8 * c
        with np.load(
            base / ("local" if k % 32 < 21 else "cloud/out") / f"line_{k:03}.npz"
        ) as f:
            pay = f["pay"]
            elite = f["best"]
        p = founders(c)
        init = phen(p).mean(0)
        selection = sampling = mutation = 0
        for t in range(256):
            nxt, assign, score, rank, pa, swaps, mut = season(
                p, c, t, 0, pay[t].astype(np.int64)
            )
            equal(p[rank[0]], elite[t])
            current = phen(p)
            if t == 255:
                break
            n = min(int((score > 0).sum()), 48)
            keep = min(n, 12)
            selected = (
                current[rank[:keep]].sum(0) + (192 - keep) * current[rank[:n]].mean(0)
            ) / 192
            pool = p.reshape(192, -1, 4)
            crossover = pool[
                pa[np.arange(N)[:, None], swaps], np.arange(NGENE // 4)
            ].reshape(192, -1)
            realized = phen(crossover).mean(0)
            selection = selection + selected - current.mean(0)
            sampling = sampling + realized - selected
            mutation = mutation + phen(nxt).mean(0) - realized
            p = nxt
        assert np.allclose(
            init + selection + sampling + mutation, current.mean(0), atol=1e-9, rtol=0
        )
        for j, name in enumerate(tags):
            rows.append(
                [
                    c,
                    name,
                    init[j],
                    current.mean(0)[j],
                    current[rank[0], j],
                    selection[j],
                    sampling[j],
                    mutation[j],
                ]
            )
    with target.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            "cluster feature initial final champion selection sampling_and_crossover mutation".split()
        )
        writer.writerows(rows)
    for tag in tags:
        arr = np.array([r[2:] for r in rows if r[1] == tag])
        print(tag, arr.mean(0).round(5), int((arr[:, 3] > 0).sum()))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))

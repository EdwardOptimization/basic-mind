"""Post hoc description. Never used for selection or inference."""

import numpy as np
import pandas as pd


def diagnose():
    rows = []
    for seed in range(31, 36):
        for m in ["Snake6", "Quad8", "Hex12", "Alien5"]:
            f = np.load(f"raw/{seed}_{m}_A.npz")
            slots = f["slots"][:, 0]
            progress = f["progress"][:, :12]
            during = progress[:1200].reshape(30, 40, 12).mean(1) * 50000
            match = (slots[:30] == slots[-1]).all(axis=(-1, -2))
            assert (match.sum(0) == 1).all()
            for i in range(12):
                k = int(match[:, i].argmax())
                rows.append(
                    [
                        seed,
                        m,
                        i,
                        k,
                        during[k, i],
                        during[:, i].mean(),
                        progress[1200:, i].mean() * 50000,
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=[
            "seed",
            "machine",
            "body",
            "trial_zero_based",
            "selected_speed",
            "explore_speed",
            "hold_speed",
        ],
    )


if __name__ == "__main__":
    diagnose().to_csv("results/retention.csv", index=False)

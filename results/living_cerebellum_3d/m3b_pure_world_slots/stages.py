"""Descriptive, post-lock diagnostic of reuse and observation of ground contact."""

import numpy as np
import pandas as pd
from pathlib import Path


def stages():
    rows = []
    for path in sorted(Path("raw").glob("*.npz")):
        seed, name = path.stem.split("_")
        d = np.load(path)
        for p in range(7):
            ii = slice(180 * p, 180 * p + 180)
            k = d["active"][ii, :12]
            start = d["K"][180 * p - 1, :12] if p else np.zeros(12)
            s = d["obs"][ii, :12]
            rows.append(
                [
                    int(seed),
                    name,
                    p + 1,
                    (k < 0).mean(),
                    (k == 0).mean(),
                    ((k > 0) & (k <= start)).mean(),
                    (k > start).mean(),
                    (s[..., 11] > 0).any(-1).mean(),
                ]
            )
    return pd.DataFrame(
        rows, columns="seed body phase work prior old fresh sensed_contact".split()
    )


if __name__ == "__main__":
    stages().to_csv("results/stages.csv", index=False)

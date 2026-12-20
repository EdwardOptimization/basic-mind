from pathlib import Path
import numpy as np


def summarize(folder):
    rows = []
    for name in ["Quad8", "Hex12", "Alien5"]:
        values = []
        for seed in [1, 2]:
            c, e, a, z = [
                dict(np.load(f"{folder}/{seed}_{name}_{s}.npz")) for s in "CEAB"
            ]
            peak = max(x["depth"].max() for x in [c, e, a, z])
            inv = max((x["s"][:, :, 0, 4] >= 0).mean() for x in [e, a, z])
            values.append(
                [
                    50000 * a["progress"][:, :2].mean(),
                    a["hit"][:, :2].sum() / 2,
                    1000 * peak,
                    inv,
                    z["K"][-1].mean(),
                    np.mean([z["active"][803] == 0, z["active"][1203] == 1]),
                ]
            )
        rows.append(
            [
                name,
                *np.mean(values, 0)[:2],
                *np.max(values, 0)[2:4],
                *np.mean(values, 0)[4:],
            ]
        )
    return rows


if __name__ == "__main__":
    for folder in ["dev", "dev2"]:
        print(folder)
        for row in summarize(folder):
            print(*row)

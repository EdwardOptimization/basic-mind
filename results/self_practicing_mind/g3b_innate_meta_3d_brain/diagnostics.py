"""Descriptive summaries only. Uses saved trajectories, never steps physics."""

import pandas as pd
from eval_g3b import *


def run():
    rows = []
    for seed, n, i in tasks():
        with np.load(path(seed, n, i)) as z:
            x = z["actual"]
            g = z["g"][:, 11:]
            bad = z["bad"].item()
            for label, start, end in [
                ("early", 0, 200),
                ("pre", 200, 500),
                ("acute", 500, 550),
                ("post", 500, 1000),
            ]:
                a = slice(start, end)
                delta = x[a] - g[a]
                rmse = lambda d: np.sqrt(np.mean(d**2))
                r = z["reward"][a]
                rows.append(
                    [
                        seed,
                        n,
                        ARMS[i],
                        label,
                        rmse(delta[:, :2]),
                        rmse(delta[:, 2]),
                        rmse(delta[:, 3:5]),
                        rmse(delta[:, 5:]),
                        np.abs(z["u"][a, bad]).mean(),
                        z["sigma"][a].mean(),
                        r.mean(),
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns="seed n arm window tilt_rmse height_rmse heading_vector_rmse velocity_rmse abs_fault_port sigma score".split(),
    )
    df.to_csv("results/tracking.csv", index=False)
    print(df.groupby(["arm", "window"]).mean().round(5).to_string())


if __name__ == "__main__":
    run()

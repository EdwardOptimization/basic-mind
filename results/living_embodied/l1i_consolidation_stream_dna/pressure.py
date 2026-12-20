"""Post hoc ranking diagnostic. No candidate is run or selected for breeding."""

import numpy as np
import pandas as pd


def ranks(tag, gens):
    rows = []
    for gen in range(1, gens + 1):
        with np.load(f"raw/run{tag}_gen{gen}.npz") as rec:
            for arm, name in enumerate(("Consol", "NoConsol")):
                w = rec["train"].reshape(2, 10, 16, -1)[arm]
                pure = w[:, :, 6]
                peak = w[:, :, 7]
                loss = np.maximum(peak - pure, 0)
                wash = 0.3 * loss.mean(1) + 0.7 * loss[:, :10].mean(1)
                fitness = rec["score"][arm]
                for method, score in [
                    ("actual", fitness),
                    ("omit_wash", fitness + wash),
                ]:
                    j = score.argmax()
                    rows.append(
                        dict(
                            run=tag,
                            gen=gen,
                            arm=name,
                            ranking=method,
                            index=j,
                            front_pure=pure[j, :10].mean(),
                            front_median=np.median(pure[j, :10]),
                            front_peak=peak[j, :10].mean(),
                            front_low=(pure[j, :10] < 10).sum(),
                            all_falls=int(w[j, :, 9].sum()),
                            fitness=fitness[j],
                            wash=wash[j],
                        )
                    )
    return pd.DataFrame(rows)


def results():
    return pd.concat([ranks(2, 12), ranks(3, 14)], ignore_index=True)


if __name__ == "__main__":
    df = results()
    df.to_csv("results/dev_rank_audit.csv", index=False)
    print(df.groupby(["run", "arm", "ranking"]).mean().round(2).to_string())
    print(
        df.groupby(["run", "arm", "gen"])["index"]
        .nunique()
        .gt(1)
        .groupby(level=[0, 1])
        .sum()
    )

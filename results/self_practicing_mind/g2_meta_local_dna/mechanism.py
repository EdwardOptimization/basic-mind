import torch as t
import pandas as pd
from dna import step


def compare():
    rows = []
    for rule in ("random", "evolved"):
        p = t.load("raw/" + rule + "_dna.pt", weights_only=True)
        for mod in (0.0, 0.5, 1.0):
            w = t.zeros(1, 5)
            h = t.zeros(1, 5, 3)
            for i in range(64):
                g = t.tensor([[1.0, -1.0, (-1.0) ** i, 100.0, 100 * (-1.0) ** i]])
                z, h = step(p, w, g, h, t.full_like(w, mod), 0.002)
                rows.append([rule, mod, i, *(z - w)[0].tolist()])
                w = z
    return pd.DataFrame(rows, columns="rule mod tick pos neg alt large alt100".split())


if __name__ == "__main__":
    df = compare()
    df.to_csv("results/mechanism.csv", index=False)
    print(df[df.tick == 0])
    print(
        df[df.tick >= 32]
        .assign(alt=df.alt.abs(), alt100=df.alt100.abs())
        .groupby(["rule", "mod"])
        .mean()
    )

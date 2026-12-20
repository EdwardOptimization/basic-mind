"""Post-lock descriptive impulse response, separate from the fixed probe."""

from dna import step
import torch as t
import pandas as pd

rows = []
for name in ("evolved", "random"):
    p = t.load(f"raw/{name}_dna.pt", weights_only=True)[None]
    for mod in (0.0, 0.5, 1.0):
        g = t.cat([t.logspace(-8, 2, 101), -t.logspace(-8, 2, 101), t.zeros(1)])[None]
        w = t.zeros_like(g)
        h = t.zeros(1, g.numel(), 2)
        for j in range(64):
            z, h = step(p, w, g, h, t.full_like(g, mod), 0.002)
            if j in (0, 63):
                for grad, dw in zip(g[0].tolist(), (z - w)[0].tolist()):
                    rows.append((name, mod, j + 1, grad, dw))
            w = z
pd.DataFrame(rows, columns=["dna", "mod", "tick", "g", "dw"]).to_csv(
    "results/sweep.csv", index=False
)

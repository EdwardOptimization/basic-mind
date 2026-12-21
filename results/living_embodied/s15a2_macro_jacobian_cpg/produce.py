import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
from run import run
import numpy as np
from stats import calc, tables, dump, save

ts = [
    4,
    10,
    15,
    20,
    25,
    29,
    30,
    40,
    50,
    59,
    60,
    61,
    62,
    65,
    70,
    80,
    90,
    100,
    120,
    150,
    180,
    210,
    240,
    260,
    269,
    270,
    275,
    280,
    285,
    290,
    295,
    299,
    300,
    301,
    302,
    305,
    310,
    320,
    329,
]
tasks = [(i, j, a, 0) for a in range(5) for j in range(5) for i in range(8)]
data = run(np.loadtxt("params.txt"), tasks, 330, True, ts)
np.savez_compressed("results/dev.npz", **data)
z = calc(data)
records, diag = tables(data)
save("per_seed.csv", records)
save("diagnostics.csv", diag)
save("paired.csv", z["paired"])
print(z["core_counts"], z["healthy"], data["extra"][:, 0].max())
dump("summary.json", z)

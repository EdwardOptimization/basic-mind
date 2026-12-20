import numpy as np
from pathlib import Path

for folder in ("dev", "dev2"):
    for f in sorted(Path(folder).glob("*_B.npz")):
        print(
            f,
            [
                (np.load(str(f).replace("_B", "_" + s))["s"][:, :, 0, 4] >= 0)
                .reshape(-1, 1 if s == "E" else 4, 2)
                .mean((0, 2))
                .round(4)
                for s in "EAB"
            ],
        )

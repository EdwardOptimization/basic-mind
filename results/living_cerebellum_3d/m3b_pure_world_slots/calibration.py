import numpy as np
from pathlib import Path

for p in sorted(Path("dev").glob("*.npz")):
    d = np.load(p)
    print(p, d["peak"], d["depth"].max())
    print("prior rms all/joint/linear/angular on static, work/prior ratio, K")
    a = d["prior"][:, 12:].reshape(7, 180, 4, 11).mean((1, 2))
    b = d["loss"].reshape(7, 180, 2, 4).mean((1, 3))
    print(
        np.c_[
            np.sqrt(
                np.stack([a.mean(1), a[:, 1], a[:, 5:8].mean(1), a[:, 8:].mean(1)], 1)
            ),
            b[:, 1] / b[:, 0],
            d["K"][179::180, :4],
        ].round(4)
    )

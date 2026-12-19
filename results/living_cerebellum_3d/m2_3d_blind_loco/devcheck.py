import numpy as np, glob

for f in sorted(glob.glob("sync*.npz") + glob.glob("pilot*.npz")):
    d = np.load(f)
    x = d["X"][:, 0]
    print(
        f,
        np.round((x[-1] - x[0]) / 14, 1),
        "late",
        np.round((x[-1] - x[350]) / 7, 1),
        "early z",
        d["S"][:, -1, :, 4].mean().round(2),
    )

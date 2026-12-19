import numpy as np, glob

for f in sorted(glob.glob("low*.npz") + glob.glob("sync*.npz")):
    if "Snake" in f:
        continue
    d = np.load(f)
    co = []
    for s, idx in zip(d["S"], d["idx"]):
        s = s[:, idx.argsort()]
        dg = np.gradient(s[:, :, 2:5], axis=0) * 50
        z = s[:, :, 13]
        co.append(
            [
                np.linalg.lstsq(
                    np.c_[dg[:, j], dg[:, j + 1, ::2]],
                    z[:, j] - z[:, j + 1],
                    rcond=1e-4,
                )[0][1]
                for j in range(0, len(idx), 2)
            ]
        )
    print(f, np.round(co, 3))

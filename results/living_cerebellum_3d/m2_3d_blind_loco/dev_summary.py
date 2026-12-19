from claiming_3d import modes
import glob, numpy as np

for name in ["Snake4", "Snake6", "Snake8", "Quad8", "Hex12"]:
    files = sorted(glob.glob("reg*_" + name + ".npz"))
    if not files:
        continue
    ds = [np.load(f) for f in files]
    speed = np.concatenate([(d["X"][-1, 0] - d["X"][350, 0]) / 7 for d in ds])
    print(
        name,
        len(speed),
        np.round(speed, 1),
        speed.mean(),
        max(d["depth"].max() for d in ds) * 1000,
    )
    if name in ("Quad8", "Hex12"):
        print(
            "side",
            np.mean(
                [
                    np.mean(
                        (modes(a, f)[2][idx.argsort()][::2] > 0)
                        == (np.arange(0, len(idx), 2) % 4 == 0)
                    )
                    for d in ds
                    for a, f, idx in zip(d["A"], d["F"], d["idx"])
                ]
            ),
        )

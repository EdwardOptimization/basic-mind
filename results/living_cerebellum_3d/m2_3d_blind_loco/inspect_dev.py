import numpy as np, glob

for file in sorted(glob.glob("dev*.npz")):
    d = np.load(file)
    x = d["X"][:, 0]
    print(
        file,
        "F1",
        *[
            round(2 * (d[k] * d["A"]).sum() / (d[k] + d["A"]).sum(), 3)
            for k in ["K", "C"]
        ],
        "half",
        np.round([np.mean(x[350] - x[0]) / 7, np.mean(x[-1] - x[350]) / 7], 2),
        "probe",
        np.round(np.diff(x[::50], axis=0)[:4].mean(1), 1),
        "depth",
        d["depth"].max(),
    )
    if "Quad" in file or "Hex" in file:
        idx = d["idx"]
        print("side", np.mean(((d["F"][:, :, 2] < 0) == (idx % 4 == 0))[idx % 2 == 0]))

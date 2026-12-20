import numpy as np
from pathlib import Path

for path in sorted(Path("dev2").glob("*_A.npz")):
    a = np.load(path)
    b = len(a["bank"])
    print(
        path,
        np.round(a["progress"].reshape(1000, 4, b).mean((0, 2)) * 50000, 2),
        a["depth"].max(),
        (a["s"][:, :, 0, 4] >= 0).mean(),
    )
    f = str(path).replace("_A", "_B")
    if Path(f).exists():
        z = np.load(f)
        print(z["K"][-1], z["active"][803], z["active"][1203], z["depth"].max())

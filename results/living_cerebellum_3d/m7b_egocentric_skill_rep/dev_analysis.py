"""Descriptive Dev analysis only. Do not pool across calibrations."""

import numpy as np
import pandas as pd
from pathlib import Path


def tables():
    rows = []
    for folder in [Path("dev"), *sorted(Path("dev").glob("v[0-9]*"))]:
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("[12]_*.npz")):
            seed, name = path.stem.split("_")
            z = np.load(path)
            a = z["track"]
            assert all(np.isfinite(z[k]).all() for k in z.files)
            for i, m in enumerate(z["metrics"]):
                rows.append(
                    dict(
                        version="v1" if folder.name == "dev" else folder.name,
                        seed=int(seed),
                        machine=name,
                        body=i,
                        go_mm=m[0, 0] * 1000,
                        phi_deg=np.degrees(z["bank"][i, 24]),
                        left_deg=np.degrees(m[1, 1]),
                        right_deg=np.degrees(m[2, 1]),
                        signed=int(m[1, 1] > 0 > m[2, 1]),
                        speed=a[:, 0, i].sum() * 50,
                        hits=z["hits"][i],
                        inversion=a[:, 1, i].mean(),
                        risk=a[:, 2, i].mean(),
                        positive=int(a[:, 0, i].sum() > 0),
                    )
                )
    data = pd.DataFrame(rows)
    for key, groups in [
        ("skills", ["version", "machine", "seed", "body"]),
        ("per_seed", ["version", "machine", "seed"]),
        ("summary", ["version", "machine"]),
    ]:
        table = (
            data
            if key == "skills"
            else data.drop(
                columns=["body", "phi_deg"] + (["seed"] if key == "summary" else [])
            )
            .groupby(groups)
            .mean()
            .reset_index()
        )
        table.to_csv("dev/" + key + ".csv", index=False, float_format="%.9f")
    print(
        table[
            ["version", "machine", "signed", "speed", "hits", "inversion", "positive"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    tables()

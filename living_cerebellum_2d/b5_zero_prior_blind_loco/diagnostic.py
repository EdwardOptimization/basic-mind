from pathlib import Path
import numpy as np
import pandas as pd


def split_axes():
    rows = []
    for path in sorted(Path("dev").glob("*.npz")):
        f = np.load(path)
        o, e = f["graphs"][:2]
        velocity = f["data"][300:, :2, :, 0].astype(float).mean(0)
        for i, (truth, estimated) in enumerate(zip(o, e)):
            group = (
                "同向"
                if np.array_equal(truth, estimated)
                else "反向"
                if np.array_equal(truth.T, estimated)
                else "错边"
            )
            rows.append(
                dict(
                    n=len(truth),
                    group=group,
                    oracle=velocity[0, i],
                    end=velocity[1, i],
                    count=1,
                )
            )
    return (
        pd.DataFrame(rows)
        .groupby(["n", "group"], as_index=False)
        .agg({"count": "sum", "oracle": "mean", "end": "mean"})
    )

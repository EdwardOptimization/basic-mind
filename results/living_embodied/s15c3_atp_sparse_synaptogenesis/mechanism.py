"""Read-only diagnostic. Zero-birth induction gives aff <= 1/decay until first opening."""

import env
import numpy as np
from train import R, check
from exam import dump, genes


def decode(dna):
    b = 2 * np.tanh(0.5 * dna[..., 60:].astype(np.float64))
    gate = lambda x: (1 + np.tanh(x)) * 0.5
    return dict(
        grow=0.004 + 0.045 * gate(b[..., 0]),
        decay=0.35 + 1.3 * gate(b[..., 1]),
        competition=0.2 + 3 * gate(b[..., 2]),
        theta=0.05 * np.exp(2.5 * b[..., 3]),
        width=0.008 + 0.14 * gate(b[..., 4] - 0.5),
        scale=40 + 600 * gate(b[..., 5] - 0.4),
    )


def bound(dna):
    g = decode(dna)
    assert np.all((g["grow"] * g["decay"] > 0) & (g["grow"] * g["decay"] < 1))
    return g["theta"] * g["decay"]


def diagnose():
    check("blind")
    check("training")
    result = {}
    for rep in range(2):
        with np.load(R / f"training2_{rep}.npz") as z:
            ratio = bound(z["genes"])
            closed = ratio > 1 + 1e-10
            use = z["usage"].reshape(200, 32, 4, 3)
            assert not use[closed].any()
            centers = bound(z["centers"])
            cand = bound(z["candidates"])
            first = np.flatnonzero(centers > 1 + 1e-10)
            result[f"rep{rep}"] = dict(
                center_first_impossible=int(first[0]) if len(first) else None,
                center_last_ratio=centers[-1],
                phases=[
                    dict(
                        draws=int(x.size),
                        impossible=int(x.sum()),
                        silent=int((v[..., 1].max(2) == 0).sum()),
                        min_distance_to_boundary=np.min(abs(q - 1)),
                    )
                    for x, v, q in zip(
                        np.split(closed, 2), np.split(use, 2), np.split(ratio, 2)
                    )
                ],
                selection_impossible=int((cand > 1 + 1e-10).sum()),
                selection_ratio=cand.tolist(),
            )
    for name, g in [("C-ATP", genes()[2]), ("C-NoATP", genes(True)[2])]:
        ratio = bound(g)
        d = decode(g)
        result[name] = dict(
            **d,
            ratio=ratio,
            aff_upper_before_first=1 / d["decay"],
            impossible=bool(ratio > 1 + 1e-10),
        )
        if result[name]["impossible"]:
            with np.load(R / "blind_structural.npz") as x:
                assert all(not x[k].any() for k in x.files if k.startswith(name + "_"))
    return dump(result)


if __name__ == "__main__":
    with (R / "mechanism.json").open("x") as f:
        f.write(diagnose())

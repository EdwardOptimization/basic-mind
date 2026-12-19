"""Rigid transformations of logged observation streams, with shared local sensors."""

import numpy as np
from pathlib import Path
from l2_repertoire import PERIOD, choose, select, reference, modes
from independent import discovery
from run_m7b import ego, adjacency, Body


def transformed(z, a, b):
    c, s = np.cos(a), np.sin(a)
    u = np.array([[c, s], [-s, c]])
    out = dict(z)
    for key in ("goal", "xy", "initial"):
        if key in z:
            out[key] = z[key] @ u + b
    y = z["yaw"] + a
    out["yaw"] = np.arctan2(np.sin(y), np.cos(y))
    return out


def check_recorded(seed, name):
    prefix = f"raw/{seed}_{name}_"
    E = dict(np.load(prefix + "E.npz"))
    V = modes(adjacency(Body(name, seed, 8, 0).A))
    changes = [(0.73, [13.0, -8.0]), (-2.1, [-5.0, 11.0])]
    for a, b in changes:
        discovery(transformed(E, a, b), seed)
    checked = 0
    for stage in "AB":
        path = Path(prefix + stage + ".npz")
        if not path.exists():
            continue
        z = dict(np.load(path))
        bank = z["bank"]
        yaw = E["yaw"][-1, :12]
        start = np.tile(yaw, len(bank) // 12)
        if stage == "A":
            start[36:48] = E["yaw"][-1, 12:]
        # Check every closed-loop decision including the first after cloning.
        for a, b in changes:
            alt = transformed(z, a, b)
            for i in range(0, len(z["idx"]), PERIOD):
                y = alt["yaw"][i - 1] if i else start + a
                p = alt["xy"][i - 1] if i else alt["initial"]
                v = ego(alt["goal"][i] - p, y)
                idx = choose(bank, np.arctan2(v[:, 1], v[:, 0]))
                if stage == "A":
                    idx[12:24] = idx[-12:] = 0
                assert idx.tobytes() == z["idx"][i].tobytes()
                u = select(bank, idx)
                x = u if i == 0 else 0.25 * x + 0.75 * u
                w = select(bank, z["idx"][i])
                original = w if i == 0 else 0.25 * original + 0.75 * w
                for h in range(PERIOD):
                    assert (
                        reference(V, x, i + h).tobytes()
                        == reference(V, original, i + h).tobytes()
                    )
                checked += len(bank)
    return checked

from pathlib import Path
import numpy as np, json, hashlib


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def inspect_raw():
    frozen = json.load(open("frozen.json"))
    assert all(digest(f) == h for f, h in frozen.items())
    files = sorted(Path("raw").glob("*.npz"))
    assert len(files) == 10
    peak = pre = trans = 0
    depth = np.zeros(5)
    for f in files:
        d = dict(np.load(f))
        assert d["depth"].shape == (1260, 48, 5) and d["obs"].shape[:2] == (1260, 48)
        assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind != "S")
        depth = np.maximum(depth, d["depth"].max((0, 1)))
        assert not d["initial"].any() and not any(
            d[k] for k in ["backward", "grad", "nonfinite"]
        )
        assert not d["K"][:, 12:].any()
        valid = np.vstack([np.ones(12, bool), d["K"][:-1, :12] == 0])
        pre += int(valid.sum())
        for key in ["hashes", "obs", "pred", "motor", "target", "active", "depth"]:
            x = d[key]
            assert x[:, :12][valid].tobytes() == x[:, 12:24][valid].tobytes(), (f, key)
        assert all(
            np.array_equal(d["target"][:, :12], d["target"][:, i : i + 12])
            for i in [12, 24, 36]
        )
        peak = max(peak, int(d["peak"]))
        trans += 1260 * 48
    assert depth.max() < 0.026 and peak <= 2.5 * 2**30
    return dict(
        trajectories=480,
        transitions=trans,
        prewrite_pairs=pre,
        initial_max=0,
        depth_mm=(depth * 1000).tolist(),
        peak_reserved=peak,
        backward=0,
        grad=0,
        nonfinite=0,
        prewrite_mismatch=0,
        frozen_sha=digest("frozen.json"),
        physics=json.load(open("physics_check.json")),
    )

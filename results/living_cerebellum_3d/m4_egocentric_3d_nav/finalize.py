"""Assemble the run audit after the last formal batch."""

from pathlib import Path
import numpy as np, json

p = Path("results/audit.json")
audit = json.loads(p.read_text())
peak = np.zeros(5)
starts = steps = prefix = 0
for f in sorted(Path("raw").glob("*.npz")):
    data = dict(np.load(f))
    starts += int((data["initial"] == 0).sum())
    steps += data["up"].size
    peak = np.maximum(peak, data["depth"].max((0, 1)))
    for j in range(12):
        n = 1 + np.flatnonzero(data["slots"][:, j, 0])[0]
        assert data["digest"][:n, j].tobytes() == data["digest"][:n, j + 12].tobytes()
        prefix += int(n)
    assert (data["choices"][:160].sum(0) == 0).all()
assert starts == 960 and steps == 960000 and peak.max() < 0.026
audit.update(
    zero_initial=starts,
    steps=steps,
    depth_samples=steps * 5,
    peak_m=peak.tolist(),
    prefix_body_ticks=prefix,
    probe_ticks_per_polarity=80,
    probe_ticks_per_pair=40,
    sensor_decimals=6,
    open_loop=json.load(open("physics_check.json")),
    se2_replay="see verify.py for full L2 input/output byte comparison",
    allocation_cap_bytes=1900000000,
    weights="frozen.json",
    torque_proxy=True,
)
p.write_text(json.dumps(audit, indent=2))

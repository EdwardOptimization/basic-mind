from pathlib import Path
import pandas as pd
import json, hashlib, sys

v = sys.argv[1]
assert not list(Path("raw").iterdir()) and not Path("frozen.json").exists()
per = pd.read_csv("dev/gate.csv")
d = per[per.version == v]
assert (
    len(d) == 8
    and d.speed.min() > 0
    and d.signed.min() == 1
    and d.groupby("machine").positive.mean().min() > 0.5
)
assert (
    Path("l2_repertoire.py").read_bytes()
    == Path("dev", v, "l2_repertoire.py").read_bytes()
)
files = [
    "LOCK.md",
    "priors.sha256",
    "soup_3d_m7b.py",
    "l1_cerebellum.py",
    "l2_repertoire.py",
    "run_m7b.py",
    "analysis.py",
    "physics_check.json",
    "DEV.md",
    "dev/gate.csv",
    "freeze.py",
] + list(Path("dev", v).glob("*.npz"))
Path("frozen.json").write_text(
    json.dumps(
        {str(f): hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        indent=2,
    )
)

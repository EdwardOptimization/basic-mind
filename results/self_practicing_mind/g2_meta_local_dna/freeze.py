from run_g2 import *
from calibrate import select
import models

seal = json.loads(Path("results/seal.json").read_text())
assert all(digest(k) == v for k, v in seal["hash"].items())
assert not list(Path("raw").glob("*.npz"))
selected = select(json.loads(Path("results/dev.json").read_text()))
assert selected == [models.ADAM, models.RATE, models.RECRUIT, models.REST]
files = (
    list(seal["hash"])
    + "models.py envs_3d.py run_g2.py calibrate.py freeze.py seal.py counter.py analysis.py probe.py LOCK.md results/dev.json results/seal.json results/dna_probe.csv".split()
)
with open("frozen.json", "x") as f:
    json.dump(
        dict(
            iteration=seal["iteration"],
            params=229,
            dev=[1, 2],
            seeds=list(range(101, 113)),
            selected=dict(zip(["adam", "dna", "recruit", "rest"], selected)),
            protocol=Path("LOCK.md").read_text(),
            hash={k: digest(k) for k in files},
        ),
        f,
        indent=2,
    )

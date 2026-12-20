from run_g1 import *
from calibrate import dev
import pandas as pd

assert not list(Path("raw").glob("*.npz"))
curve = pd.read_csv("results/breeding_curve.csv")
assert list(curve.generation) == list(range(251))
assert ADAM == float(min(dev(), key=dev().get))
files = "breed_arena.py dna.py models.py run_g1.py envs_3d.py analysis.py counter.py calibrate.py freeze.py probe.py LOCK.md raw/evolved_dna.pt raw/random_dna.pt results/breeding_curve.csv results/dna_probe.csv".split()
with open("frozen.json", "x") as f:
    json.dump(
        dict(
            seeds=list(range(101, 113)),
            dev=dev(),
            generation=int(curve.val.idxmax()),
            params=163,
            protocol=Path("LOCK.md").read_text(),
            hash={p: digest(p) for p in files},
        ),
        f,
        indent=2,
    )

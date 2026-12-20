from common import *

paths = [
    warm,
    *map(
        Path,
        "common.py quad_env.py synergy_stream.py breed_l1e.py run_l1e.py oracle.py LOCK.md raw/healthy_basis.npz raw/stream_dna.pt results/breeding_curve.csv results/subspace_oracle.json".split(),
    ),
]
with open("frozen.json", "x") as f:
    json.dump(
        dict(
            hashes={str(p): sha(p) for p in paths},
            protocol=Path("LOCK.md").read_text(),
            seeds=list(range(101, 111)),
            stages_seconds=[0, 30, 60, 300, 330],
            hold=35,
            sigma=0.13,
            lr=0.006,
            K=3,
            holm=32,
        ),
        f,
        indent=2,
    )

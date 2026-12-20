import hashlib, json
from pathlib import Path
import pandas as pd
import torch as t


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


if __name__ == "__main__":
    curve = pd.read_csv("results/breeding_curve.csv")
    assert list(curve.iteration) == list(range(0, 251, 10))
    assert json.loads(Path("results/arena_gate.json").read_text())["status"] == "PASS"
    files = [
        "raw/evolved_dna.pt",
        "raw/random_dna.pt",
        "dna.py",
        "meta_arena.py",
        "results/breeding_curve.csv",
        "results/arena_gate.json",
    ]
    with open("results/seal.json", "x") as f:
        json.dump(
            dict(
                iteration=int(curve.iteration[curve.val.idxmin()]),
                hash={a: digest(a) for a in files},
            ),
            f,
            indent=2,
        )

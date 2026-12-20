from pathlib import Path
import hashlib, json
from brain import FILES


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def locked():
    d = json.load(open("frozen.json"))
    assert all(sha(p) == h for p, h in d["sha256"].items())
    return d


if __name__ == "__main__":
    import csv

    assert json.load(open("results/task_gate.json"))["passed"]
    assert len(list(csv.DictReader(open("results/train_curve.csv")))) == 880
    assert not list(Path("raw").glob("*.npz"))
    paths = (
        FILES
        + ["LOCK.md", "results/task_gate.json", "results/train_curve.csv"]
        + [
            str(p)
            for p in sorted(Path(".").glob("*.py"))
            if p.name not in ("verify.py", "plot_g4b.py")
        ]
    )
    json.dump(
        dict(
            seeds=list(range(101, 111)),
            primary=19,
            holm="global per test method two sided",
            windows=[[200, 500], [600, 1000]],
            sha256={p: sha(p) for p in paths},
        ),
        open("frozen.json", "x"),
        indent=2,
    )

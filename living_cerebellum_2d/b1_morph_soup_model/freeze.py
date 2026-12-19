from train_eval import suites, digest
from pathlib import Path
import json

dev = json.load(open("dev.json"))
phys = json.load(open("physics.json"))
assert len(phys) == 48
for d in phys:
    assert d["min_y"] >= -1e-6 and d["max"] < 100
    if d["mode"] == "quiet":
        assert d["tail"] < 0.05 * d["E0"]
    elif d["mode"] == "normal":
        assert 0.05 <= d["rate"] <= 0.25
    else:
        assert d["response"] > 0.01
    if "locked" in d:
        assert d["locked"] > d["healthy"] and d["motion"] < 1e-4
cfg = dict(
    world="SOUP_V1",
    red=[2.16, 1.5, 33],
    dev=[1, 2],
    seeds=list(range(31, 36)),
    steps=480,
    H=16,
    best=dev["best"],
    test={name: 91000 + i for i, (name, n, f) in enumerate(suites())},
    sha={
        p: digest(p)
        for p in [
            "LOCK.md",
            "soup_env.py",
            "physical.py",
            "models.py",
            "train_eval.py",
            "dev.json",
            "physics.json",
            "freeze.py",
        ]
    },
)
json.dump(cfg, open("frozen.json", "x"), indent=2)

from run_b2 import *

cfg = json.load(open("dev.json"))
paths = [
    check(x)
    for x in anchor["sha"]
    if x.startswith("../") and x.endswith((".pt", "/soup_env.py", "/frozen.json"))
]
paths += [D1 / "frozen.json", D1 / "models.py"]
paths += list(
    map(
        Path,
        "LOCK.md dev.json soup_step.py models.py controllers.py run_b2.py lock.py".split(),
    )
)
cfg.update(
    sha={str(x): sha(x) for x in paths},
    suites=suites,
    horizon=6,
    K=64,
    Nbody=32,
    T=240,
    mod=anchor["best"],
    rls=[0.97, 1],
    priorR=[0.995, 10],
)
with open("frozen.json", "x") as f:
    json.dump(cfg, f, indent=2)

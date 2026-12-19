from run_b3 import *

paths = [
    "LOCK.md",
    "physical.npz",
    "hinge.npy",
    "dev.json",
    "precheck.py",
    "hinge.py",
    "guard.py",
    "dev.py",
    "cortex_l2.py",
    "run_b3.py",
    "lock.py",
    "soup_step.py",
    "controllers.py",
    "models.py",
    str(B1 / "soup_env.py"),
    str(D1 / "frozen.json"),
] + [str(B1 / f"raw/{s}_NoZ.pt") for s in range(31, 36)]
for p in paths[-10:-7]:
    assert sha(p) == sha(Path("../b2b_causal_self_healing") / p)
for p in paths:
    if p.startswith(str(B1)):
        check(p)
with open("frozen.json", "x") as out:
    json.dump(
        dict(
            sha={p: sha(p) for p in paths},
            chosen=json.load(open("dev.json"))["chosen"],
            params=params,
            suites=suites,
            arms=names,
            T=600,
            B=B,
            H=H,
            K=K,
            init=INIT,
        ),
        out,
        indent=2,
    )

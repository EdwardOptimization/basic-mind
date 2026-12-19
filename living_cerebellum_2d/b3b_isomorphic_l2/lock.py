from run_b3b import *

dev = json.load(open("dev.json"))
assert dev["chosen"] and not any(dev["calls"].values())
paths = "LOCK.md dev.json guard.py dev.py cortex_l2.py run_b3b.py lock.py soup_step.py controllers.py models.py analysis.py".split()
paths += [str(B1 / "soup_env.py"), str(D1 / "frozen.json")]
for p in [B1 / f"raw/{s}_NoZ.pt" for s in range(31, 36)] + [
    C / f"raw/dev{s}.pt" for s in (1, 2)
]:
    paths.append(str(check(p)))
for p in ["soup_step.py", "models.py"]:
    assert sha(p) == sha(Path("../b3_dual_timescale_loco") / p)
assert not list(Path("raw").iterdir())
with open("frozen.json", "x") as f:
    json.dump(
        dict(
            sha={p: sha(p) for p in paths},
            chosen=dev["chosen"],
            params=params,
            suites=suites,
            arms=names,
            T=600,
            B=B,
            H=H,
            K=K,
        ),
        f,
        indent=2,
    )

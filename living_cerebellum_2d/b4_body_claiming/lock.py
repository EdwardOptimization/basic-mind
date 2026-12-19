from run_b4 import *

assert not list(Path("raw").iterdir()) and not Path("frozen.json").exists()
paths = (
    list(Path(".").glob("*.py"))
    + [
        Path(p)
        for p in (
            "dev.json",
            "dev_first.json",
            "LOCK.md",
            "../b3c_decentralized_l1/soup_step.py",
            str(D1 / "frozen.json"),
            str(B1 / "soup_env.py"),
        )
    ]
    + [check(B1 / f"raw/{i}_NoZ.pt") for i in range(31, 36)]
)
assert sha("soup_step.py") == sha("../b3c_decentralized_l1/soup_step.py")
Path("frozen.json").write_text(
    json.dumps(
        dict(
            sha={str(p): sha(p) for p in paths},
            hp=json.load(open("dev.json"))["best"],
            cases=list(cases()),
            params=params,
            base=base,
            config=config,
        ),
        indent=2,
    )
)

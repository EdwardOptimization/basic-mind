from soup_3d_m3 import *

assert not Path("frozen.json").exists() and not list(Path("raw").iterdir())
paths = list(
    map(
        Path,
        [
            "LOCK.md",
            "slots_3d.py",
            "soup_3d_m3.py",
            "run_m3.py",
            "freeze.py",
            "cal.log",
        ],
    )
)
paths += list(Path("dev").glob("*.npz"))
assert len(paths) == 12
for p in paths[6:]:
    d = np.load(p)
    assert d["depth"].max() < 0.026 and not d["initial"].any()
assert checked("soup_3d.py")
paths += [checked(f"raw/{i}_SymNorm3D.pt") for i in [1, *range(31, 36)]] + [
    checked("physics.json"),
    checked("soup_3d.py"),
]
paths += [
    Path("../m2_3d_blind_loco") / (k + ".py")
    for k in "run_m2 l1 soup_3d_m2 claiming_3d symcortex_3d".split()
]
Path("physics_check.json").write_text(json.dumps(check()))
paths.append(Path("physics_check.json"))
Path("frozen.json").write_text(json.dumps({str(p): sha(p) for p in paths}, indent=2))

from run_m3b import *

assert not Path("frozen.json").exists() and not list(Path("raw").iterdir())
files = list(Path(".").glob("*.py")) + [
    Path(p) for p in ["LOCK.md", "dev.log", "probe.log", "cal.log"]
]
data = list(Path("dev").glob("*.npz"))
assert len(data) == 4
for f in data:
    d = np.load(f)
    assert d["depth"].max() < 0.026 and not d["initial"].any()
files += (
    data
    + [checked(f"raw/{i}_SymNorm3D.pt") for i in [1, *range(31, 36)]]
    + [checked("physics.json"), checked("soup_3d.py")]
)
files += [
    Path("../m2_3d_blind_loco") / (k + ".py")
    for k in "run_m2 l1 soup_3d_m2 claiming_3d symcortex_3d".split()
]
Path("physics_check.json").write_text(
    json.dumps(dict(open_loop=check(), q=q, mujoco=mj.mj_versionString()), indent=2)
)
files.append(Path("physics_check.json"))
Path("frozen.json").write_text(json.dumps({str(p): sha(p) for p in files}, indent=2))

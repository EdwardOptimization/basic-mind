from soup_3d_m7 import *
from datetime import datetime, timezone

assert not list(Path("raw").glob("*"))
assert not Path("frozen.json").exists()
files = [
    "LOCK.md",
    "physics_check.json",
    "priors.sha256",
    "soup_3d_m7.py",
    "l1_cerebellum.py",
    "l2_synergy.py",
    "run_m7.py",
    "lock.py",
    "analysis.py",
    "dev.log",
]
for digest, file in map(str.split, Path("priors.sha256").read_text().splitlines()):
    f = Path("../m6b_root_imagined_emergence") / file
    assert (
        sha(f) == digest
        and digest + "  " + file
        in (f.parents[1 if file.endswith(".pt") else 0] / "checksums.sha256")
        .read_text()
        .splitlines()
    )
    files.append(str(f))
assert len(list(Path("dev").glob("*.npz"))) == 12
for f in sorted(Path("dev").glob("*.npz")):
    d = np.load(f)
    assert d["depth"].max() < 0.026 and not d["start"].any()
    files.append(str(f))
with open("LOCK.md", "a") as out:
    print("\n冻结时间", datetime.now(timezone.utc).isoformat(), file=out)
Path("frozen.json").write_text(json.dumps({f: sha(f) for f in files}, indent=2))

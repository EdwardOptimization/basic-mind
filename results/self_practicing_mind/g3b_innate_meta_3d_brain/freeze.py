from eval_g3b import *
import shutil
from datetime import datetime, timezone

assert not Path("frozen.json").exists()
assert not list(Path("raw").glob("*.npz"))
assert len(Path("results/train_curve.csv").read_text().splitlines()) == 193
for i in range(3):
    assert all(torch.isfinite(p).all() for p in load(i).parameters())
shutil.copyfile("raw/innate_fast.pt", "innate_brain.pt")
files = (
    ["LOCK.md", "innate_brain.pt", "results/train_curve.csv"]
    + [f"raw/{f}.pt" for f in FILES[:3]]
    + [
        s + ".py"
        for s in "morph_gen envs_3d brain train_g3b eval_g3b freeze analyze diagnostics".split()
    ]
)
json.dump(
    dict(
        utc=datetime.now(timezone.utc).isoformat(),
        seeds=list(range(101, 111)),
        tests=16,
        holm="max of paired t and exact Wilcoxon",
        sha256={p: sha(p) for p in files},
    ),
    open("frozen.json", "x"),
    indent=2,
)

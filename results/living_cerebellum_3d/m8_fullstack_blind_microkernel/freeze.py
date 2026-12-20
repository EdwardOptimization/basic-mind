from pathlib import Path
from datetime import datetime, timezone
import json
from calibration import summarize
from soup_3d_m8 import sha

assert not Path("frozen.json").exists() and not list(Path("raw").iterdir())
s = (
    Path("lockbase.md").read_text()
    + "\n## Dev 记录\n\n首档 ±0.28 rad，残差阈值 .003，单末周期评分。次档 ±0.32 rad，阈值 .001，回到双周期测量，转向平移惩罚 .35。分别列形态、完整臂闭合 mm/s、捕获/体、全程峰值 mm、最差组倒置占比（含对照）、末 K、4 拍正确激活率。\n\n"
)
for folder in ["dev", "dev2"]:
    for row in summarize(folder):
        s += (
            "- "
            + folder
            + " "
            + row[0]
            + " "
            + " ".join(f"{x:.6f}" for x in row[1:])
            + "\n"
        )
s += (
    "\n"
    + Path("decision.md").read_text()
    + "\n冻结 UTC "
    + datetime.now(timezone.utc).isoformat()
    + "\n"
)
Path("LOCK.md").write_text(s)
files = "LOCK.md config.json physics_check.json priors.sha256 run_m8.py analysis.py claiming_root.py soup_3d_m8.py slots_m8.py l1_microkernel.py l2_repertoire.py ../m6b_root_imagined_emergence/model_root_3d.py ../m1_mujoco_soup_prior/soup_3d.py".split()
Path("frozen.json").write_text(json.dumps({f: sha(f) for f in files}, indent=2))

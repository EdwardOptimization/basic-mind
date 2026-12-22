"""Regenerate the temporary per-second working array from the locked native replay."""
import runtime
import numpy as np
import json
from pathlib import Path
import pipeline as p

if __name__=="__main__":
    p.check("sources","initial","training","native","frozen","champion","stage2","measured","evaluation")
    _, records, _, stats=p.run(p.compile_native("records"),True,p.blindgenes())
    assert stats["sha"]==json.loads(Path("raw/blind.json").read_text())["sha"]
    np.save("tmp/records.npy",records)

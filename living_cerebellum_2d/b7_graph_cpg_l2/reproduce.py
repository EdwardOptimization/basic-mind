"""Use in a separate clean copy with the lock files, dev/ and the original sibling archives."""

from run_b7 import *
import run_b7 as runner
from retained import Env

if __name__ == "__main__":
    f = json.load(open("frozen.json"))
    for manifest in [f["sha"], json.load(open("amendment.json"))]:
        assert all(sha(p) == h for p, h in manifest.items())
    assert not list(Path("raw").glob("*.npz")), "Preserve existing runs"
    with t.cuda.stream(t.cuda.Stream()):
        for injury in [False, True]:
            if injury:
                runner.Env = Env
            for seed in range(31, 36):
                for label in labels:
                    if label.startswith("Joint") == injury:
                        gc.collect()
                        t.cuda.empty_cache()
                        runner.run(seed, label, f["cfg"])

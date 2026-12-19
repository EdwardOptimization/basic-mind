"""Run one later seed ahead of the sequential runner, which skips completed files."""

from seal import *
import sys, time

seed = int(sys.argv[1])
assert seed in (34, 35)
cfg = validate()
assert cfg == spec()
for case in cases():
    if case[0] != seed:
        continue
    path = Path("raw/%s_%s_%s.npz" % case[:3])
    assert not path.exists()
    start = time.time()
    result = episode(*case, [cfg["chosen"]])
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as out:
        np.savez(out, **result)
    tmp.rename(path)
    print(path, time.time() - start, result["peak"], flush=True)

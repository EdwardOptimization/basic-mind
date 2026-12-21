"""Full live verification. Does not re-train, re-benchmark or change signed evidence."""

import runtime
import subprocess
import numpy as np
from evidence import summarize, load, validate_math, metrics, check_replay
from native import build, run
from gpu_engine import init
from rollouts import replay
from parity import check
from diagnostics import atlas_checks, field_checks


def main():
    assert __debug__ and runtime.ROOT == runtime.ROOT.cwd()
    subprocess.run(["sha256sum", "--quiet", "-c", "checksums.sha256"], check=True)
    summary, audit = summarize()
    assert summary == load("summary") and audit == load("audit")
    lib = build()
    init()
    math = check(lib)
    validate_math(math)
    assert audit["math"] == math
    print("atlas", atlas_checks(), "actuation", field_checks(), flush=True)
    gpu, counts = replay()
    assert sum(x["checks"] for x in counts) == 2304000 and not sum(
        x["nonzero"] for x in counts
    )
    original = np.load(runtime.B2 / "raw/infant_streamdna.npz")["g"]
    champion = np.load(runtime.CHAMP)["g"]
    for key, g, seed, arm, clone in [
        ("native_replay", original, 8001, 0, 0),
        ("native_clone", original, 8001, 0, 1),
        ("cpp_val", champion, 8217, 0, 0),
        ("cpp_dev", champion, 8001, 0, 0),
        ("cpp_control", champion, 8001, 1, 0),
    ]:
        measured = run(lib, g, seed, arm, clone)
        np.testing.assert_array_equal(measured, np.load("results/" + key + ".npy"))
        if key == "native_replay":
            # Contact ordering can diverge, so report fresh paired results as well.
            diff = check_replay(gpu, measured)
            print("live paired differences", diff, flush=True)
            print(
                "GPU",
                metrics(gpu)["total"],
                "FP64",
                metrics(measured)["total"],
                flush=True,
            )
            assert np.isfinite(list(diff.values())).all()
    print(
        "PASS | brain, symmetry, physics, torque, archived timings, 200 PGPE updates, validation selection and FP64 replays"
    )
    print("B2 health qualified:", summary["training"]["passes_B2_health"])


if __name__ == "__main__":
    main()

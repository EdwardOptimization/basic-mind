from isolate import guard

guard()
import os, subprocess, sys, json, ctypes
from pathlib import Path

if len(sys.argv) == 1:
    import mujoco

    library = Path(mujoco.__path__[0]) / "libmujoco.so.4.2.0"
    loader = str(Path("inject.so").resolve()) + ":" + str(library)
    subprocess.run(
        [sys.executable, "-B", __file__, "test"],
        env={**os.environ, "LD_PRELOAD": loader},
        check=True,
    )
else:
    from sim import np, run

    a = np.load("raw/EvoDNA-WarpAligned.npz")
    r, t = run(a["dna"], range(101, 109), trace=True)
    times = ctypes.CDLL(None).injection_count()
    assert times == 132000 and (r[0, :, 11] > 1e9).all()
    diff = np.delete(t[0] - a["trace"], 8, axis=2)
    print(
        "injections", times, "changed", np.count_nonzero(diff), "sentinel", r[0, :, 11]
    )
    assert not diff.any()
    if os.getenv("READONLY_RECHECK")=="1":
        assert json.loads(Path("raw/torque_counterfactual.json").read_text())==dict(frames=times,changed=0,max_abs=0.)
        sys.exit(0)
    Path("raw/torque_counterfactual.json").write_text(
        json.dumps(
            dict(
                frames=times,
                changed=int(np.count_nonzero(diff)),
                max_abs=float(abs(diff).max()),
            ),
            indent=2,
        )
    )

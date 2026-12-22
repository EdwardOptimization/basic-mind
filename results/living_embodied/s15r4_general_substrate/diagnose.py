import runtime
from pathlib import Path
import numpy as np, ctypes as ct, subprocess, json
from warm import ge, wp
from pipeline import dump, check, utc, blindgenes
from warp_brain import Brain


def torque():
    results = {}
    for m, fields in [("quad", [0, 1]), ("crawler", [3])]:
        n = 8 if m == "quad" else 6
        W = 32
        e = ge.Engine(m, W)
        jobs = np.zeros((W, 4), "i")
        jobs[:, 0] = np.resize(fields, W)
        e.reset(
            np.zeros((W, 208), "f"),
            jobs,
            np.zeros((4, 9000, 65), "f"),
            np.zeros((4, 30, 3), "f"),
        )
        e.actuators(0)
        e.d.ctrl.fill_(0.5)
        active = peak = 0.0
        mask = np.array([10, 160, 0, 40])[jobs[:, 0]]
        bad = (mask[:, None] >> np.arange(n) & 1).astype(bool)
        for _ in range(16):
            ge.mw.step(e.m, e.d)
            x = abs(e.d.qfrc_actuator.numpy()[:, 6:])
            peak = max(peak, float(x[bad].max()))
            active = max(active, float(x[~bad].max()))
        assert peak == 0 and active > 0 and np.isfinite(x).all()
        results[m] = [peak, active, int(bad.sum() * 16)]
    return results


def gates(champ=False):
    check("initial", "sources")
    if champ:
        check("training", "frozen")
    subprocess.run(["bash", "build.sh", "tests", "test"], check=True)
    lib = ct.CDLL(str(runtime.ROOT / "tmp/test.so"))
    ge.init()
    assert "RTX 5080" in wp.get_device().name
    rng = np.random.default_rng(71234)
    genes = blindgenes()[:, 0] if champ else rng.normal(0, 0.45, (4, 208)).astype("f")

    def ptr(v):
        return ct.c_void_p(v.ctypes.data)

    T = 128
    report = dict(utc=utc(), champions=champ, torque=torque(), arms={})
    for a in range(4):
        lib.checkmath(a, ptr(genes[a]))
        report["arms"]["ABCD"[a]] = dict(
            odd_trials=100000,
            odd=0,
            zero=0,
            y0=0,
            permutations=0,
            perm_error=0,
            parity=0,
            scale={},
        )
    for n in (6, 8, 12):
        d = rng.normal(size=(T, 68)).astype("f").astype("d")
        d[:, :50] = (d[:, :50] * 0.2).astype("f")
        d[:, 62:65] = (d[:, 62:65] * 0.25).astype("f")
        d[:, 65] = -abs(d[:, 65])
        d[:, 66:] = 1
        d[-32:, 67] = 0
        d[-16:, 66] = 0
        ref = []
        for a, info in enumerate(report["arms"].values()):

            def run(x):
                o = np.zeros((T, 40))
                lib.tracebrain(a, n, T, ptr(genes[a]), ptr(x), ptr(o))
                assert np.isfinite(o).all()
                return o

            base = run(d)
            ref.append(base[:, :n])
            m = d.copy()
            m[:, 3 * n] *= -1
            assert np.array_equal(run(m), base)
            for _ in range(16):
                p = rng.permutation(n)
                m = d.copy()
                for j in [0, n, 2 * n, 50]:
                    m[:, j : j + n] = d[:, p + j]
                diff = abs(run(m)[:, :n] - base[:, p]).max()
                info["permutations"] += 1
                info["perm_error"] = max(info["perm_error"], float(diff))
                assert diff < 1e-12
            for factor in (0.1, 10.0):
                m = d.copy()
                m[:, 3 * n + np.r_[1, 2, 4:10]] *= factor
                y = base[:, 13:21]
                ratio = float(np.linalg.norm(run(m)[:, 13:21] - y) / np.linalg.norm(y))
                info["scale"][f"{n}_{factor}"] = ratio
                print("measured", n,a,factor,ratio)
                if not a%2: assert abs(ratio-abs(1-factor))<1e-12
        b = Brain(4, n, "B")
        b.birth(genes, np.arange(4))
        assert not b.syn.numpy().any() and not b.osc.numpy()[:, :, 2:].any()
        acts = []
        for row in d:
            for arr, v in [
                (b.x, row[: 3 * n + 14]),
                (b.cmd, row[62:67]),
                (b.eps, row[50 : 50 + n]),
                (b.flags, row[66:]),
            ]:
                arr.assign(
                    np.repeat(v[:, None], 4, axis=1).astype(
                        "i" if arr is b.flags else "f"
                    )
                )
            b.tick()
            acts.append(b.out.numpy().T.copy())
        for a, info in enumerate(report["arms"].values()):
            diff = float(abs(np.asarray(acts)[:, a] - ref[a]).max())
            print("parity", n, a, diff, flush=True)
            assert diff < 1e-4
            info["parity"] = max(info["parity"], diff)
    return report


if __name__ == "__main__":
    import sys

    name = sys.argv[1]
    dump("raw/diagnostic.json",gates(True))

import runtime
from pathlib import Path
import numpy as np, ctypes as ct, subprocess, json
from warm import ge, wp
from pipeline import dump, check, utc, blindgenes, digest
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
            np.zeros((W, 72), "f"),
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
    opened, _, perms, noise = [np.random.default_rng(k) for k in range(71235,71239)]
    genes = blindgenes()[:, 0] if champ else rng.normal(0, 0.45, (4, 72)).astype("f")

    def ptr(v):
        return ct.c_void_p(v.ctypes.data)

    T = 128
    report = dict(utc=utc(), champions=champ, torque=torque(), arms={})
    report["fixtures"] = {}
    for a,size in enumerate((60,61,68,69)):
        genes[a,size:]=0
    report["R4b_A_max"]=0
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
            active={}, inactive_max=0, readonly_drift=0,
        )
    for n in (6, 8, 12):
        d = opened.normal(size=(T, 68)).astype("f").astype("d")
        d[:, :50] = (d[:, :50] * 0.2).astype("f")
        d[:, 62:65] = (d[:, 62:65] * 0.25).astype("f")
        d[:, 65] = -abs(d[:, 65])
        d[:, 66:] = 1
        d[-32:, 67] = 0
        d[-16:, 66] = 0
        d[32:66,62] += 3.5
        d[66:,62] -= 3.5
        report["fixtures"][str(n)] = digest(d)
        counts=[]
        ref = []
        for a, info in enumerate(report["arms"].values()):

            def run(x):
                o = np.zeros((T, 52))
                lib.tracebrain(a, n, T, ptr(genes[a]), ptr(x), ptr(o))
                assert np.isfinite(o).all()
                return o

            base = run(d)
            ref.append(base[:, :n])
            counts.append(base[:,13])
            if a%2: assert base[0,13]==1 and base[-1,13]>=2
            info["active"][str(n)]=base[:,13].astype(int).tolist()
            m = d.copy()
            m[:, 3 * n] *= -1
            assert np.array_equal(run(m), base)
            for _ in range(16):
                p = perms.permutation(n)
                m = d.copy()
                for j in [0, n, 2 * n, 50]:
                    m[:, j : j + n] = d[:, p + j]
                diff = abs(run(m)[:, :n] - base[:, p]).max()
                info["permutations"] += 1
                info["perm_error"] = max(info["perm_error"], float(diff))
                assert diff < 1e-12
        b = Brain(4, n, "B")
        b.birth(genes, np.arange(4))
        assert not b.syn.numpy().any() and not b.osc.numpy()[:, :, 1::2].any()
        assert not b.osc.numpy()[:,:2,2:].any() and not b.cen.numpy()[:,:,1::2].any()
        assert not b.h.numpy()[7:].any()
        acts = []
        for t,row in enumerate(d):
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
            stats=b.h.numpy()
            assert np.array_equal(stats[7],np.asarray(counts)[:,t])
            osc,cen,syn,feat=b.osc.numpy(),b.cen.numpy(),b.syn.numpy(),b.f.numpy()
            for a in [1,3]:
                k=int(stats[7,a])
                assert not syn[:,:,2*k:32,a].any() and not feat[2*k:32,a].any()
                assert not osc[k:,:,a].any() and not cen[k:,:,a].any()
            if t==T-17: frozen=[v.copy() for v in (stats[7:],cen,osc[:,2],syn)]
            if t>=T-16:
                assert all(np.array_equal(x,y) for x,y in zip(frozen,(stats[7:],cen,osc[:,2],syn)))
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
    assert name in ("pre","champion")
    report = gates(name == "champion")
    if name=="champion":
        pre=json.loads(Path("raw/pre.json").read_text())
        assert pre['fixtures']==report['fixtures']
    dump("raw/" + name + ".json",report)
    if name=="champion":
        from pipeline import seal
        seal("champion",["raw/champion.json","frozen.sha256","LOCK.md","training.sha256"])
        check("champion")

import runtime, ctypes as ct, subprocess, json
import numpy as np, warp as wp
from warp_brain import Brain


def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)


def parity(label, champions=None):
    subprocess.run(["bash", "build.sh", "gate", label], check=True)
    lib = ct.CDLL(str(runtime.ROOT / f"tmp/{label}.so"))
    wp.init()
    wp.set_device("cuda:0")
    rng = np.random.default_rng(15112)
    genes = rng.normal(0, 0.35, (4, 64)).astype("f")
    for i, g in enumerate(genes):
        g[63] = i % 2
        if champions is not None:
            g[: len(champions[i])] = champions[i]
    report = []
    for i, g in enumerate(genes):
        row = np.zeros(4)
        lib.mathcheck(ptr(g), ptr(row))
        assert row[0] < 1e-12 and row[1] < 1e-12 and row[2] > 0 and row[3] == 0, row
        report.append(
            dict(perm48=row[0], mirror4=row[1], response=row[2], odd100k_zero=row[3])
        )
    for n in [6, 8]:
        T = 300
        b = Brain(4, n, "B")
        b.birth(genes)
        b.flags.fill_(1)
        x = rng.normal(0, 0.1, (T, 3 * n + 14)).astype("f")
        x[:, 3 * n] += 1
        e = rng.normal(size=(T, n)).astype("f")
        c = rng.normal(size=(4, T, 5)).astype("f")
        c[:, :, :3] = rng.uniform(-0.65, 0.65, (4, 1, 3))
        c[:, :, 3] = -np.linalg.norm(
            x[:, [3 * n + 7, 3 * n + 8, 3 * n + 6]] / [0.2, 0.2, 0.8] - c[:, :, :3],
            axis=-1,
        )
        c[::2, :, 4] = rng.uniform(0.05, 1.5, (2, T))
        c[1::2, :, 4] = 1
        c[::2, 100:200, :3] = 0
        c[::2, 100:200, 3] = np.minimum(3, abs(c[::2, 100:200, 3]))
        out = np.empty((4, T, n + 3))
        for i, g in enumerate(genes):
            lib.trace(n, T, *map(ptr, [g, x, e, c[i], out[i]]))
        act = []
        for t in range(T):
            b.x.assign(x[t, :, None].repeat(4, 1))
            b.eps.assign(e[t, :, None].repeat(4, 1))
            b.cmd.assign(c[:, t].T.copy())
            b.tick()
            h = b.h.numpy()
            act.append(np.vstack([b.out.numpy(), h[[5, 1]]]).T)
        err = np.max(
            np.abs(np.stack(act, axis=1) - np.delete(out, n, axis=-1)), axis=(1, 2)
        )
        for r, v in zip(report, err):
            r[f"tick300_n{n}"] = float(v)
        assert max(err) < 1.0e-4, err
    return report


if __name__ == "__main__":
    r = parity("gate")
    print(r)
    open("raw/parity.json", "w").write(json.dumps(r, indent=2))

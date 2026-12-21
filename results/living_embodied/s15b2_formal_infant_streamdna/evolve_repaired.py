"""S1.5-B2. Execute with the environment interpreter, -B, in this directory."""

import os, time, ctypes as ct, json, csv, subprocess
from pathlib import Path
import numpy as np

R = Path("results")
F = Path("raw/infant_streamdna.npz")
G = 60


def check(name):
    subprocess.run(["sha256sum", "--quiet", "-c", name + ".sha256"], check=True)


def sign(name, files):
    with open(name + ".sha256", "xb") as f:
        subprocess.run(["sha256sum", *files], stdout=f, check=True)


def library(path):
    subprocess.run(["bash", "build.sh", path], check=True)
    lib = ct.CDLL(path)
    assert lib.init() == 4002000
    lib.evaluate.restype = None
    return lib


def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)


def streams(start, count):
    assert (start, count) in ((8201, 16), (8217, 8), (8001, 8))
    if start == 8001:
        check("frozen")
    x = np.zeros((count * 2, 16500, 49))
    goals = np.empty((count * 2, 2048, 2))
    for i in range(2 * count):
        n = 8 if i < count else 6
        s = start + i % count
        rng = np.random.default_rng(20000 + s)
        d = n * 3 + 14
        x[i, :, :d] = rng.normal(size=(16500, d)) * 0.0005
        x[i, :, d : d + 3] = rng.normal(size=(16500, 3)) * 0.2
        x[i, 1500:3000, :41] *= 10
        x[i, :, 41 : 41 + n] = np.random.default_rng(40000 + s).normal(size=(16500, n))
        a, l = np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1], (2048, 2)).T
        goals[i] = np.stack([l * np.cos(a), l * np.sin(a)], 1)
    return x, goals


def run(lib, env, jobs, dna, seconds, detail=False):
    j = np.asarray(jobs, dtype="i", order="C")
    g = np.asarray(dna, dtype="<f4", order="C")
    assert j.shape == (len(j), 4) and g.shape == (len(g), G)
    assert (j >= 0).all() and (j[:, 1] < len(env[0])).all() and (j[:, 3] < len(g)).all()
    a = np.zeros((len(j), seconds, 24))
    h = np.zeros((len(j), 32), "u1")
    t = np.zeros(len(j))
    lib.evaluate(
        len(j),
        ptr(j),
        ptr(env[0]),
        ptr(env[1]),
        ptr(g),
        seconds,
        ptr(a),
        ptr(h) if detail else None,
        ptr(t) if detail else None,
    )
    assert np.isfinite(a).all() and not a[:, :, 8].any()
    return a, h, t


def components(a):
    read = 150 if a.shape[1] == 180 else 270
    v = a[:, :, 0] * 20
    up = np.logical_and.accumulate(a[:, :, 2] > 0, axis=1)
    H, S, A, P = [
        v[:, i:j].mean(1)
        for i, j in ((10, 30), (30, 60), (60, read), (read, read + 30))
    ]
    rec = v[:, 300:].mean(1) if read == 270 else np.zeros(len(v))
    return np.stack(
        [
            H,
            S,
            A,
            P,
            rec,
            up[:, 59],
            up.mean(1),
            up[:, -1],
            up[:, -1] & (P >= 40),
            a[:, :, 4].sum(1),
        ],
        axis=1,
    )


def fitness(c):
    h, s, a, p, r, ok, survive, live, passed, checks = c.T
    return (
        52 * ok
        + 58 * survive
        + 80 * live
        + 55 * passed
        + 48 * np.tanh(s / 100)
        + 65 * np.tanh(a / 100)
        + 110 * np.tanh(p / 85)
        + 27 * np.tanh(r / 100)
    )


def rand_gene():
    return np.random.default_rng(151010).standard_normal(G).astype("f")


class PGPE:
    def __init__(self, rep):
        self.rng = np.random.default_rng(151011 + rep)
        self.m = np.zeros(G)
        self.sd = np.ones(G)
        self.v = np.zeros(G)

    def ask(self):
        self.z = self.rng.standard_normal((16, G))
        return (self.m + np.concatenate((self.z, -self.z)) * self.sd).astype("f")

    def update(self, scores):
        order = np.argsort(scores, kind="stable")
        u = np.empty(32)
        u[order] = np.linspace(-0.5, 0.5, 32)
        grad = ((u[:16] - u[16:])[:, None] * self.z / self.sd).mean(0)
        self.v = 0.82 * self.v + 0.20 * grad / (np.linalg.norm(grad) + 1e-20)
        self.v *= min(1, 0.46 / (np.linalg.norm(self.v) + 1e-20))
        self.m += self.v
        ds = (((u[:16] + u[16:]) * 0.5)[:, None] * (self.z**2 - 1)).mean(0)
        self.sd = np.clip(
            self.sd * np.exp(np.clip(0.32 * ds - 0.007, -0.065, 0.065)), 0.13, 1.35
        )


def train_jobs(gen):
    return [
        [f, (gen + 5 * f) % 16 + 16 * (f == 3), 0, k]
        for k in range(32)
        for f in range(4)
    ]


def selection(genes, centers, scores, seconds):
    long = np.flatnonzero(np.array(seconds) == 330)
    picks = np.unique(
        np.rint(np.linspace(long[0], long[-1], min(len(long), 8))).astype(int)
    )
    cand = [centers[i] for i in picks]
    tag = [f"mean_{i}" for i in picks]
    for j in np.argsort(-np.array(scores)[long].ravel(), kind="stable"):
        i, k = long[j // 32], j % 32
        if not any(np.array_equal(genes[i][k], c) for c in cand):
            cand.append(genes[i][k])
            tag.append(f"draw_{i}_{k}")
        if len(cand) == len(picks) + 4:
            break
    return np.array(cand, "f"), tag


def final_jobs(num):
    return [
        [f, s + 8 * (f == 3), 0, k]
        for k in range(num)
        for f in range(4)
        for s in range(8)
    ]


def dev_jobs():
    return [
        [f, s + 8 * (f == 3), a, int(a == 2)]
        for a in range(3)
        for f in range(4)
        for s in range(8)
    ]


def dev(lib):
    check("frozen")
    with np.load(F) as z:
        g = z["g"]
    jobs = dev_jobs()
    a, h, t = run(lib, streams(8001, 8), jobs, [g, rand_gene()], 330, True)
    with open(R / "dev.npz", "xb") as f:
        np.savez_compressed(f, jobs=jobs, rows=a, digest=h, latency=t)
    sign("dev", [R / "dev.npz", "frozen.sha256"])
    print("gate1", components(a)[:, 8].reshape(3, 4, 8).sum(2), t.max())


def balanced(c, n):
    fields = c.reshape(-1, 4, n, 10)
    q = fields[:, :3, :, 0].mean((1, 2))
    cr = fields[:, 3, :, 0].mean(1)
    other = fitness(c).reshape(-1, 4 * n).mean(1)
    return (
        other
        + 47.5 * (np.tanh(q / 115) + np.tanh(cr / 115))
        + 120 * np.tanh(np.minimum(q, cr) / 115)
    )


def train(rep, lib, env, w, f, t0):
    pg = PGPE(rep)
    genes = []
    centers = []
    scores = []
    seconds = []
    cs = []
    sd = []
    for i in range(200):
        sec = 180 if i < 100 else 330
        g = pg.ask()
        c = components(run(lib, env, train_jobs(i), g, sec)[0])
        y = balanced(c, 1)
        pg.update(y)
        genes.append(g)
        centers.append(pg.m.astype("f"))
        scores.append(y)
        seconds.append(sec)
        cs.append(c)
        sd.append(pg.sd)
        now = time.monotonic()
        h = c[:, 0].reshape(32, 4)
        row = [
            rep,
            i,
            sec,
            now - t0,
            y.mean(),
            y.max(),
            h[:, :3].mean(),
            h[:, 3].mean(),
            *c[:, :9].mean(0),
            int(c[:, 9].sum()),
            pg.sd.mean(),
        ]
        w.writerow(row)
        f.flush()
        print(
            rep,
            i,
            sec,
            round(now - t0, 2),
            round(y.mean(), 2),
            round(y.max(), 2),
            c[:, 8].sum(),
            flush=True,
        )
    candidates, tags = selection(genes, centers, scores, seconds)
    with open(R / f"training{rep}.npz", "xb") as out:
        np.savez_compressed(
            out,
            genes=genes,
            centers=centers,
            scores=scores,
            secs=seconds,
            c=cs,
            sd=sd,
            candidates=candidates,
            tags=tags,
        )
    return candidates, [f"rep{rep}_{t}" for t in tags]


def main():
    assert __debug__ and not F.exists()
    check("initial")
    check("protocol")
    lib = library("./tmp/first.so")
    env = streams(8201, 16)
    t0 = time.monotonic()
    with open(R / "evolution.csv", "x") as f:
        w = csv.writer(f)
        w.writerow(
            "rep gen seconds wall_s mean best quad_health crawler_health health storm adapt read repair up60 survival upright pass checks mean_sd".split()
        )
        pools = [train(rep, lib, env, w, f, t0) for rep in range(2)]
    del env
    sign(
        "training",
        [
            "protocol.sha256",
            R / "training0.npz",
            R / "training1.npz",
            R / "evolution.csv",
        ],
    )
    candidates = np.concatenate([x for x, _ in pools])
    tags = sum([t for _, t in pools], [])
    c = components(
        run(lib, streams(8217, 8), final_jobs(len(candidates)), candidates, 330)[0]
    )
    values = balanced(c, 8)
    z = c.reshape(-1, 4, 8, 10)
    assert np.all(z[:, :3, :, :1] == z[:, :1, :, :1]) and np.all(
        z[:, :3, :, 5] == z[:, :1, :, 5]
    )
    h = z[:, :, :, 0][:, [0, 3], :].mean(2)
    up = z[:, :, :, 5][:, [0, 3], :].sum(2)
    assert h.shape == up.shape == (24, 2)
    valid = ((h >= 80) & (up >= 7)).all(1)
    best = int(np.where(valid, values, -np.inf).argmax()) if valid.any() else -1
    with open(R / "selection.csv", "x") as out:
        w = csv.writer(out)
        w.writerow(
            "candidate score quad_health crawler_health quad_up60 crawler_up60 eligible selected upright success read".split()
        )
        for i, t in enumerate(tags):
            w.writerow(
                [
                    t,
                    values[i],
                    *h[i],
                    *up[i],
                    int(valid[i]),
                    int(i == best),
                    z[i, :, :, 7].sum(),
                    z[i, :, :, 8].sum(),
                    z[i, :, :, 3].mean(),
                ]
            )
    with open(R / "selection.npz", "xb") as f:
        np.savez(f, c=c, values=values, best=best, wall=time.monotonic() - t0)
    if best < 0:
        sign("selection", ["training.sha256", R / "selection.npz", R / "selection.csv"])
        raise SystemExit(2)
    with open(F, "xb") as f:
        np.savez(f, g=candidates[best])
    assert F.stat().st_size <= 512 and candidates[best].nbytes == 240
    sign("frozen", ["training.sha256", R / "selection.npz", R / "selection.csv", F])
    print("frozen", tags[best], values, flush=True)
    dev(lib)


if __name__ == "__main__":
    main()

import os

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    TMPDIR=os.getcwd(),
    MPLCONFIGDIR=os.getcwd() + "/.mpl",
)
from replay import *
from pathlib import Path
import hashlib, json, time

arms = [
    "L1d-StreamDNA",
    "L1d-StreamHand",
    "L1d-ReplayMetaDNA",
    "Online-Adam",
    "Frozen-Base",
]
W = "../l1b_living_quadruped/raw/warm.pt"
B = "raw/stream_dna.pt"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check():
    lock = json.load(open("frozen.json"))
    for k, v in lock["hashes"].items():
        assert sha(k) == v, k
    return lock


def guard():
    counts = np.zeros(3, int)

    def hook(func, k):
        def counted(*args, **kw):
            counts[k] += 1
            return func(*args, **kw)

        return counted

    torch.Tensor.backward = hook(torch.Tensor.backward, 0)
    torch.autograd.grad = hook(torch.autograd.grad, 1)
    torch.autograd.backward = hook(torch.autograd.backward, 2)
    return counts


def run(job):
    s, k, lr, formal = job
    if formal:
        assert s in check()["seeds"]
    else:
        assert s in [1, 2]
    a = (
        Stream(s, 0.001, 0.22, 0.85, torch.load(B).numpy())
        if k == 0
        else Stream(s, 0.004 if k == 1 else 0, 0.35, 0.94)
        if k in (1, 5)
        else TD(s, k == 2, lr)
        if k < 4
        else None
    )
    q = Quad(s)
    x = q.reset()
    n, F = noise(s)
    gate = Gate()
    on = False
    r = np.empty((16500, 10))
    U = np.empty((16500, 8), "f")
    X = np.empty((16500, 38), "f")
    states = np.empty((16500, 29))
    counts = guard()
    for i in range(16500):
        x = x + n[i]
        X[i] = x
        on = k != 4 and (gate.active or (k == 3 and on))
        t = time.perf_counter_ns()
        u = a.act(x, on) if a else np.tanh(trunk(x)[1])
        dt = time.perf_counter_ns() - t
        U[i] = u
        y, v, c = q.step(u, (1, 3) if 3000 <= i < 15000 else (), F[i])
        assert abs(q.d.time - (i + 1) * 0.02) < 1e-6 and np.isfinite(y).all()
        states[i, :15] = q.d.qpos
        states[i, 15:] = q.d.qvel
        before = getattr(a, "steps", 0)
        if on:
            a.learn(x, u, v, y + n[i + 1])
        update = on and (k not in (2, 3) or a.steps > before)
        r[i] = (
            v * 1000,
            c,
            y[24] > 0.7,
            q.pen * 1000,
            on,
            update,
            dt,
            *q.goal,
            gate.active,
        )
        gate.observe(x, u, y + n[i + 1])
        x = y
    if not formal:
        return dict(
            seed=s,
            k=k,
            lr=lr,
            healthy=r[:1500, 0].mean(),
            injury=r[3000:15000, 0].mean(),
            up=r[3000:15000, 2].mean(),
            early=r[3000:4000, 0].mean(),
            late=r[12000:15000, 0].mean(),
            captures=r[12000:15000, 1].sum(),
        )

    def probe(after):
        env = Quad(s)
        x = env.reset()
        log = []
        for j in range(1500):
            x = x + n[j]
            if after and on:
                u = (
                    a.act(x, True, True)
                    if k in (2, 3)
                    else np.tanh(
                        trunk(x)[1] + a.w @ np.append(trunk(x)[0] * 0.25, 1.0)
                    ).astype("f")
                )
            else:
                u = np.tanh(trunk(x)[1])
            x, v, c = env.step(u, (), F[j])
            log.append([v * 1000, c, env.pen * 1000, *u, *env.d.qpos, *env.d.qvel])
        return log

    np.savez(
        f"raw/{k}_{s}.npz",
        r=r,
        U=U,
        X=X,
        states=states,
        counts=counts,
        buffer=getattr(a, "n", 0),
        probe=[probe(False), probe(True)],
    )
    print(k, s, "done", flush=True)


if __name__ == "__main__":
    if "dev" in sys.argv:
        jobs = [
            (s, k, l, False)
            for k in [4, 1, 5, 2]
            for l in ([0.0001, 0.0005, 0.002] if k == 2 else [0])
            for s in [1, 2]
        ]
        with mp.Pool(8, maxtasksperchild=1) as p:
            rows = p.map(run, jobs, chunksize=1)
        best = max(
            [0.0001, 0.0005, 0.002],
            key=lambda l: sum(t["late"] for t in rows if t["lr"] == l),
        )
        json.dump(
            dict(
                rows=rows, chosen=best, arm5="exploration only", dead=[1, 3], damping=10
            ),
            open("results/injury_gate.json", "w"),
            indent=2,
        )
    else:
        lock = check()
        jobs = [
            (s, k, lock["lr"], True) for k in [2, 3, 0, 1, 4] for s in lock["seeds"]
        ]
        assert not list(Path("raw").glob("*.npz"))
        with mp.Pool(8, maxtasksperchild=1) as p:
            p.map(run, jobs, chunksize=1)

import os

for name in ["TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "TORCH_HOME"]:
    os.environ[name] = os.getcwd()
import time, sys, hashlib, json, multiprocessing as mp
from pathlib import Path
from envs_3d import *
from models import *

t.set_num_threads(1)
T = [4500, 750, 2250, 750]


def episode(b, j, seed, pre=False, net=None, inject=False):
    world = World(b, seed, pre)
    n = world.n
    d = len(world.sense()[0])
    if net is None:
        net = Fabric(j, d, n, len(world.g), seed)
    h = t.zeros(1, d + n)
    p = t.zeros(1, n)
    rng = np.random.default_rng(seed + 300 * pre)
    noise = np.random.default_rng(333) if inject else False
    trace = []
    signal = []
    snap = []
    states = []
    acts = []
    goals = []
    frozen = j == 4 and not pre
    start = net.w.detach().clone()

    def vec(a):
        return t.as_tensor(a, dtype=t.float32)[None]

    def obs(stage):
        s, c, r = world.sense()
        return vec(s + rng.normal(size=d) * (0.025 if stage == 2 else 0.0025)), c, r

    x, _, _ = obs(1)
    for i, stage in enumerate(
        np.repeat([1], [12000]) if pre else np.repeat([1, 2, 3, 4], T)
    ):
        if i and i % 150 == 0:
            world.goal()
            if pre and i % 600 == 0:
                world = World(b, seed, True, i // 150)
                x, _, _ = obs(1)
                p = t.zeros_like(p)
                h = t.zeros_like(h)
        g = vec(world.g)
        with t.no_grad():
            ts = time.perf_counter_ns()
            u, pred = net.act(x, p, g, h)
            latency = time.perf_counter_ns() - ts
        xi = vec(rng.normal(size=n))
        a = u if frozen else (u + 0.24 * np.tanh(2 * net.e) * xi).clamp(-1, 1)
        states.append(world.step(a.numpy()[0], stage, noise))
        b1, cost, red = obs(stage)
        h1 = 0.8 * h + 0.2 * t.cat([b1, a], 1)
        signal.append(np.r_[x.numpy()[0], u.numpy()[0], pred.numpy()[0], b1.numpy()[0]])
        learn_start = time.perf_counter_ns()
        mse = net.observe(
            x, p, g, h, a, b1, h1, float(objective(b1, g, n)), pred, a - u, frozen
        )
        trace.append(
            (
                cost,
                red,
                mse,
                net.awake,
                latency,
                net.k,
                net.e,
                net.sleep,
                time.perf_counter_ns() - learn_start,
            )
        )
        if i % 25 == 0:
            snap.append(
                np.stack(
                    [net.c.mean(1).numpy(), net.s.numpy(), net.m.abs().mean(1).numpy()]
                )
            )
        acts.append(a.numpy()[0])
        goals.append(world.g)
        x, h, p = b1, h1, a
    if frozen:
        assert t.equal(start, net.w)
    return net, dict(
        trace=np.array(trace),
        signal=np.array(signal),
        states=np.array(states),
        actions=np.array(acts),
        goals=np.array(goals),
        snap=np.array(snap),
        initial=world.initial,
        params=net.w.numel(),
        weights=net.w.detach().numpy(),
    )


def run(key, inject=False):
    b, j, s = key
    net = None
    if j == 4:
        net, pre = episode(b, j, s, True, inject=inject)
    _, z = episode(b, j, s, net=net, inject=inject)
    if j == 4:
        z["pre"] = pre["trace"]
        z["predepth"] = pre["states"][:, :, -1]
    return z


def job(key):
    b, j, s = key
    path = Path("dev" if s < 100 else "raw") / f"{b}_{j}_{s}.npz"
    assert not path.exists()
    z = run(key)
    np.savez_compressed(path, **z)
    y = z["trace"]
    print(
        *key,
        *np.round(
            [
                y[:600, 0].mean(),
                y[3900:4500, 0].mean(),
                y[:600, 3].mean(),
                y[3900:4500, 3].mean(),
                np.median(y[:, 4]) / 1e6,
                z["states"][:, :, -1].max(),
                z["initial"],
                y[:600, 2].mean(),
                y[3900:4500, 2].mean(),
            ],
            5,
        ),
        flush=True,
    )


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check():
    for p, d in json.load(open("frozen.json"))["hashes"].items():
        assert sha(p) == d, p


if __name__ == "__main__":
    formal = sys.argv[1] == "formal"
    if formal:
        check()
    t.optim.AdamW([t.zeros(1)])
    with mp.get_context("fork").Pool(12) as pool:
        pool.map(
            job,
            [
                (b, j, s)
                for s in (range(101, 109) if formal else [1, 2])
                for b in range(2)
                for j in [4, 0, 1, 2, 3, 5]
            ],
            chunksize=1,
        )

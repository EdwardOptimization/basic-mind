from brain import *
from envs_3d import *
from freeze import locked
import time, json, multiprocessing as mp

torch.set_num_threads(1)
NS = [6, 8, 5, 10]
TICKS = [150, 499, 600, 750]


def path(i, n, s):
    return f"raw/{s}_{n}_{i}.npz"


@torch.inference_mode()
def run(args):
    i, n, s = args
    key = 100000 * n + s
    a = Env(key, n)
    x, g = a.obs()
    rng = np.random.default_rng(key + 8000000)
    noise = torch.from_numpy(rng.standard_normal((1000, 1, n)).astype("f"))
    if i < 4:
        net = load(i)
        old = [p.clone() for p in net.parameters()]
        f = net.init(1, n)
    rows = []
    hs = []
    for t in range(1000):
        if i < 4:
            tx, tg = torch.from_numpy(x)[None], torch.from_numpy(g)[None]
            start = time.perf_counter_ns()
            mu, _, p, h, f = net(tx, tg, f)
            act = (mu + 0.32 * noise[t]).tanh()
            ns = time.perf_counter_ns() - start
            u = act[0].numpy()
            if t in TICKS and net.fast:
                hs.append(h[0].numpy() * 100)
        else:
            u = np.zeros(n, "f")
            ns = 0
        score = a.score
        nx, ng = a.step(u, True)
        rows.append((x, g, u, score, a.log, depth(a.d), ns))
        x, g = nx, ng
    changes = (
        sum(int(torch.count_nonzero(o != p)) for o, p in zip(old, net.parameters()))
        if i < 4
        else 0
    )
    with open(path(i, n, s), "xb") as out:
        np.savez(
            out,
            **dict(
                zip(
                    ["x", "g", "u", "score", "steps", "enddepth", "ns"],
                    map(np.asarray, zip(*rows)),
                )
            ),
            H=hs,
            enc=a.enc,
            port=a.port,
            sign=a.sign,
            bad=a.bad,
            goals=a.goals,
            changes=changes,
        )
    return i, [r[-1] for r in rows], changes


if __name__ == "__main__":
    d = locked()
    assert mj.__version__ == "4.0.0"
    with mp.Pool(6) as pool:
        rows = pool.map(
            run, [(i, n, s) for s in d["seeds"] for n in NS for i in range(5)]
        )
    stats = dict(
        p99_ms={
            ARMS[i]: np.percentile([a for j, a, _ in rows if i == j], 99) / 1e6
            for i in range(4)
        },
        frozen_weight_changes=sum(a[2] for a in rows),
        device="CPU",
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        mujoco=mj.__version__,
        torch=str(torch.__version__),
    )
    print(stats)
    json.dump(stats, open("results/latency_memory.json", "w"), indent=2)
    locked()

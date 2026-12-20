from brain import *
from envs_3d import *
import json, time, multiprocessing as mp, hashlib, sys, os, copy
from pathlib import Path

torch.set_num_threads(1)
NS = [6, 8, 5, 10]
TICKS = [150, 499, 600, 750]


def path(i, n, s):
    return f"raw/{s}_{n}_{i}.npz"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def locked():
    d = json.load(open("frozen.json"))
    assert d["seeds"] == list(range(101, 111))
    for p, h in d["hashes"].items():
        assert (
            digest(("sealed_source/" + p) if p in ("verify.py", "eval_g4c.py") else p)
            == h
        ), p
    return d


def noise(key, n):
    return torch.from_numpy(
        np.random.default_rng(key + 8000000).standard_normal((1000, 1, n)).astype("f")
    )


def fd(a):
    # Diagnostic only. Intervene on the command already in the delay line.
    def probe(u):
        b = copy.copy(a)
        b.d = copy.copy(a.d)
        b.prev = u
        b.step(np.zeros_like(u))
        return torso(b)

    return np.stack(
        [
            (probe(a.prev + du) - probe(a.prev - du)) / 0.1
            for du in np.eye(len(a.prev)) * 0.05
        ],
        1,
    )


@torch.inference_mode()
def run(args):
    i, n, s, formal = args
    key = 100000 * n + s if formal else s
    a = Env(key, n)
    x, g = a.obs()
    vel = torso(a)
    d = np.zeros(6, "f")
    eps = noise(key, n)
    if i < 4:
        net = load(i)
        old = [p.clone() for p in net.parameters()]
        f = net.init(1, n)
    rows = []
    hs = []
    bs = []
    refs = []
    preds = []
    bases = []
    for t in range(1000):
        if i < 4:
            tx, tg, td = [torch.from_numpy(k)[None] for k in (x, g, d)]
            start = time.perf_counter_ns()
            mu, _, p, h, q, b, f = net(tx, tg, td, f)
            act = (mu + 0.32 * eps[t]).tanh()
            ns = time.perf_counter_ns() - start
            u = act[0].numpy()
            if net.body:
                preds.append(q[0].numpy())
                bases.append(net.bg(tg)[0].numpy())
            if t in TICKS and net.fast:
                hs.append(h[0].numpy())
                if net.body:
                    bs.append(b[0].numpy())
                    refs.append(fd(a))
        else:
            u = np.zeros(n, "f")
            ns = 0
        score = a.score
        nx, ng = a.step(u, True)
        nv = torso(a)
        rows.append((x, g, d, u, score, a.log, depth(a.d), ns, nv - vel))
        x, g, d, vel = nx, ng, nv - vel, nv
    changes = (
        sum(int(torch.count_nonzero(o != p)) for o, p in zip(old, net.parameters()))
        if i < 4
        else 0
    )
    if formal:
        with open(path(i, n, s), "xb") as out:
            np.savez(
                out,
                **dict(
                    zip(
                        "x g d u score steps enddepth ns target".split(),
                        map(np.asarray, zip(*rows)),
                    )
                ),
                H=hs,
                Hbody=bs,
                fd=refs,
                pred=preds,
                base=bases,
                enc=a.enc,
                port=a.port,
                sign=a.sign,
                bad=a.bad,
                goals=a.goals,
                changes=changes,
            )
    return (
        i,
        [r[7] for r in rows],
        changes,
        float(np.mean([r[4] for r in rows[200:500]])),
    )


if __name__ == "__main__":
    assert mj.__version__ == "4.0.0"
    mode = sys.argv[1]
    if mode == "dev":
        assert not Path("frozen.json").exists()
        with mp.Pool(8) as pool:
            scores = np.array(
                [
                    r[-1]
                    for r in pool.map(
                        run,
                        [
                            (i, 6 + 2 * (s % 2), s, False)
                            for s in range(801, 809)
                            for i in [0, 1, 4]
                        ],
                    )
                ]
            ).reshape(8, 3)
        m = scores.mean(0)
        data = dict(
            full_joint_passive=scores.tolist(),
            means=m.tolist(),
            passed=bool(m[0] > max(m[1:])),
            weights={p: digest(p) for p in FILES},
        )
        print(data)
        json.dump(data, open("results/dev.json", "w"), indent=2)
    if mode == "freeze":
        dev = json.load(open("results/dev.json"))
        assert dev["passed"] and dev["weights"] == {p: digest(p) for p in FILES}
        gate = json.load(open("results/task_gate.json"))
        assert gate["passed"] and gate["passive"] < 0.20 and gate["active"] > 0.40
        files = (
            FILES
            + [str(p) for p in Path(".").glob("*.py") if p.name != "plot_g4c.py"]
            + [
                "LOCK.md",
                "results/train_curve.csv",
                "results/dev.json",
                "results/task_gate.json",
            ]
        )
        json.dump(
            dict(
                seeds=list(range(101, 111)),
                hashes={p: digest(p) for p in files},
                steps=2592000,
                tests=17,
            ),
            open("frozen.json", "x"),
            indent=2,
        )
    if mode == "formal":
        d = locked()
        with mp.Pool(6) as pool:
            rows = pool.map(
                run, [(i, n, s, True) for s in d["seeds"] for n in NS for i in range(5)]
            )
        stats = dict(
            p99_ms={
                ARMS[i]: np.percentile([a for j, a, _, _ in rows if i == j], 99) / 1e6
                for i in range(4)
            },
            frozen_weight_changes=sum(r[2] for r in rows),
            device="CPU",
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            mujoco=mj.__version__,
            torch=str(torch.__version__),
        )
        print(stats)
        json.dump(stats, open("results/latency_memory.json", "x"), indent=2)
        locked()

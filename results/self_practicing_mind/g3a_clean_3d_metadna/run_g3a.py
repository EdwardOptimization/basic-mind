import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["TMPDIR"] = os.getcwd()
import time, json, sys, multiprocessing as mp
from envs_3d import *
from learners import *

B = ["Arm4-3D", "Bot6-3D"]
A = [
    "G3a-MetaDNA",
    "G3a-RandomDNA",
    "Hand-AdamW",
    "Hand-TrueECM",
    "Static-RMA",
    "Passive",
]
L = [9000, 2000, 4000, 3000]


def run(job):
    s, b, k, dev = job[:4]
    inject = len(job) == 5
    N = sum(L) if not dev else L[0]
    t0 = time.time()
    w = World(B[b], s, N)
    assert w.initial == 0
    n = w.n
    agent = None if k == 5 else Agent(n, k, s + 200)
    if k == 4:
        agent.static = True

    def episode(w, N, frozen):
        prev = np.zeros(n)
        perturb = (
            np.random.default_rng(934).normal(0, 1e6, (N + 1, w.m.nv))
            if inject
            else None
        )
        if inject:
            setattr(w.d, "qfrc_actuator", perturb[0])
        trace = np.empty((N, 6 + n))
        if agent:
            agent.mem.fill(0)
        for i in range(N):
            noisy = L[0] <= i < L[0] + L[1]
            injury = L[0] + L[1] <= i < sum(L[:3])
            z = w.obs(i, prev, noisy)
            start = time.perf_counter_ns()
            if agent:
                x, u = agent.act(z, frozen)
            else:
                u = np.zeros(n)
            dt = time.perf_counter_ns() - start
            p, r, pen = w.advance(i, u, noisy, injury)
            if inject:
                setattr(w.d, "qfrc_actuator", perturb[i + 1])
            trace[i] = [*p, r, pen, dt, *u]
            if agent and not frozen:
                y = w.obs(min(i + 1, N - 1), u, noisy)
                if agent.static:
                    y = np.concatenate((y, agent.mem + 0.18 * (y[3:] - agent.mem)))
                cost = np.sum(((p - w.goals[i]) / w.scale) ** 2)
                agent.learn(x, u, np.append(y, np.float32(1)), cost)
            prev = u
        return trace

    if k == 4:
        h = World(B[b], s + 100000, L[0])
        h.order, h.sign = w.order, w.sign
        episode(h, L[0], False)

    def weights():
        return (
            b"".join(p.x.detach().numpy().tobytes() for p in (agent.a, agent.c))
            if agent
            else b""
        )

    start_hash = hashlib.sha256(weights()).hexdigest()
    tr = episode(w, N, k == 4)
    end_hash = hashlib.sha256(weights()).hexdigest()
    if k == 4:
        assert start_hash == end_hash
    if inject:
        orig = np.load(f"raw/{s}_{b}_{k}.npz")
        assert orig["end"] == end_hash and orig["start"] == start_hash
        assert np.delete(tr, 5, 1).tobytes() == np.delete(orig["tr"], 5, 1).tobytes()
        return 0.0
    err = np.linalg.norm((tr[:, :3] - w.goals) / (w.scale if b else 1), axis=1)
    np.savez(
        ("dev" if dev else "raw") + f"/{s}_{b}_{k}.npz",
        tr=tr,
        g=w.goals,
        initial=w.initial,
        start=start_hash,
        end=end_hash,
        rss=__import__("resource").getrusage(0).ru_maxrss,
    )
    print(
        job,
        np.round(
            [
                err.mean(),
                err[-2000:].mean(),
                (tr[:, 3] > 0.5).mean(),
                tr[:, 4].max(),
                time.time() - t0,
            ],
            5,
        ),
        flush=True,
    )


def batch(jobs):
    with mp.get_context("fork").Pool(6) as pool:
        pool.map(run, jobs, chunksize=1)


jobs = [(s, b, k, False) for s in range(101, 111) for b in range(2) for k in range(6)]


def gate():
    rows = []
    for s in [1, 2]:
        for b in range(2):

            def metrics(k):
                z = np.load(f"dev/{s}_{b}_{k}.npz")
                tr = z["tr"]
                assert (
                    z["initial"] == 0
                    and tr[:, 4].max() < 0.026
                    and np.isfinite(tr).all()
                )
                e = np.linalg.norm(
                    (tr[:, :3] - z["g"]) / ([0.18, 0.18, 0.065] if b else 1), axis=1
                )
                return e.mean(), e[-2000:].mean(), (tr[:, 3] > 0.5).mean()

            a, tail, u = metrics(2)
            p, _, _ = metrics(5)
            r = 1 - a / p
            rows.append(
                dict(
                    seed=s,
                    body=B[b],
                    adam=a,
                    passive=p,
                    reduction=r,
                    last2000=tail,
                    upright=u,
                    passed=bool(
                        (r > 0.3 and u >= 0.85) if b else (r > 0.5 and a < 0.16)
                    ),
                )
            )
    return dict(rows=rows, PASS=all(row["passed"] for row in rows))


def sha(file):
    return hashlib.sha256(pathlib.Path(file).read_bytes()).hexdigest()


def locked():
    config = json.load(open("frozen.json"))
    assert gate() == json.load(open("results/clean_base_gate.json")) and gate()["PASS"]
    for f, h in config["files"].items():
        assert sha(f) == h


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        batch([(s, b, k, True) for k in [2, 5] for s in (1, 2) for b in range(2)])
        json.dump(gate(), open("results/clean_base_gate.json", "w"), indent=2)
    elif sys.argv[1] == "formal":
        locked()
        assert not list(pathlib.Path("raw").glob("*.npz"))
        batch(jobs)

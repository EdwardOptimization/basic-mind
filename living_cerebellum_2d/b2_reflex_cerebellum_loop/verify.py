import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
os.environ["TMPDIR"] = os.getcwd()
os.environ["CUDA_CACHE_DISABLE"] = "1"
import runpy
from analysis import *
from report import render
import scipy.stats as stats
import run_b2 as runner
from PIL import Image


def files():
    return sorted(
        p for p in Path(".").rglob("*") if p.is_file() and str(p) != "checksums.sha256"
    )


def manifest():
    return "".join(f"{sha(p)}  {p}\n" for p in files())


def locked():
    c = json.load(open("frozen.json"))
    for p, h in c["sha"].items():
        assert sha(p) == h, p
    assert sha(B1 / "checksums.sha256") == anchor["sha"][str(B1 / "checksums.sha256")]
    for i in range(31, 36):
        p = check(B1 / f"raw/{i}_NoZ.pt")
        assert sha(p) in (B1 / "checksums.sha256").read_text()
        model = load(i)
        assert all(
            not x.requires_grad and x.dtype == t.float32 and x.grad is None
            for x in model.parameters()
        )
    assert (
        not t.backends.cuda.matmul.allow_tf32
        and not t.backends.cudnn.allow_tf32
        and t.are_deterministic_algorithms_enabled()
    )
    assert (
        c["mod"] == [0.2, 2.5, 0.02]
        and c["hp"] == [0.4, 0.01]
        and c["pd"] == [2, 0.35]
        and c["lr"] == 2
    )
    print("PASS lock, SHA-256 x5, frozen FP32, deterministic")
    return c


@t.no_grad()
def reference():
    # Compare the batched online implementation to the archived update classes.
    old = runpy.run_path(str(check(C / "models.py")))
    nl = runpy.run_path(str(D1 / "models.py"))["Residual"]
    net = load(1)
    S, U, A, *_ = sim(2, 3, 8, 18)
    bank = Bank(net, S[0].expand(6, 2, -1, -1, -1), False)
    refs = [
        nl(S[0], net, None),
        nl(S[0], net, anchor["best"]),
        nl(S[0], net, anchor["best"]),
        old["Residual"](S[0], net, "PriorR", [0.995, 10]),
        old["Online"](S[0], "RLS", [0.97, 1]),
    ]
    for i, (s, u, z) in enumerate(zip(S, U, S[1:])):
        label = (reflex(z) >= 0.5).float()
        bank.update(
            *(x.expand(6, 2, *x.shape) for x in (s, u)), A, z.expand(6, 2, *z.shape), i
        )
        for j, m in enumerate(refs):
            p, r = m.predict(s, u, A)
            e = cat(z - p, (label - r)[..., None])
            if j < 3:
                m.learn(features(s, u, A), e, i)
            elif j == 3:
                m.learn(features(s, u, A), e)
            else:
                m.learn(s, u, A, z, label)
            w = bank.nl.W[j] if j < 3 else bank.W[j - 3]
            t.testing.assert_close(m.W, w[0], atol=1e-5, rtol=1e-5)
    print("PASS independent B1c and B1d updates")


def replay(c):
    # Independently instrument backward entry points and the live parameter objects.
    stats_run = dict(actions=0, plans=0)
    nets = []

    def attach(seed):
        net = load(seed)
        nets.append(net)
        return net

    def count_grad(J, u, *args, **kw):
        assert u.shape == (1, 2, 32, 6) and u.requires_grad and u.is_leaf
        assert sys._getframe(1).f_code == gradient.__code__
        stats_run["actions"] += 1
        runner.calls += 1
        return orig(J, u, *args, **kw)

    def no_graph(*args):
        assert not t.is_grad_enabled()
        stats_run["plans"] += 1
        out = plan(*args)
        assert all(not x.requires_grad for x in out)
        return out

    runner.plan = no_graph
    runner.load = attach
    t.autograd.grad = count_grad
    try:
        data, tr = episode(31, 6, 851106, "PolarityFlip", c)
    finally:
        runner.plan = plan
        runner.load = load
        t.autograd.grad = guard
    assert stats_run == dict(actions=240, plans=240)
    assert all(p.grad is None and not p.requires_grad for p in nets[0].parameters())
    with np.load("raw/31_PolarityFlip_6.npz") as q:
        for a, b in [(data, q["metrics"]), (tr, q["freeze"])]:
            np.testing.assert_array_equal(a, b)
    print(
        "PASS 240-step PolarityFlip replay, action-only grad, zero sampler grad and backward"
    )


def independent(tables):
    values = {}
    for seed, suite, n, world in cases():
        a = np.load(f"raw/{seed}_{suite}_{n}.npz")["metrics"].astype(float)
        if suite in faults:
            a = a[-60:]
        q = a.mean((0, 2))
        q[:, 3:] *= len(a)
        q[:, 4:] *= 0.02
        for j, v in enumerate(q):
            key = (tasks[j % 2], suite, arms[j // 2], seed)
            values.setdefault(key, []).append([*v, v[4] + v[5]])
    ps = {k: np.mean(v, 0) for k, v in values.items()}
    z = tables["contrasts"]
    assert len(z) == 171
    pv = []
    for r in z.itertuples():

        def vector(name):
            return np.array(
                [
                    ps[r.task, r.suite, name, i][metrics.index(r.metric)]
                    for i in range(31, 36)
                ]
            )

        delta = vector(r.baseline) * r.factor - vector(r.arm)
        if r.metric == "distance":
            delta = -delta
        res = stats.ttest_1samp(delta, 0)
        np.testing.assert_allclose(
            [delta.mean(), *res.confidence_interval()],
            [r.benefit, r.lo, r.hi],
            atol=1e-11,
        )
        pv.append(res.pvalue)
    adj = np.zeros(len(pv))
    p = 0
    for k, i in enumerate(sorted(range(len(pv)), key=pv.__getitem__)):
        p = max(p, (len(pv) - k) * pv[i])
        adj[i] = min(1, p)
    np.testing.assert_allclose(adj, z.holm, atol=1e-10)
    print("PASS independently recomputed paired 95% intervals and Holm")


def verify():
    assert Path("checksums.sha256").read_text() == manifest()
    cfg = locked()
    reference()
    tables, audit = aggregate()
    audit["open_loop_max_abs"] = equivalence()
    assert audit == json.load(open(root / "audit.json"))
    print(
        "PASS open loop", audit["open_loop_max_abs"], "all batches finite, freeze exact"
    )
    replay(cfg)
    independent(tables)
    for k, v in tables.items():
        pd.testing.assert_frame_equal(
            v,
            pd.read_csv(root / (k + ".csv")),
            check_exact=False,
            atol=1e-13,
            rtol=1e-12,
        )
    assert (
        render(tables["summary"], tables["contrasts"], audit)
        == Path("REPORT.md").read_text()
    )
    Image.open("figures/b2_reflex_cerebellum_loop.png").verify()
    assert Path("checksums.sha256").read_text() == manifest()
    print("PASS tables, report, figure and all file SHA-256")


if __name__ == "__main__":
    verify()

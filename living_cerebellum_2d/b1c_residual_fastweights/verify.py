"""Run python3 -B verify.py from this directory, with B1 and B1b alongside."""

import os, sys, hashlib
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
os.environ["OMP_NUM_THREADS"] = "1"
from analysis import *
import torch

B = Path("../b1_morph_soup_model")


def sha(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for x in iter(lambda: f.read(1048576), b""):
            h.update(x)
        return h.hexdigest()


def manifest(p):
    return {s[66:]: s[:64] for s in p.read_text().splitlines()}


def identical(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and np.array_equal(a.view(np.uint32), b.view(np.uint32))
    )


def devcheck():
    from itertools import product

    rows = [json.loads(x) for x in open("dev.jsonl")]
    assert len(rows) == 100
    for k, grid in zip(
        arms,
        [
            product([0.05, 0.2, 0.5, 1.0], [0.001, 0.02], [0.01, 1.0]),
            product([0.97, 0.995, 1.0], [0.1, 1.0, 10.0]),
        ],
    ):
        scores = {}
        for h in grid:
            s = []
            for seed in [1, 2]:
                sig, _ = weights(f"raw/dev{seed}.pt")
                for fault in ("", "train"):
                    (r,) = [
                        x
                        for x in rows
                        if (x["k"], x["seed"], x["fault"], x["hp"])
                        == (k, seed, fault, list(h))
                    ]
                    assert r["net"] == sig and not any(r["calls"].values())
                    a = r["scores"]
                    assert len(a) == 2 + bool(fault) and np.isfinite(a).all()
                    s.append((a[0] + a[1]) * 0.5 + sum(a[2:]))
            scores[h] = sum(s) / 6
        assert list(min(scores, key=scores.get)) == cfg["best"][k]


def weights(p):
    d = torch.load(p, map_location="cpu", weights_only=True)
    assert all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in d.values())
    return hashlib.sha256(
        b"".join(x.numpy().tobytes() for x in d.values())
    ).hexdigest(), sum(x.numel() for x in d.values())


def audit():
    base = json.loads((B / "frozen.json").read_text())
    assert (
        cfg["test"] == base["test"]
        and len(cfg["test"]) == 16
        and seeds == base["seeds"] == list(range(31, 36))
    )
    for p, h in cfg["sha"].items():
        assert sha(p) == h, p
    hist = manifest(B / "checksums.sha256")

    def same(p, local=True):
        digest = sha(B / p)
        assert digest == hist[p] and (not local or sha(p) == digest), p

    same("soup_env.py")
    assert sha("soup_env.py") == base["sha"]["soup_env.py"]
    devcheck()
    signatures = {}
    for i in seeds:
        p = f"raw/{i}_NoZ.pt"
        same(p, False)
        signatures[i], count = weights(B / p)
        assert count == 12313
    events = [json.loads(x) for x in open("raw/events.jsonl")]
    assert (
        events[0]["lock"] == sha("frozen.json")
        and not events[0]["tf32"]
        and events[0]["deterministic"]
    )
    log = {(x["case"], x["seed"], x["kind"]): x for x in events[1:-1]}
    assert len(events) == 482 and len(log) == 480
    frozen = baseline = 0
    for g, ns in groups.items():
        for n in ns:
            same(f"raw/{n}.npz")
            with np.load(f"raw/{n}.npz") as env:
                assert all(np.isfinite(v).all() for v in env.values())
                S, U, A = env["s"], env["a"], env["adj"]
                G = A + A.T
                X = np.concatenate(
                    [
                        S[:-1],
                        U[..., None],
                        np.ones_like(U[..., None]),
                        (G @ S[:-1]) / G.sum(1, keepdims=True),
                    ],
                    -1,
                )
            for i in seeds:
                for k in (
                    ["NoZ", "BP", "RLS"]
                    + arms
                    + (["FrozenN", "FrozenR"] if g in faults else [])
                ):
                    p = f"raw/{n}_{i}_{k}.npz"
                    e = log[n, i, k]
                    b = 200 * int(k == "BP")
                    assert e["calls"] == {
                        "Tensor.backward": b,
                        "torch.autograd.backward": b,
                        "torch.autograd.grad": 0,
                    }
                    assert (
                        e["finite"]
                        and e["weights"] == signatures[i]
                        and e["sha"] == sha(p)
                    )
                    with np.load(p) as data:
                        a = {key: data[key] for key in "pro"}
                        if k not in refs:
                            a["w"] = mmap_w(p)
                    assert all(
                        x.dtype == np.float32 and np.isfinite(x).all()
                        for x in a.values()
                    )
                    assert a["r"].min() >= 0 and a["r"].max() <= 1
                    if k in refs:
                        same(p)
                        baseline += 1
                        if k == "NoZ":
                            prior = a
                        continue
                    W = a["w"]
                    assert W.shape == (201, *S.shape[1:3], 18, 9) and not W[0].any()
                    y = np.einsum("...d,...do->...o", X, W[:-1])
                    np.testing.assert_allclose(
                        a["p"], prior["p"] + y[..., :8], atol=2e-6, rtol=1e-5
                    )
                    np.testing.assert_allclose(
                        a["r"],
                        np.clip(prior["r"] + y[..., 8], 0, 1),
                        atol=2e-6,
                        rtol=1e-5,
                    )
                    if k == "PriorN":
                        eta, gamma, eps = cfg["best"][k]
                        err = np.concatenate(
                            [S[1:] - a["p"], (labels(S[1:]) - a["r"])[..., None]], -1
                        )
                        gain = eta * X / (eps + (X**2).sum(-1, keepdims=True))
                        for j in range(200):
                            expected = (1 - gamma) * W[j] + gain[j, ..., None] * err[
                                j, ..., None, :
                            ]
                            assert np.abs(W[j + 1] - expected).max() < 2e-7
                    if k.startswith("Frozen"):
                        with np.load(f"raw/{n}_{i}_Prior{k[-1]}.npz") as live:
                            for key, stop in dict(p=101, r=101, o=11, w=101).items():
                                other = (
                                    mmap_w(f"raw/{n}_{i}_Prior{k[-1]}.npz")
                                    if key == "w"
                                    else live[key]
                                )
                                assert identical(a[key][:stop], other[:stop])
                        assert identical(
                            W[100:], np.broadcast_to(W[100], W[100:].shape)
                        )
                        frozen += 1
    assert baseline == 240 and frozen == 80
    assert (
        sha(home)
        == manifest(home.parent.parent / "checksums.sha256")["results/per_seed.csv"]
    )
    return dict(
        suites=16,
        weights=5,
        parameters=count,
        baseline=baseline,
        frozen=frozen,
        guarded_non_bp=400,
        forbidden_calls=0,
        nonfinite=0,
        dev=100,
        homeo=sha(home),
        **events[0],
        **events[-1],
    )


def files():
    return sorted(
        str(p)
        for p in Path(".").rglob("*")
        if p.is_file() and p.name != "checksums.sha256" and not str(p).startswith(".")
    )


def independent_stats():
    from scipy.stats import ttest_rel

    raw = pd.read_csv("results/per_seed.csv", float_precision="round_trip")
    s = pd.read_csv("results/summary.csv", float_precision="round_trip")
    keyed = (
        raw[raw.against == "self"]
        .set_index(["suite", "model", "metric", "seed"])
        .value.sort_index()
    )
    old = pd.read_csv(B / "results/per_seed.csv")
    old = (
        old[
            (old.model.isin(["NoZ", "BP", "RLS"]))
            & old.metric.isin(
                ["one", "ten", "auc", "at50", "late", "rec", "first16", "last16"]
            )
        ]
        .set_index(["suite", "model", "metric", "seed"])
        .value
    )
    assert len(old) == 23 * 3 * 8 * 5
    np.testing.assert_allclose(keyed.loc[old.index], old, atol=1e-12)
    for k in arms:
        rows = []
        for x in s[(s.model == k) & s.main].itertuples():
            a = keyed.loc[x.suite, k, x.metric].values
            b = keyed.loc[x.suite, x.against, x.metric].values
            test = (
                ttest_rel(a, b) if x.metric == "auc" else ttest_rel(np.ones(5), a / b)
            )
            ci = test.confidence_interval()
            np.testing.assert_allclose(
                [ci.low, ci.high, test.pvalue], [x.lo, x.hi, x.p], atol=1e-12
            )
            rows.append((test.pvalue, x.holm))
        assert len(rows) == 22
        adj = 0
        for j, (p, h) in enumerate(sorted(rows)):
            adj = min(1, max(adj, p * (22 - j)))
            assert abs(adj - h) < 1e-10


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["seal"]:
        Path("checksums.sha256").write_text(
            "".join(f"{sha(p)}  {p}\n" for p in files())
        )
    else:
        d = audit()
        if sys.argv[1:] == ["audit"]:
            Path("results/audit.json").write_text(json.dumps(d, indent=2))
        else:
            assert d == json.load(open("results/audit.json"))
            for name, v in run().items():
                assert (
                    v.to_csv(index=False).encode()
                    == Path("results/" + name + ".csv").read_bytes()
                ), name
            independent_stats()
            import report, plot

            assert report.render() == Path("REPORT.md").read_text()
            assert plot.path.read_bytes() == plot.draw()
            assert manifest(Path("checksums.sha256")) == {p: sha(p) for p in files()}
            print("PASS", d)

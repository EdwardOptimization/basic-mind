import os
from pathlib import Path

os.environ.update(
    TMPDIR=str(Path.cwd()),
    CUDA_CACHE_DISABLE="1",
    MPLCONFIGDIR=str(Path(".mpl").resolve()),
)
from audit import *
from replay import replay
from report import render
from analysis import seeds
from analysis import compute
from scipy.stats import ttest_rel, t as student
from PIL import Image
import pandas as pd


def matches(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-10, atol=2e-10, equal_nan=True)


def independent(tab):
    rows = tab["per_seed"].set_index(["label", "arm", "seed"])
    by = tab["by_size"].set_index(["label", "arm"])
    curve = tab["curves"].set_index(["label", "arm", "tick"]).sort_index()
    metrics = ["v", "red", "x", "phase_spread", "r_hit", "a_hit"]
    values = {}
    for l in labels:
        n = int(l[-1])
        inj = l.startswith("Joint")
        start = 750 if inj else 700
        frames = []
        for seed in seeds:
            with np.load(f"raw/{seed}_{l}.npz") as d:
                replay(d, json.load(open("frozen.json"))["cfg"])
                delta = d["dx"].astype("d")
                danger = d["red"].astype(float)
                amp = d["snap"]
                phase = d["phase"].astype("d")
                hit = d["hit"].argmax(1)
                m = delta.shape[1]
                data = np.full((m, 1000, 6), np.nan)
                data[:, :, 0] = delta.sum(2).T * (50000 / B)
                data[:, :, 1] = np.count_nonzero(danger, axis=(2, 3)).T / (B * n)
                data[:, :, 2] = delta.cumsum(0).sum(2).T * (1000 / B)
                for k in range(m):
                    j = {0: 0, 1: 1, 3: 2, 4: 3}.get(k)
                    if j is not None and l in ("Tree7", "Spider9"):
                        offset = 2 if l == "Tree7" else 3
                        phi = phase[:, j, :, offset : offset + 4]
                        norm = np.hypot(np.sin(phi).sum(-1), np.cos(phi).sum(-1))
                        data[k, :, 3] = 1 - norm.sum(-1) / (B * 4)
                    if inj:
                        data[k, :, 4] = danger[:, k, np.arange(B), hit].sum(-1) / B
                        if j is not None:
                            data[k, :, 5] = (
                                amp[:, j][:, np.arange(B) * n + hit]
                                .astype("d")
                                .mean(1)[np.arange(1000) // 50]
                            )
                    r = rows.loc[(l, arms[k], seed)]
                    matches(r[metrics].to_numpy(float), data[k, start:].mean(0))
                    matches([r.pre_r, r.pre_a], data[k, 400:500, 4:].mean(0))
                    values.setdefault((l, arms[k]), []).append(
                        data[k, start:, 0].mean()
                    )
                frames.append(data)
        mean = np.mean(frames, axis=0)
        for k, y in enumerate(mean):
            matches(curve.loc[(l, arms[k]), metrics].to_numpy(), y)
            r = by.loc[(l, arms[k])]
            matches(r[metrics].to_numpy(float), y[start:].mean(0))
            matches([r.pre_r, r.pre_a], y[400:500, 4:].mean(0))
    for name, (u, v) in {
        "Trees": ("Tree7", "Spider9"),
        "Chains": ("C4", "C6"),
        "Injury": ("JointLock-C6", "JointLock-Tree7"),
    }.items():
        for arm in arms:
            if (u, arm) in values:
                values[name, arm] = np.mean([values[u, arm], values[v, arm]], 0)

    def estimate(r, y):
        mean = np.mean(y)
        interval = student.interval(0.95, 4, loc=mean, scale=np.sqrt(np.var(y) / 4))
        matches([r["mean"], r.lo, r.hi], [mean, *interval])

    for _, r in tab["summary"].iterrows():
        estimate(r, values[r.label, r.arm])
    c = tab["contrasts"]
    assert len(c) == 20 and not c.duplicated(["label", "ref"]).any()
    ps = []
    for _, r in c.iterrows():
        x = np.array(values[r.label, arms[0]])
        y = np.zeros(5) if r.ref == "Zero" else values[r.label, r.ref]
        estimate(r, x - y)
        ps.append(ttest_rel(x, y).pvalue)
    matches(c.p, ps)
    adjusted = [
        min(1, max(q * (20 - j) for j, q in enumerate(sorted(ps)) if q <= p))
        for p in ps
    ]
    matches(c.holm, adjusted)
    assert np.array_equal(c.ok, (np.array(adjusted) < 0.05) & (c["mean"] > 0))


@t.no_grad()
def live_physics():
    # Additional, short fresh comparison. Full 1000-step direct B1 runs are sealed in physics.log.
    ref = {}
    exec((B1 / "soup_env.py").read_text(), ref)
    for label in labels:
        n = int(label[-1])
        p = tree(n)
        args = (31, n, 24, 20, "JointLock" if label.startswith("Joint") else "", p)
        s, u, *_ = ref["sim"](*args)
        it = stream.__wrapped__(1, 0, *args)
        first, A, U, m, actions, *_ = next(it)
        actual = t.stack([first] + [it.send(cmd)[0] for cmd in U.transpose(0, 1)])
        assert t.equal(s, actual) and t.equal(u, t.stack(actions))


def inventory():
    return sorted(
        str(p)
        for p in Path(".").rglob("*")
        if p.is_file() and str(p) != "checksums.sha256"
    )


def manifest():
    return "".join(f"{sha(p)}  {p}\n" for p in inventory())


if __name__ == "__main__":
    assert __debug__
    assert manifest() == Path("checksums.sha256").read_text()
    assert len(list(Path("raw").glob("*.npz"))) == 35
    live_physics()
    logged = json.load(open("results/audit.json"))
    assert json.loads(json.dumps(audit())) == logged
    tables = {}
    for name, expected in compute().items():
        tables[name] = pd.read_csv("results/" + name + ".csv")
        pd.testing.assert_frame_equal(
            tables[name],
            expected.reset_index(drop=True),
            check_dtype=False,
            atol=1e-10,
            rtol=1e-10,
        )
    independent(tables)
    assert render(tables, logged) == Path("REPORT.md").read_text()
    with Image.open("figures/b7_graph_cpg_l2.png") as im:
        assert im.size == (2520, 3240)
        im.verify()
    check_mode()
    assert manifest() == Path("checksums.sha256").read_text()
    print(
        "PASS",
        len(inventory()),
        "files, 35 paired runs, 20 Holm contrasts, B1 max error 0.0",
    )

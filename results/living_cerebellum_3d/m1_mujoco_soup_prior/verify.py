violations = []
import os
from pathlib import Path

for k in ["TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR"]:
    os.environ[k] = str(Path.cwd() if k == "TMPDIR" else Path.cwd() / ".cache")
os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    CUDA_CACHE_DISABLE="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)
import analysis as a
from train_eval_m1 import *
import pandas as pd
from scipy.stats import ttest_rel, t as student
from scipy.stats import mannwhitneyu


def roc_auc_score(y, p):
    return mannwhitneyu(p[y], p[~y], method="asymptotic").statistic / (
        y.sum() * (~y).sum()
    )


def f1_score(y, p):
    return 2 * np.sum(y & p) / (y.sum() + p.sum())


import report, placement


def eq(x, y):
    np.testing.assert_allclose(x, y, rtol=3e-6, atol=1e-7)


def same(x, y):
    assert x.tobytes() == y.tobytes()


def files():
    return sorted(
        p
        for p in Path(".").rglob("*")
        if p.is_file()
        and p.name != "checksums.sha256"
        and p.parts[0] not in [".cache", "torchinductor_quyaonan", "__pycache__"]
    )


def manifest():
    return "".join(f"{sha(p)}  {p}\n" for p in files())


def physical():
    o = json.loads(Path("physics.json").read_text())
    for name, (v, d, g) in test().items():
        eq([v, d, g], o["check"][name])
        assert v < 0.05 and d < 0.026 and g > 0.1
    s = np.concatenate(
        [
            twitch((n, j, 0, i))[0][1:].reshape(-1, 13)
            for n in tiny
            for j in (1, 2)
            for i in range(8)
        ]
    )
    eq(np.mean(alarm(s) > 1), 0.14)


def alarm(s):
    return (
        np.stack(
            [np.abs(s[..., 0]) / 1.04, s[..., 11] / 0.65, np.abs(s[..., 12]) / 0.94]
        ).max(0)
        / q
    )


def nrmse(y, x):
    y = y.astype("d")
    return np.linalg.norm(y - x) / np.linalg.norm(y - y.mean((0, 1, 2), keepdims=True))


def checkdata(seed, nets, df):
    def check(phase, model, **kw):
        for key, val in kw.items():
            eq(df.loc[(seed, phase, name, model, key)], val)

    for name in zoo:
        d = dict(a.load(seed, name, "open"))
        for v in d.values():
            assert np.isfinite(v).all()
        S, R, U, A = [d[k] for k in ("S", "R", "U", "A")]
        assert S.shape[:2] == (32, 201)
        for i in np.flatnonzero(d["depth"] >= 0.026):
            b = Body(name, seed, 2, int(i))
            if a.root == Path("supplement"):
                placement.place(b)
            b.obs()
            worst = (-1, b.depth)
            for step in range(200):
                if step % 5 == 0:
                    cmd = b.r.uniform(-1, 1, b.m.nu)
                b.step(cmd)
                if b.depth > worst[1]:
                    worst = (step, b.depth)
            eq(worst[1], d["depth"][i])
            violations.append((str(a.root), seed, name, int(i), *worst))
        if a.root == Path("supplement"):
            if name.startswith("Snake"):
                raw = np.load(f"raw/{seed}_{name}_open.npz")
                same(U, raw["U"])
                for i in range(32):
                    b = Body(name, seed, 2, i)
                    if placement.place(b):
                        same(b.obs()[0], S[i, 0])
                    else:
                        same(S[i], raw["S"][i])
        y = S[:, 1:]
        expected = R.astype("d").swapaxes(-1, -2)[:, :, :, None] @ R[
            :, :, None, :, :, :2
        ].astype("d")
        eq(edge(T(R)).cpu().numpy(), expected.reshape(*expected.shape[:-2], 6))
        eq(S[..., 2:5], -R[..., 2, :])
        if a.root == Path(".") or name in ("Snake6", "Snake8"):
            model = RLS(T(S[:, 0]), hp)
            states, actions, adj = T(S), T(U), T(A)
            for step in range(200):
                now = states[:, step : step + 1]
                pred, prob = model.pred(now, actions[:, step : step + 1], adj[:, None])
                same(
                    cat(pred, prob[..., None]).cpu().numpy(),
                    d["p20"][:, step : step + 1],
                )
                if step % 10 == 0:
                    z = now
                    for j in range(step, step + 10):
                        z = model.pred(z, actions[:, j : j + 1], adj[:, None])[0].clamp(
                            -6, 6
                        )
                    same(z[:, 0].cpu().numpy(), d["v20"][:, step // 10])
                model.update(now[:, 0], actions[:, step], adj, states[:, step + 1])
        true = (alarm(y) > 1).flatten()
        for k, model in enumerate(a.nets):
            for j in range(1 + int(k < 2 and name in a.walk[:2])):
                p, v = [d[f"{c}{k}{j}"] for c in "pv"]
                prob = p[..., 13].flatten()
                check(
                    "reverse" if j else "open",
                    model,
                    n1=nrmse(y, p[..., :13]),
                    n10=nrmse(y[:, 9::10], v),
                    auc=roc_auc_score(true, prob),
                    f1=f1_score(true, prob >= 0.5),
                )
                if j:
                    diff = max(abs(p - d[f"p{k}0"]).max(), abs(v - d[f"v{k}0"]).max())
                    check("reverse", model, maxdiff=diff)
                    if k == 0:
                        assert diff < 1e-5
                if k < 2:
                    adj = T(A)
                    if j:
                        adj = adj.mT.contiguous()
                    z, l = nets[k](T(S[:, :-1]), T(U), adj[:, None], T(R[:, :-1]))
                    same(cat(z, l.sigmoid()[..., None]).cpu().numpy(), p)
                    state, orient = T(S[:, :-1:10]), T(R[:, :-1:10])
                    for step in range(10):
                        next_s, _ = nets[k](
                            state, T(U[:, step::10]), adj[:, None], orient
                        )
                        orient = advance(orient, state, next_s)
                        state = next_s.clamp(-6, 6)
                    same(state.cpu().numpy(), v)
    for name in a.walk:
        for flip in range(1 + (name != "Hex12")):
            data = a.load(seed, name, flip)
            x, h = data["trace"], data["hit"]
            assert np.isfinite(x).all() and x.shape[:3] == (200, 5 + flip, 16)
            same(x[1:, :, :, :, :13], x[:-1, :, :, :, 13:26])
            eq(x[:, 0, ..., 26], x[:, 0, ..., 27])
            eq(x[..., 29], np.broadcast_to(x[:, :1, ..., 29], x[..., 29].shape))
            eq(
                x[0, ..., :13],
                np.broadcast_to(x[0, :1, ..., :13], x[0, ..., :13].shape),
            )
            motor = x[..., 27].copy()
            if flip:
                motor[100:, :, np.arange(16), h] *= -1
                same(x[:100, 4], x[:100, 5])
                st = a.load(seed, name, "1-state")["state"]
                assert np.isfinite(st).all() and st.shape == (
                    200,
                    2,
                    16,
                    x.shape[3],
                    395,
                )
                same(st[:100, 0], st[:100, 1])
                same(st[..., 0], x[:, 4:, ..., 30])
                for step in st[100:, 1]:
                    same(step, st[99, 1])
            same(motor, x[..., 28])
            for k, arm in enumerate(a.arms[: 5 + flip]):
                m = x[:, k]
                if flip:
                    m = np.stack([m[150:, i, j] for i, j in enumerate(h)], 1)
                load = alarm(m[..., 13:26])
                check(
                    "hit" if flip else "track",
                    arm,
                    mse=np.mean((m[..., 13] - m[..., 29]) ** 2, dtype="d"),
                    rate=np.mean(load > 1),
                    area=np.maximum(0, load - 1).sum(0, dtype="d").mean() * 0.02,
                )


def statistics(df):
    c = pd.read_csv(a.root / "results/contrasts.csv")
    ps = []
    for row in c.itertuples():

        def values(model, phase):
            return np.array(
                [df.loc[(s, phase, row.body, model, row.metric)] for s in a.seeds]
            )

        ph = ["", "open", "track", "hit"][row.gate]
        x = values(row.base, ph)
        y = values(row.candidate, "reverse" if row.base == row.candidate else ph)
        d = (x - y) * (-1 if row.base == row.candidate or row.metric == "auc" else 1)
        w = student.isf(0.025, 4) * d.std(ddof=1) / np.sqrt(5)
        eq(
            [row.ref, row.val, row.effect, row.lo, row.hi],
            [x.mean(), y.mean(), d.mean(), d.mean() - w, d.mean() + w],
        )
        eq(row.relative, d.mean() / x.mean())
        ps.append(ttest_rel(x, y).pvalue if d.std() else float(not d.mean()))
    eq(c.p, ps)
    running = 0
    for i, k in enumerate(np.argsort(ps)):
        running = max(running, min(1, (27 - i) * ps[k]))
        eq(c.holm[k], running)
        assert bool(c.ok[k]) == bool(
            running < 0.05
            and c.effect[k] > 0
            and c.relative[k] >= c.cutoff[k]
            and (c.metric[k] != "auc" or c.val[k] >= 0.90)
        )
    assert len(ps) == 27
    assert (
        c.groupby("gate").ok.all().tolist()
        == json.loads((a.root / "results/audit.json").read_text())["gates"]
    )


@t.no_grad()
def main():
    guard()
    assert (
        not t.backends.cuda.matmul.allow_tf32
        and t.are_deterministic_algorithms_enabled()
    )
    assert manifest() == Path("checksums.sha256").read_text()
    for p, h in json.loads(Path("frozen.json").read_text()).items():
        assert sha(p) == h
    physical()
    shifts = json.loads(Path("supplement/shifts.json").read_text())
    assert shifts == placement.inventory() and len(shifts) == 9
    for line in Path("supplement/pre.sha256").read_text().splitlines():
        digest, path = line.split()
        assert sha(path) == digest
    replay = json.loads(Path("results/replay.json").read_text())
    assert len(replay) == 25 and max(replay.values()) < 0.026
    for a.root in [Path("."), Path("supplement")]:
        df = (
            pd.read_csv(a.root / "results/per_seed.csv")
            .set_index(["seed", "phase", "body", "model", "metric"])
            .value
        )
        assert df.index.is_unique
        for seed in a.seeds:
            log = json.loads(Path(f"raw/{seed}_audit.json").read_text())
            fit = json.loads(Path(f"raw/{seed}_train.json").read_text())
            assert (
                max(log["peak"], fit["peak"]) < 3e9
                and log["guard"] == "fail"
                and log["grad"] == log["backward"] == log["nonfinite"] == 0
            )
            nets = [read(seed, k) for k in ("SymNorm3D", "DirSum3D")]
            assert (
                hashlib.sha256(
                    bytesof([p for n in nets for p in n.parameters()])
                ).hexdigest()
                == log["weights"]
            )
            for k, h in fit["hashes"].items():
                assert sha(f"raw/{seed}_{k}.pt") == h
            for net in nets:
                assert sum(p.numel() for p in net.parameters()) <= 20480
                assert all(
                    p.dtype == t.float32 and not p.requires_grad and t.isfinite(p).all()
                    for p in net.parameters()
                )
            assert sum(p.numel() for p in nets[0].parameters()) == 17902
            checkdata(seed, nets, df)
            for model in a.nets:
                for key in ["n1", "n10", "auc", "f1"]:
                    eq(
                        df.loc[(seed, "open", "InDist-3D", model, key)],
                        np.mean([df.loc[(seed, "open", n, model, key)] for n in tiny]),
                    )
            print(seed, "OK", flush=True)
        for r in pd.read_csv(a.root / "results/summary.csv").itertuples():
            vals = df.xs((r.phase, r.body, r.model, r.metric), level=[1, 2, 3, 4])
            assert len(vals) == 5
            w = student.isf(0.025, 4) * vals.sem()
            eq([r.mean, r.lo, r.hi], [vals.mean(), vals.mean() - w, vals.mean() + w])
        statistics(df)
    a.root = Path(".")

    assert Path("REPORT.md").read_text() == report.render()
    print("PASS numerical integrity and", len(files()), "SHA-256")
    if violations:
        print(*violations, sep="\n")
        raise SystemExit("FAIL physics: 26 mm depth threshold exceeded")
    print("PASS")


if __name__ == "__main__":
    main()

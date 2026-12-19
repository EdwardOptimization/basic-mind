"""Read-only independent reconstruction. Does not import simulation, models, scoring or report code."""

import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_1samp


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.load(open(p))


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-10, rtol=1e-9, equal_nan=True)


def manifest():
    files = {
        str(p)
        for p in Path(".").rglob("*")
        if p.is_file() and p.name != "checksums.sha256"
    }
    saved = {
        line[66:]: line[:64]
        for line in Path("checksums.sha256").read_text().splitlines()
    }
    assert files == saved.keys(), files ^ saved.keys()
    for p in files:
        assert sha(p) == saved[p], p
    return len(files)


seeds = list(range(31, 36))
injuries = "JointLock SpringSnap PolarityFlip FrictionJump".split()
groups = dict(InDist=["C2", "C3", "C4"], Scale=["C6", "C8", "C10"], Topo=["Y", "Limbs"])
for f in injuries:
    groups[f] = [f + "3", f + "6"]


def audit():
    cfg = read("frozen.json")
    for f, h in cfg["sha"].items():
        assert sha(f) == h
    assert (
        cfg["seeds"] == seeds
        and cfg["dev"] == [1, 2]
        and cfg["steps"] == 480
        and cfg["H"] == 16
    )
    assert cfg["test"] == {s: 91000 + i for i, s in enumerate(sum(groups.values(), []))}
    for kind, grid in read("dev.json")["scores"].items():
        assert cfg["best"][kind] == json.loads(
            min(grid, key=lambda k: np.mean(grid[k]))
        )
    phy = read("physics.json")
    assert len(phy) == 48
    for d in phy:
        assert d["min_y"] >= -1e-6 and d["max"] < 100
        if d["mode"] == "quiet":
            assert d["tail"] / d["E0"] < 0.05
        elif d["mode"] == "normal":
            assert 0.05 <= d["rate"] <= 0.25
        else:
            assert d["response"] > 0.01
        if d["mode"] == "JointLock":
            assert d["motion"] < 1e-4 and d["locked"] > d["healthy"]
    a = read("results/audit.json")
    ev = [json.loads(x) for x in open("raw/events.jsonl")]
    assert ev[0]["lock"] == sha("frozen.json") and ev[0]["tf32"] == [False, False]
    assert all(a[k] == v for k, v in ev[0].items())
    assert ev[-1]["peak"] == a["peak_bytes"] < 2 * 1024**3
    weights = {}
    cases = set()
    train = set()
    test = set()
    heights = []
    lift = []
    for e in ev[1:-1]:
        if "train" in e:
            n = e["n"]
            key = e["key"]
            assert not test and n in [2, 3, 4] and e["train"] in seeds
            assert key == 100 * e["train"] + n and key not in cfg["test"].values()
            assert e["shape"] == [128, 384, n] and e["perturbed"] == 192
            assert np.array_equal(e["adj"], np.eye(n, k=-1))
            train.add(key)
        elif "fit" in e:
            k = e["model"]
            i = e["fit"]
            assert not test and len(e["loss"]) == 480 and np.isfinite(e["loss"]).all()
            state = torch.load(f"raw/{i}_{k}.pt", map_location="cpu", weights_only=True)
            assert all(
                v.dtype == torch.float32 and torch.isfinite(v).all()
                for v in state.values()
            )
            if k == "Fast":
                assert sum(v.numel() for v in state.values()) == 13441
            digest = hashlib.sha256(
                b"".join(v.numpy().tobytes() for v in state.values())
            ).hexdigest()
            assert digest == e["weights"]
            weights[i, k] = digest
        elif "test" in e:
            s = e["test"]
            assert len(weights) == 15 and cfg["test"][s] == e["key"] and e["y"] >= -1e-6
            assert e["fault"] == next((f for f in injuries if s.startswith(f)), "")
            test.add(s)
            heights.append(e["y"])
            lift.append(e["lift"])
        else:
            s, i, k = e["case"], e["seed"], e["kind"]
            assert s in test and e["finite"] and (s, i, k) not in cases
            amount = 200 if k == "BP" else 0
            assert e["calls"] == {
                "Tensor.backward": amount,
                "torch.autograd.backward": amount,
                "torch.autograd.grad": 0,
            }
            assert e["weights"] == (
                "" if k in ("BP", "RLS") else weights[i, "Fast" if k == "Frozen" else k]
            )
            cases.add((s, i, k))
    assert len(train) == len(weights) == a["train"] == 15 and len(test) == 16
    assert (
        len(cases) == a["cases"] == 440
        and a["bp_backward"] == 16000
        and a["frozen_pairs"] == 40
    )
    assert a["leaks"] == a["forbidden"] == a["nonfinite"] == 0
    assert a["min_height"] == min(heights) and a["max_lift"] == max(lift)
    return cases


def compute(s, env, i, k):
    n = s.shape[-2]
    with np.load(f"raw/{env}_{i}_{k}.npz") as file:
        raw = dict(file)
    for x in raw.values():
        assert x.dtype == np.float32 and np.isfinite(x).all()
    assert (
        raw["p"].shape == s.shape
        and raw["r"].shape == s.shape[:-1]
        and raw["o"].shape == s[::10].shape
    )
    if k == "Frozen":
        with np.load(f"raw/{env}_{i}_Fast.npz") as a:
            for key, m in [("z", 101), ("p", 100), ("o", 10), ("r", 100)]:
                assert a[key][:m].tobytes() == raw[key][:m].tobytes()
        assert not np.diff(raw["z"][100:], axis=0).any()
    truth = (
        np.max(
            np.abs(s[..., [7, 0, 6]]) / np.array([0.72, 1.5, 1.1], np.float32), axis=-1
        ).ravel()
        >= 1
    )
    prob = raw["r"].ravel()
    assert prob.min() >= 0 and prob.max() <= 1
    # AUC via sorted negative scores, half credit for ties
    neg = np.sort(prob[~truth])
    pos = prob[truth]
    auc = (
        np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    ).mean() / (2 * len(neg))
    tp = np.count_nonzero(pos >= 0.5)

    def rms(x):
        return np.linalg.norm(x.ravel()) / np.sqrt(x.size)

    diff = s.astype(float) - raw["p"]
    mse = np.einsum("tbnd,tbnd->tb", diff, diff) / (8 * n)
    at = np.where(
        mse[100:] <= mse[50:100].mean(0) * 1.5**2, np.arange(100)[:, None], 100
    ).min(0)
    d = dict(
        first16=rms(diff[:16]),
        last16=rms(diff[-16:]),
        one=rms(diff),
        ten=rms(s[9::10].astype(float) - raw["o"]),
        pre=rms(diff[50:100]),
        late=rms(diff[150:]),
        at50=rms(diff[150]),
        auc=auc,
        rate=len(pos) / len(prob),
        f1=2 * tp / (len(pos) + np.sum(prob >= 0.5)),
        rec=np.median(at),
    )
    c = np.full((200, 3), np.nan)
    c[:, 0] = np.sqrt(mse.mean(1))
    if k in ("Frozen", "Fast", "Hop1"):
        z = raw["z"].astype(float)
        assert z.shape == (201, 64, n, 8) and abs(z).max() <= 10 and not z[0].any()
        step = np.diff(z, axis=0)
        assert abs(step).max() <= 0.200001
        norm = np.sqrt((z * z).sum(3))
        wall = z * z == 100
        c[:, 1] = norm[:-1].mean((1, 2))
        c[:, 2] = wall[:-1].mean((1, 2, 3))
        u = np.arange(-100, 101)
        d.update(
            norm=norm.mean(),
            z16=norm[16].mean(),
            z200=norm[200].mean(),
            wall=wall.mean(),
            p99=np.percentile(norm, 99),
            drift=(norm.mean((1, 2)) @ u) / (u @ u),
            dz=np.sqrt((step * step).sum(3)).mean(),
        )
    return d, c, at


def reconstruct(cases):
    vals = {}
    curves = {}
    main = set()
    for g, names in groups.items():
        envs = {}
        for name in names:
            with np.load(f"raw/{name}.npz") as file:
                for a in file.values():
                    assert np.isfinite(a).all()
                n = {"Y": 5, "Limbs": 7}.get(name) or int(
                    name[1:] if name.startswith("C") else name[-1]
                )
                parents = {"Y": [0, 1, 1, 3], "Limbs": [0, 1, 1, 1, 1, 5]}.get(
                    name, list(range(n - 1))
                )
                adj = np.zeros((n, n))
                adj[np.arange(1, n), parents] = 1
                assert np.array_equal(adj, file["adj"])
                assert file["s"].shape == (201, 64, n, 8) and file["a"].shape == (
                    200,
                    64,
                    n,
                )
                assert np.all(file["hit"].sum(1) == 1)
                envs[name] = file["s"][1:]
        for i in seeds:
            for k in ["Fast", "NoZ", "BP", "Hop1", "RLS"] + (
                ["Frozen"] if g in injuries else []
            ):
                recover = []
                for name in names:
                    cases.remove((name, i, k))
                    d, c, r = compute(envs[name], name, i, k)
                    for key, x in d.items():
                        vals[name, k, key, i] = x
                    recover.extend(r)
                    curves[name, k, i] = c
                curves[g, k, i] = sum(curves[name, k, i] for name in names) / len(names)
                for key in d:
                    vals[g, k, key, i] = (
                        np.median(recover)
                        if key == "rec"
                        else sum(vals[name, k, key, i] for name in names) / len(names)
                    )
                if k != "Fast":
                    for key in (
                        ["at50", "late"]
                        if g in injuries
                        else ["one", "ten", "auc", "f1"]
                    ):
                        a = vals[g, "Fast", key, i]
                        b = vals[g, k, key, i]
                        j = (g, k, "gain_" + key)
                        vals[(*j, i)] = a - b if key in ("auc", "f1") else (b - a) / b
                        if (
                            k == "Frozen"
                            or k in ("RLS", "NoZ")
                            and (
                                key == "auc"
                                or key in ("one", "ten")
                                and g in ("Scale", "Topo")
                            )
                        ):
                            main.add(j)
    assert not cases and len(main) == 22
    df = pd.read_csv("results/curves.csv")
    assert len(df) == len(curves) * 200
    for key, part in df.groupby(["suite", "model", "seed"]):
        assert np.array_equal(part.t, np.arange(200))
        close(part[["error", "norm", "wall"]], curves.pop(key))
    assert not curves
    per = pd.read_csv("results/per_seed.csv")
    assert len(per) == len(vals)
    seen = set()
    for r in per.itertuples():
        key = (r.suite, r.model, r.metric, r.seed)
        assert key not in seen and (key[:3] in main) == r.main
        seen.add(key)
        assert abs(vals[key] - r.value) < 1e-10
    summary = {}
    p = {}
    for key in set(a[:3] for a in vals):
        x = np.array([vals[(*key, i)] for i in seeds])
        half = 2.7764451051977987 * np.std(x) / 2
        summary[key] = [
            x.mean(),
            x.std(ddof=1),
            5,
            x.mean() - half,
            x.mean() + half,
            np.nan,
            np.nan,
        ]
        if key in main:
            p[key] = ttest_1samp(x, 0).pvalue
    last = 0
    for j, key in enumerate(sorted(p, key=p.get)):
        last = min(1, max(last, (len(p) - j) * p[key]))
        summary[key][-2:] = p[key], last
    frame = pd.read_csv("results/summary.csv").set_index(["suite", "model", "metric"])
    assert frame.index.is_unique and set(frame.index) == summary.keys()
    for key, row in frame.iterrows():
        assert row.main == (key in main)
        close(
            row[["mean", "std", "size", "lo", "hi", "p", "holm"]].to_numpy(float),
            summary[key],
        )
    return summary


def check_report(s):
    lines = Path("REPORT.md").read_text().splitlines()
    count = 0
    for line in lines:
        if not line.startswith("|") or line.startswith("|---"):
            continue
        fields = line.strip("|").split("|")
        if fields[0] == "suite":
            hdr = fields
            continue
        assert len(hdr) == len(fields)
        g, k = fields[:2]
        for j in range(3 if hdr[2] == "metric" else 2, len(hdr)):
            expect = (
                s[g, k, fields[2]][[0, 3, 4, 5, 6][j - 3]]
                if hdr[2] == "metric"
                else s[g, k, hdr[j]][0]
            )
            assert fields[j] == format(expect, ".7g") or np.isclose(
                float(fields[j]), expect, rtol=5.1e-7, atol=1e-14
            ), (fields, j, expect)
            count += 1
    assert count == 15 * 5 + 40 * 4 + 24 * 4 + 22 * 5 + 14 * 7 + 9 * 2

    def win(g, k, m):
        return s[g, k, "gain_" + m][0] > 0 and s[g, k, "gain_" + m][-1] < 0.05

    ok = [
        all(
            s[g, "RLS", "gain_" + m][0] >= 0.3 and win(g, "NoZ", m)
            for g in ("Scale", "Topo")
            for m in ["ten", "one"]
        ),
        all(
            s[g, "Fast", "auc"][0] >= 0.85
            and win(g, "NoZ", "auc")
            and win(g, "RLS", "auc")
            for g in ("Scale", "Topo", "InDist")
        ),
        all(
            s[g, "Frozen", "gain_at50"][0] >= 0.4 and s[g, "Fast", "rec"][0] <= 50
            for g in injuries
        ),
    ]
    for name, x in zip(["跨形态预测", "反射预警", "创伤自校准"], ok):
        assert name + ("通过" if x else "未通过") in lines[2]
    return count


if __name__ == "__main__":
    assert __debug__
    n = manifest()
    values = reconstruct(audit())
    count = check_report(values)
    print(
        f"PASS | {n} SHA-256 files | 440 deployments | {len(values)} summary rows | {count} report values | frozen pairs, splits, finite values, grad counters"
    )

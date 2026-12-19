"""Independent raw reconstruction and verdicts, plus report regeneration for text integrity."""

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


B1 = Path("../b1_morph_soup_model")
arms = ["Homeo", "Persist"]
oldhash = {l[66:]: l[:64] for l in (B1 / "checksums.sha256").read_text().splitlines()}


def original(path):
    assert sha(B1 / path) == oldhash[path]
    return B1 / path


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
    old = read(original("frozen.json"))
    assert all(
        cfg[key] == old[key]
        for key in ("test", "best", "world", "red", "steps", "H", "seeds")
    )
    h = "4d06bccc516f4f948bd4cb85bd50092a7bae6ed0b08c4b63b5f9de43d85dc81d"
    assert (
        h == sha(original("soup_env.py")) == sha("soup_env.py")
        and h in Path("LOCK.md").read_text()
    )
    for name in cfg["test"]:
        path = f"raw/{name}.npz"
        assert sha(path) == sha(original(path))
    a = read("results/audit.json")
    ev = [json.loads(x) for x in open("raw/events.jsonl")]
    assert ev[0]["lock"] == sha("frozen.json") and ev[0]["tf32"] == [False, False]
    assert all(a[k] == v for k, v in ev[0].items())
    assert ev[-1]["peak"] == a["peak_bytes"] < 2 * 1024**3
    weights = {}
    for i in seeds:
        state = torch.load(
            original(f"raw/{i}_NoZ.pt"), map_location="cpu", weights_only=True
        )
        weights[i, "NoZ"] = hashlib.sha256(
            b"".join(v.numpy().tobytes() for v in state.values())
        ).hexdigest()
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
            assert k in arms and (i, k) not in weights
            assert (
                sum(v.numel() for v in state.values())
                == e["params"]
                == (13961 if k == "Homeo" else 13697)
            )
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
                "" if k in ("BP", "RLS") else weights[i, k.removeprefix("Frozen-")]
            )
            cases.add((s, i, k))
    assert len(train) == len(weights) == 15 and a["train"] == 10 and len(test) == 16
    assert (
        len(cases) == a["cases"] == 480
        and a["bp_backward"] == 16000
        and a["frozen_pairs"] == 80
    )
    assert a["leaks"] == a["forbidden"] == a["nonfinite"] == 0
    assert a["min_height"] == min(heights) and a["max_lift"] == max(lift)
    return cases


@torch.no_grad()
def replay(env, i, k, raw):
    """Check each aligned update from the recorded pre-state and contemporaneous residual on CPU."""
    with np.load(f"raw/{env}.npz") as f:
        obs = torch.from_numpy(f["s"])
        action = torch.from_numpy(f["a"])
    w = torch.load(f"raw/{i}_{k}.pt", weights_only=True, map_location="cpu")

    def lin(name, x):
        return torch.nn.functional.linear(x, w[name + ".weight"], w[name + ".bias"])

    z = torch.from_numpy(raw["z"][:-1])
    curr = obs[1:]
    ratio = torch.stack(
        (curr[..., 7].abs() / 0.72, curr[..., 0].abs() / 1.5, curr[..., 6] / 1.1), -1
    )
    reflex = torch.sigmoid(16 * (ratio.amax(-1, keepdim=True) - 1))
    features = torch.cat(
        (
            curr - torch.from_numpy(raw["p"]),
            obs[:-1],
            action[..., None],
            curr,
            reflex,
            z,
        ),
        -1,
    )
    hidden = torch.nn.functional.silu(lin("LocalFastUpdater.0", features))
    u = torch.tanh(lin("LocalFastUpdater.2", hidden))
    if k == "Homeo":
        gate = torch.sigmoid(lin("gate", hidden))
        np.testing.assert_allclose(raw["gamma"], gate.numpy(), atol=3e-6, rtol=3e-6)
        out = z + gate * (4 * u - z)
    else:
        out = torch.clamp(z + 0.2 * u, -10, 10)
    np.testing.assert_allclose(raw["z"][1:], out.numpy(), atol=1e-5, rtol=3e-6)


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
    if k in arms:
        replay(env, i, k, raw)
    if k in ("NoZ", "BP", "RLS"):
        path = f"raw/{env}_{i}_{k}.npz"
        assert sha(path) == sha(original(path))
    if k.startswith("Frozen-"):
        arm = k.split("-")[1]
        with np.load(f"raw/{env}_{i}_{arm}.npz") as a:
            if arm == "Homeo":
                assert a["gamma"][:100].tobytes() == raw["gamma"].tobytes()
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
    c = np.full((200, 6), np.nan)
    c[:, 0] = np.sqrt(mse.mean(1))
    hr = []
    if any(env.startswith(f) for f in injuries):
        with np.load(f"raw/{env}.npz") as file:
            j = file["hit"].argmax(1)
        delta = diff[:, np.arange(64), j]
        hsq = np.sum(delta**2, axis=-1) / 8
        hr = np.where(
            hsq[100:] <= 2.25 * hsq[50:100].mean(0), np.arange(100)[:, None], 100
        ).min(0)
        d.update(
            hit_pre=rms(delta[50:100]),
            hit_at50=rms(delta[150]),
            hit_late=rms(delta[150:]),
            hit_rec=np.median(hr),
        )
        c[:, 3] = hsq.mean(1) ** 0.5
        if k == "Homeo":
            gam = raw["gamma"].astype(float)
            for idx, key, data in [
                (4, "gamma", gam),
                (5, "hit_gamma", gam[:, np.arange(64), j]),
            ]:
                c[:, idx] = np.mean(data, axis=tuple(range(1, data.ndim)))
                d[key + "_pre"] = data[50:100].mean()
                d[key + "_acute"] = data[100:116].mean()
                d[key + "_delta"] = d[key + "_acute"] - d[key + "_pre"]
    if k.removeprefix("Frozen-") in arms:
        z = raw["z"].astype(float)
        assert z.shape == (201, 64, n, 8) and abs(z).max() <= 10 and not z[0].any()
        step = np.diff(z, axis=0)
        d["edge4"] = np.mean(abs(z) == 4)
        if k.endswith("Persist"):
            assert abs(step).max() <= 0.200001
        else:
            assert abs(z).max() <= 4
            gamma = raw["gamma"].astype(float)
            T = 100 if k.startswith("Frozen") else 200
            assert gamma.shape == (T, 64, n, 8) and gamma.min() > 0 and gamma.max() < 1
            assert np.all(abs(step[:T] + gamma * z[:T]) <= 4 * gamma + 1e-6)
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
    return d, c, at, hr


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
            for k in (
                arms
                + ["NoZ", "BP", "RLS"]
                + (["Frozen-Homeo", "Frozen-Persist"] if g in injuries else [])
            ):
                recover = []
                hrec = []
                for name in names:
                    cases.remove((name, i, k))
                    d, c, r, hr = compute(envs[name], name, i, k)
                    for key, x in d.items():
                        vals[name, k, key, i] = x
                    recover.extend(r)
                    hrec.extend(hr)
                    curves[name, k, i] = c
                curves[g, k, i] = sum(curves[name, k, i] for name in names) / len(names)
                for key in d:
                    vals[g, k, key, i] = (
                        np.median(hrec)
                        if key == "hit_rec"
                        else np.median(recover)
                        if key == "rec"
                        else sum(vals[name, k, key, i] for name in names) / len(names)
                    )
            for k in (
                arms
                + ["NoZ", "BP", "RLS"]
                + (["Frozen-Homeo", "Frozen-Persist"] if g in injuries else [])
            ):
                for arm in arms:
                    if k == arm:
                        continue
                    for key in (
                        ["at50", "late"]
                        if g in injuries
                        else ["one", "ten", "auc", "f1"]
                    ):
                        a = vals[g, arm, key, i]
                        b = vals[g, k, key, i]
                        j = (g, arm + "/" + k, "gain_" + key)
                        vals[(*j, i)] = a - b if key in ("auc", "f1") else (b - a) / b
                        if (
                            k == "Frozen-" + arm
                            or k in ("RLS", "NoZ")
                            and (
                                key == "auc"
                                or key in ("one", "ten")
                                and g in ("Scale", "Topo")
                            )
                        ):
                            main.add(j)
    assert not cases and len(main) == 44
    df = pd.read_csv("results/curves.csv")
    assert len(df) == len(curves) * 200
    for key, part in df.groupby(["suite", "model", "seed"]):
        assert np.array_equal(part.t, np.arange(200))
        close(
            part[["error", "norm", "wall", "hit_error", "gamma", "hit_gamma"]],
            curves.pop(key),
        )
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
    for arm in arms:
        last = 0
        family = [key for key in p if key[1].startswith(arm + "/")]
        assert len(family) == 22
        for j, key in enumerate(sorted(family, key=p.get)):
            last = min(1, max(last, (22 - j) * p[key]))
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
    import sys

    sys.path.insert(0, str(Path.cwd()))
    from report import render

    text = Path("REPORT.md").read_text()
    assert text == render()

    def beat(g, k, m):
        row = s[g, "Homeo/" + k, "gain_" + m]
        return row[0] > 0 and row[-1] < 0.05

    ok1 = all(
        beat(g, "NoZ", m) and s[g, "Homeo/RLS", "gain_" + m][0] >= 0.30
        for g in ("Scale", "Topo")
        for m in ("one", "ten")
    )
    ok2 = all(
        s[g, "Homeo", "auc"][0] >= 0.85
        and all(beat(g, k, "auc") for k in ("RLS", "NoZ"))
        for g in ("InDist", "Scale", "Topo")
    )
    df = pd.read_csv("results/per_seed.csv")
    rec = (
        df[(df.model == "Homeo") & (df.metric == "rec")].groupby("suite").value.median()
    )
    ok3 = all(
        s[g, "Homeo/Frozen-Homeo", "gain_at50"][0] >= 0.4 and rec[g] <= 50
        for g in injuries
    )
    ok4 = all(
        s[g, "Homeo", "last16"][0] <= s[g, "Homeo", "first16"][0]
        for g in ("InDist", "Scale", "Topo")
    )
    for label, ok in zip(
        ["跨形态预测", "反射预警", "创伤自校准", "稳态", "主候选总体"],
        [ok1, ok2, ok3, ok4, ok1 and ok2 and ok3 and ok4],
    ):
        assert label + ("通过" if ok else "未通过") in text.splitlines()[2]
    tables = [r.strip("|").split("|") for r in text.splitlines() if r.startswith("|")]
    numeric = [r for r in tables if r[2].startswith("gain_")]
    assert len(numeric) == 44
    for g, k, m, *data in numeric:
        np.testing.assert_allclose(
            list(map(float, data)),
            np.asarray(s[g, k, m])[[0, 3, 4, 5, 6]],
            rtol=6e-6,
            atol=1e-12,
        )
    wide = df.pivot(
        index=["suite", "model", "seed"], columns="metric", values="value"
    ).sort_index()
    sections = [
        b.splitlines()[2:] for b in text.split(chr(10) * 2) if b.startswith("|")
    ]
    assert list(map(len, sections)) == [15, 3, 16, 16, 8, 14, 4, 44]
    for ix, block in enumerate(sections[:-1]):
        for line in block:
            g, k, *cells = line.strip("|").split("|")

            def means(metrics):
                return [s[g, k, m][0] for m in metrics.split()]

            if ix == 0:
                expected = means("one ten auc f1")
            if ix == 1:
                cells = [k] + cells[:-2]
                expected = [
                    s[g, "Homeo/" + ref, "gain_" + m][0]
                    for ref in ("RLS", "NoZ")
                    for m in ("one", "ten")
                ] + [s[g, "Homeo/NoZ", "gain_auc"][0]]
            if ix in (2, 3):
                prefix = "hit_" if ix == 3 else ""
                expected = [s[g, k, prefix + m][0] for m in ("pre", "at50", "late")] + [
                    wide.loc[(g, k), prefix + "rec"].median()
                ]
            if ix == 4:
                expected = [
                    1 - (wide.loc[(g, k), m] / wide.loc[(g, "Frozen-" + k), m]).mean()
                    for m in ("at50", "late", "hit_at50", "hit_late")
                ]
            if ix == 5:
                expected = means("first16 last16 z16 z200 drift wall")
            if ix == 6:
                cells = [k] + cells
                k = "Homeo"
                expected = means(
                    "gamma_pre gamma_acute gamma_delta hit_gamma_pre hit_gamma_acute hit_gamma_delta"
                ) + [(wide.loc[(g, k), "hit_gamma_delta"] > 0).sum()]
            np.testing.assert_allclose(
                list(map(float, cells)), expected, rtol=6e-6, atol=1e-12
            )
    from PIL import Image

    with Image.open("figures/b1b_homeostatic_fastz.png") as im:
        assert im.size == (2880, 2240)
        im.verify()


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    n = manifest()
    check_report(reconstruct(audit()))
    print(
        f"PASS | {n} SHA-256 | 16 B1 worlds | 240 baseline matches | 480 cases | 40+40 frozen pairs | CSV, audit, report, figure"
    )

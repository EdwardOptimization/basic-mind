import json, hashlib, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import analysis as a
import train_eval as tr

assert __debug__
cfg = a.cfg


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def same(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    assert np.array_equal(x.view("u4"), y.view("u4"))


def check(pair):
    name, seed = pair
    path = Path("raw") / f"{name}.npz"
    assert sha(path) == sha(tr.B / path)
    fault = name in sum([a.groups[g] for g in a.faults], [])
    with np.load(path) as z:
        s = z["s"]
        assert all(np.isfinite(z[k]).all() for k in z)
    for k in ["Mod", "Logit"] + (["Frozen"] if fault else []):
        tag = f"{name}_{seed}_{k}"
        p = Path("raw") / (tag + ".npz")
        assert hashes[str(p)] == events[tag]["sha"]
        assert events[tag]["weights"] == weights[seed]
        with np.load(p) as pred:
            out = dict(pred)
        assert all(x.dtype == np.float32 and np.isfinite(x).all() for x in out.values())
        assert np.all((out["r"] >= 0) & (out["r"] <= 1))
        assert out["w"].shape == s.shape[:-1] + (18, 9)
        assert not out["w"][0].any()
        if k == "Mod":
            mod = out
            err = np.linalg.norm(s[1:] - out["p"], axis=-1)
            baseline = out["h"][:-1].copy()
            baseline[0] = err[0]
            _, tau, alpha = cfg["best"]
            ratio = err / (baseline + 0.05)
            np.testing.assert_allclose(
                out["m"], 1 / (1 + np.exp(-4 * (ratio - tau))), atol=2e-6
            )
            np.testing.assert_allclose(
                out["h"][1:], baseline + alpha * (err - baseline), atol=2e-6
            )
        if k == "Frozen":
            for key, n in zip("promwh", [100, 100, 10, 100, 101, 101]):
                same(out[key][:n], mod[key][:n])
            for key in "wh":
                x = out[key][100:]
                same(x, np.broadcast_to(x[:1], x.shape))
    return int(fault)


def files():
    return sorted(
        str(p)
        for p in Path(".").rglob("*")
        if p.is_file()
        and p.name != "checksums.sha256"
        and not any(j.startswith(".") or j == "__pycache__" for j in p.parts)
    )


if __name__ == "__main__":
    build = "--seal" in sys.argv
    assert (
        cfg["test"] == tr.base["test"]
        and len(cfg["test"]) == 16
        and cfg["seeds"] == tr.base["seeds"] == list(range(31, 36))
    )
    assert list(tr.best()) == cfg["best"]
    assert all(sha(p) == h for p, h in cfg["sha"].items())
    assert tr.sources().items() <= cfg["sha"].items()
    logs = list(map(json.loads, open("raw/events.jsonl")))
    assert logs[0]["lock"] == sha("frozen.json")
    events = {x["tag"]: x for x in logs[1:-1]}
    assert len(events) == len(logs) - 2 == 200
    weights = {i: tr.signature(tr.load(tr.B / f"raw/{i}_NoZ.pt")) for i in a.seeds}
    dev = list(map(json.loads, open("dev.jsonl")))
    for row in dev + list(events.values()):
        assert row["finite"] and row["calls"] == {
            "Tensor.backward": 0,
            "torch.autograd.backward": 0,
            "torch.autograd.grad": 0,
        }
    for i in [1, 2]:
        assert {r["weights"] for r in dev if r["seed"] == i} == {
            tr.signature(tr.load(tr.C / f"raw/dev{i}.pt"))
        }
    with ThreadPoolExecutor(4) as pool:
        names = files()
        hashes = dict(zip(names, pool.map(sha, names)))
        if not build:
            assert hashes == {p: h for h, p in map(str.split, open("checksums.sha256"))}
        count = sum(pool.map(check, [(n, i) for n in cfg["test"] for i in a.seeds]))
    assert count == 40
    for key, table in a.run().items():
        actual = pd.read_csv("results/" + key + ".csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(
            actual, table.reset_index(drop=True), check_exact=True
        )
    audit = dict(
        **logs[0],
        **logs[-1],
        frozen=count,
        formal=len(events),
        dev=len(dev),
        forbidden_calls=0,
        nonfinite=0,
        weights=weights,
        suites=16,
        tf32=False,
        deterministic=True,
        precision="FP32",
        source_hashes=tr.sources(),
    )
    path = Path("results/audit.json")
    if build:
        path.write_text(json.dumps(audit, indent=2))
        hashes[str(path)] = sha(path)
        Path("checksums.sha256").write_text(
            "".join(f"{hashes[p]}  {p}\n" for p in files())
        )
    else:
        assert json.loads(path.read_text()) == json.loads(json.dumps(audit))
    print(
        "PASS metrics, B1/B1c SHA-256, 16 streams, 5 priors, 32 dev + 200 formal, backward=0, nonfinite=0, frozen=40, files",
        len(hashes),
    )

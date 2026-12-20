from audit_runs import *
from scipy import stats, special
import pandas as pd, ast


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


def stats_check():
    df = pd.read_csv("results/per_seed.csv").set_index(["seed", "body", "arm"])
    assert len(df) == 120 and df.index.is_unique
    for s, b, k, _ in jobs:
        z = np.load(f"raw/{s}_{b}_{k}.npz")
        tr = z["tr"]
        e = np.sqrt(
            (((z["g"] - tr[:, :3]) / ([0.18, 0.18, 0.065] if b else 1)) ** 2).sum(1)
        )
        row = df.loc[s, B[b], A[k]]
        bad = ~np.isfinite(tr)
        count = np.flatnonzero(bad.any(1))[0] if bad.any() else 18000
        assert row.nonfinite == bad.sum() and row.valid_ticks == count
        for j, h in enumerate([9000, 11000, 15000, 18000], 1):
            assert row[f"valid_S{j}"] == int(count >= h)
        chunks = np.split(e, [9000, 11000, 15000])
        close(
            [row.noise, row.return20, row.last20],
            [
                chunks[1].mean() - chunks[0][-2000:].mean(),
                chunks[-1][:1000].mean(),
                chunks[-1][-1000:].mean(),
            ],
        )
        close(
            [row.max_mm, row.p99_ms, row.worker_peak_kib],
            [1000 * max(tr[:, 4]), np.quantile(tr[:, 5], 0.99) * 1e-6, z["rss"].item()],
        )
        for i, part in enumerate(chunks):
            close(row[f"S{i + 1}"], part.mean())
            if b:
                close(
                    row[f"U{i + 1}"],
                    (np.split(tr[:, 3], [9000, 11000, 15000])[i] > 0.5).mean(),
                )
            else:
                close(row[f"hit{i + 1}"], (part < 0.08).mean())
    averages = df.groupby(level=[1, 2]).mean()
    summary = pd.read_csv("results/summary.csv", index_col=[0, 1])
    pd.testing.assert_frame_equal(averages, summary, check_dtype=False)
    perf = json.load(open("results/latency_memory.json"))
    close(perf["worst_run_p99_ms"], df.p99_ms.max())
    assert (
        perf["cuda_reserved_bytes"] == 0
        and perf["peak_worker_kib"] == df.worker_peak_kib.max()
    )
    out = pd.read_csv("results/contrasts.csv")
    tests = json.load(open("frozen.json"))["tests"]
    assert len(out) == len(tests) == 20
    ps = []
    for i, (c, b, m, a, r) in enumerate(tests):
        row = out.iloc[i]
        assert row.tolist()[:5] == [c, b, m, a, r]
        d = np.array(
            [df.loc[(s, b, r), m] - df.loc[(s, b, a), m] for s in range(101, 111)]
        )
        mu = d.mean()
        se = np.sqrt(sum((d - mu) ** 2) / 90)
        p = 2 * special.stdtr(9, -abs(mu / se))
        assert len(set(abs(d))) == 10 and all(d)
        pw = stats.wilcoxon(d, method="exact").pvalue
        close(
            [row.effect, row.lo, row.hi, row.p_t, row.p_w],
            [mu, mu - 2.2621571628540993 * se, mu + 2.2621571628540993 * se, p, pw],
        )
        ps.append([p, pw, max(p, pw)])
    for col, values in zip(["holm_t", "holm_w", "holm"], np.array(ps).T):
        adjusted = [
            min(1, max(v * sum(values >= v) for v in values if v <= x)) for x in values
        ]
        close(out[col], adjusted)
    assert ((out.valid & out.effect.gt(0) & out.holm.le(0.05)) == out.win).all()
    decisions = out.groupby("criterion").win.all().to_dict()
    if not out.valid.all():
        decisions["C1"] = "INVALID"
    up = averages.loc[B[1], "U1"]
    decisions["C0"] = bool(decisions["C0"] and up[A[2]] >= 0.8)
    decisions["C2"] = bool(
        decisions["C2"]
        and up[A[0]] >= max(0.8, up[A[2]], up[A[3]])
        and df.p99_ms.max() < 1
    )
    return decisions


def basic():
    assert __debug__ and mj.__version__ == "4.0.0"
    assert (
        sha("frozen.json")
        == "cded1b04b3b32ff9dfead73cfde0bf0cc80ab66a3a429287177ce99d53c4f1ac"
    )
    locked()
    assert HASH == json.load(open("frozen.json"))["dna"]
    for file in ["envs_3d.py", "run_g3a.py", "learners.py"]:
        source = open(file).read()
        assert not any(
            isinstance(o, ast.Attribute) and o.attr == "qfrc_actuator"
            for o in ast.walk(ast.parse(source))
        )
        if file != "learners.py":
            assert ".backward(" not in source
    g = t.tensor([-1.0, 0.0, 1.0])
    z = t.zeros_like(g)
    m = z.clone()
    v = z.clone()
    c = z + 0.25
    for _ in range(10):
        ecm(z, g, m, v, c, 0.003)
    assert z[0] > 0 and z[1] == 0 and z[2] < 0 and z @ g < 0
    return stats_check()


def check_manifest():
    for line in open("checksums.sha256"):
        h, f = line.rstrip().split("  ", 1)
        assert sha(f) == h, f


if __name__ == "__main__":
    check_manifest()
    decisions = basic()
    print(decisions, flush=True)
    result = evidence()
    invalid = pd.read_csv("results/per_seed.csv").query("nonfinite>0")
    count = int(invalid.nonfinite.sum())
    result.update(
        audit="FAIL" if count else "PASS",
        science=decisions,
        clean_dev=True,
        ecm_direction=True,
        mujoco_backward=0,
        nonfinite_trace_values=count,
        invalid_runs=len(invalid),
        initial_depth_mm=0,
        hashes=HASH,
        global_tests=20,
        formal=120,
    )
    check_manifest()
    path = pathlib.Path("results/audit.json")
    if path.exists():
        assert json.loads(path.read_text()) == result
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if count:
        sys.exit("FAIL: nonfinite actions in formal data")

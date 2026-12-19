"""Recompute from commands. Exit 2 on a physical limit violation after integrity checks."""

from audit import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analysis import groups, group, pairs, records
import pandas as pd
from scipy.stats import ttest_rel
from report import make


def paths():
    for p in sorted(Path(".").rglob("*")):
        if (
            p.is_file()
            and p.name != "checksums.sha256"
            and not any(
                z.startswith(".") or z.startswith("torchinductor") or z == "__pycache__"
                for z in p.parts
            )
        ):
            yield p


def manifest():
    return "".join(f"{sha(p)}  {p}\n" for p in paths())


def stats():
    scores, claims = records()
    for tab, key in [(scores, "per_seed"), (claims, "claiming")]:
        pd.testing.assert_frame_equal(
            tab,
            pd.read_csv("results/" + key + ".csv"),
            check_dtype=False,
            rtol=1e-6,
            atol=1e-8,
        )
    for r in pd.read_csv("results/summary.csv").itertuples():
        y = scores[
            scores.morph.isin(groups.get(r.morph, [r.morph])) & (scores.arm == r.arm)
        ]
        for key in scores.columns[3:]:
            np.testing.assert_allclose(
                y[key].mean(skipna=False), getattr(r, key), rtol=1e-5, atol=1e-7
            )
    vals = {}
    for s in range(31, 36):
        for m in names:
            d = np.load(f"raw/{s}_{m}.npz")
            X = d["X"]
            tr = d["trace"]
            for j, l in enumerate(d["labels"]):
                for k, i in [("late", 350), ("tail", 550)]:
                    vals[s, m, l, k] = (
                        (X[-1, j].sum() - X[i, j].sum()) * 50 / (12 * (700 - i))
                    )
                if len(l) > 1:
                    vals[s, m, l, "red"] = np.mean(
                        [
                            tr[550:, j, b, h, 1].astype(float).mean()
                            for b, h in enumerate(d["hit"])
                        ]
                    )

    def col(m, a, k):
        return [
            np.mean([vals[s, v, a, k] for v in groups.get(m, [m])])
            for s in range(31, 36)
        ]

    df = pd.read_csv("results/contrasts.csv")
    assert len(df) == 36 and list(
        df.iloc[:, :4].itertuples(index=False, name=None)
    ) == list(pairs())
    raw = []
    for r in df.itertuples():
        a = col(r.morph, r.arm, r.metric)
        b = col(r.morph, r.control, r.metric)
        if any(
            event["arm"] in (r.arm, r.control)
            for s in range(31, 36)
            for m in groups.get(r.morph, [r.morph])
            for event in failures(s, m)
        ):
            assert (
                np.isnan([r.delta, r.lo, r.hi, r.p, r.t, r.holm]).all()
                and not r.pass_test
            )
            raw.append(float("nan"))
            continue
        t = ttest_rel(a, b)
        ci = t.confidence_interval(0.95)
        np.testing.assert_allclose(
            [np.mean(np.subtract(a, b)), ci.low, ci.high, t.statistic, t.pvalue],
            [r.delta, r.lo, r.hi, r.t, r.p],
            rtol=2e-5,
            atol=1e-7,
        )
        raw.append(t.pvalue)
    for i, p in enumerate(raw):
        if np.isnan(p):
            continue
        adj = min(
            1,
            max(
                (36 - rank) * v
                for rank, v in enumerate(sorted(np.nan_to_num(raw, nan=1)))
                if v <= p
            ),
        )
        assert np.isclose(df.holm.iloc[i], adj, rtol=2e-5, atol=1e-8)
        r = df.iloc[i]
        assert r.pass_test == (
            (adj < 0.05) and (r.delta < 0 if r.metric == "red" else r.delta > 0)
        )
    assert Path("REPORT.md").read_text() == make()


def verify():
    assert __debug__
    for k, v in json.load(open("frozen.json")).items():
        assert sha(k) == v, k
    for s in range(31, 36):
        checked(f"raw/{s}_SymNorm3D.pt")
    assert json.load(open("physics_check.json")) == check()
    assert manifest() == Path("checksums.sha256").read_text()
    print("PASS SHA-256, frozen inputs, 5 M1 weights, open loop error = 0", flush=True)
    stats()
    print(
        "PASS raw endpoints, 36 contrast slots including missing endpoints, CI, Holm, report",
        flush=True,
    )
    result = audit()
    assert result == json.load(open("results/audit.json"))
    print(
        "PASS 300 bodies, initial depth = 0, command replay, isolation, balanced probes, pre-flip identity, frozen state, backward=grad=nonfinite=0"
    )
    print("Maximum sampled penetration %.9f mm" % result["depth_mm"])
    if not result["depth_pass"]:
        print("FAIL physical gate: maximum must be < 26 mm")
        raise SystemExit(2)
    print("PASS physical gate")


if __name__ == "__main__":
    verify()

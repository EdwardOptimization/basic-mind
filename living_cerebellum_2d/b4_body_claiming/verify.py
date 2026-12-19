from audit import audit
from report import *
from scipy.stats import ttest_rel
import hashlib


def manifest():
    return "".join(
        f"{sha(p)}  {p}\n"
        for p in sorted(Path(".").rglob("*"))
        if p.is_file() and p.name != "checksums.sha256"
    )


def verify():
    assert __debug__
    assert manifest() == Path("checksums.sha256").read_text()
    assert len(list(Path("raw").glob("*.npz"))) == 85
    evidence = audit()
    assert evidence["open_loop_max_error"] == 0.0 and len(evidence["weights"]) == 5
    assert evidence == json.load(open("results/audit.json"))
    tables = compute()
    for key, val in tables.items():
        stored = pd.read_csv(f"results/{key}.csv")
        if key == "contrasts":
            val = val.copy()
            val["family"] = val.family.astype(str)
        pd.testing.assert_frame_equal(
            val.reset_index(drop=True), stored, rtol=1e-12, atol=1e-12
        )
    # Independently pool bodies, times and sizes from the raw arrays
    per = tables["per_seed"]
    for row in per.itertuples():
        values = []
        for n in panels[row.task]:
            if group(row.task, n) != row.suite:
                continue
            with raw(row.seed, row.task, n) as x:
                j = arms(row.task).index(row.arm)
                length = {"Crawl": 300, "PolarityFlip": 180}.get(row.task, 240)
                values.append(x["data"][-length:, j].mean((0, 1), dtype=np.float64))
        np.testing.assert_allclose(
            np.mean(values, 0), [getattr(row, k) for k in metrics], atol=1e-10
        )
    tests = tables["contrasts"]
    assert len(tests) == 48
    last = 0.0
    for j, r in enumerate(tests.itertuples()):
        df = per[(per.task == r.task) & (per.suite == r.suite)]
        x = df[df.arm == r.arm][r.metric].values
        y = df[df.arm == r.ref][r.metric].values if r.ref != "zero" else np.zeros(5)
        if r.metric in ("red", "mse"):
            x, y = y, x
        stat = ttest_rel(x, y)
        ci = stat.confidence_interval()
        last = max(last, min(1.0, stat.pvalue * (len(tests) - j)))
        np.testing.assert_allclose(
            [r.gain, r.lo, r.hi, r.p, r.holm],
            [(x - y).mean(), *ci, stat.pvalue, last],
            atol=1e-10,
        )
        assert r.win == (last < 0.05 and ci.low > 0)
    assert Path("REPORT.md").read_text() == render(tables, evidence)
    assert manifest() == Path("checksums.sha256").read_text()
    print("PASS", evidence)


if __name__ == "__main__":
    verify()

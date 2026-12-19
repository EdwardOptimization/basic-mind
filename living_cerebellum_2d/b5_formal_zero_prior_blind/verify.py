from audit import audit, sha, t as torch
from analysis import *
from scipy.stats import ttest_1samp
from report import render
from plot import draw
from io import BytesIO


def inventory():
    return "".join(
        f"{sha(p)}  {p}\n"
        for p in sorted(Path(".").rglob("*"))
        if p.is_file() and p.name != "checksums.sha256" and ".mpl" not in p.parts
    )


def independent(out):
    labels = "Oracle-ZeroPrior KinCausal-ZeroPrior Causal-EndRoot-ZeroPrior Causal-B4Root-ZeroPrior NoGraph-ZeroA-ZeroPrior B3c-Additive-ZeroPrior FixedStanding".split()
    assert cfg["arms"] == dict(
        A=labels, B=labels[:3] + ["Frozen-" + x for x in labels[:3]]
    )
    suites = dict(InDist=[3, 4], Scale=[6, 8, 10], Topo=[5, 7], Flip=[4, 6])
    tests = {}
    close = lambda x, y: np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)
    per = out["per_seed"].set_index(["suite", "arm", "seed"])
    by = out["by_size"].set_index(["part", "n", "arm"])
    summary = out["summary"].set_index(["suite", "arm"])
    for s, ns in suites.items():
        part = "B" if s == "Flip" else "A"
        batch = np.array(
            [
                [np.load(f"raw/{seed}_{part}_{n}.npz")["data"][..., 0] for n in ns]
                for seed in range(31, 36)
            ],
            float,
        )
        speed = batch[:, :, 420 if part == "B" else 300 :].mean(4).mean(2)
        distance = batch.mean(4).sum(2) * 0.02
        for j, name in enumerate(cfg["arms"][part]):
            for col, arr in [("speed", speed), ("net", distance)]:
                vals = arr[:, :, j].mean(1)
                close(vals, [per.loc[s, name, k][col] for k in range(31, 36)])
                close(arr[:, :, j].mean(0), [by.loc[part, n, name][col] for n in ns])
                close(vals.mean(), summary.loc[s, name][col])
                close(
                    ttest_1samp(vals, 0).confidence_interval(),
                    summary.loc[s, name][[col + "_lo", col + "_hi"]].to_numpy(float),
                )
        if s == "Topo":
            continue
        for j in [1, 2] if s == "Flip" else range(3):
            for k in [j + 3] if s == "Flip" else [-1, 6, 4 if j == 2 else 5]:
                delta = (speed[:, :, j] - (0 if k == -1 else speed[:, :, k])).mean(1)
                test = ttest_1samp(delta, 0)
                key = (
                    s,
                    cfg["arms"][part][j],
                    "zero" if k == -1 else cfg["arms"][part][k],
                )
                tests[key] = (delta.mean(), *test.confidence_interval(), test.pvalue)
    c = out["contrasts"].set_index(["suite", "arm", "ref"])
    assert set(c.index) == set(tests) and len(c) == 20
    for key, vals in tests.items():
        row = c.loc[key]
        holm = min(
            1,
            max(
                x[-1] * sum(y[-1] >= x[-1] for y in tests.values())
                for x in tests.values()
                if x[-1] <= vals[-1]
            ),
        )
        close([*vals, holm], row[["diff", "lo", "hi", "p", "holm"]].to_numpy(float))
        assert row.passed == (vals[0] > 0 and holm < 0.05)
        assert row.criterion == (
            3 if key[0] == "Flip" else 2 if key[1] == labels[2] else 1
        )


@torch.no_grad()
def verify():
    assert __debug__
    assert inventory() == Path("checksums.sha256").read_text()
    checks = audit()
    assert checks == json.loads(Path("results/audit.json").read_text())
    out = tables()
    for k, v in out.items():
        assert v.to_csv(index=False) == Path(f"results/{k}.csv").read_text()
        assert np.isfinite(v.select_dtypes("number")).all().all()
    independent(out)
    assert render(out, checks) == Path("REPORT.md").read_text()
    stream = BytesIO()
    draw(out, stream)
    assert (
        stream.getvalue() == Path("figures/b5_formal_zero_prior_blind.png").read_bytes()
    )
    print(
        "PASS | 45 batches | 20 paired tests | global Holm | audit, tables, report, plot, checksums"
    )


if __name__ == "__main__":
    verify()

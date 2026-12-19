import os
from pathlib import Path

os.environ["TMPDIR"] = str(Path(".tmp").resolve())
os.environ["CUDA_CACHE_DISABLE"] = "1"
from audit import audit, sha
from analysis import *
from report import render
from scipy.stats import t as student
from PIL import Image


def hashes():
    return "".join(
        f"{sha(p)}  {p}\n"
        for p in sorted(Path(".").rglob("*"))
        if p.is_file() and p.name != "checksums.sha256" and ".tmp" not in p.parts
    )


def independent():
    tables = {
        k: pd.read_csv(out / (k + ".csv"), float_precision="round_trip")
        for k in ["summary", "per_seed", "by_size", "curves", "contrasts"]
    }
    for k, v in frames().items():
        pd.testing.assert_frame_equal(v, tables[k], check_exact=True)
    # Rebuild endpoints directly from body records, and contrast distributions by seed.
    by = {}
    for p in Path("raw").glob("*.npz"):
        seed, s, n = p.stem.split("_")
        with np.load(p) as z:
            start = 420 if s in ("JointLock", "PolarityFlip") else 300
            a = z["data"][start:, :, :, :2].mean(axis=(0, 2), dtype=np.float64) * [
                50,
                1,
            ]
            for arm, row in zip(z["arms"], a):
                by.setdefault((s, arm, int(seed)), []).append(row)
    per = {k: np.mean(v, axis=0) for k, v in by.items()}
    for r in tables["per_seed"].itertuples():
        np.testing.assert_allclose(
            [r.vx, r.red], per[r.suite, r.arm, r.seed], atol=1e-13
        )
    c = tables["contrasts"]
    expected = (
        {
            (s, D, a, "red" if a == P else "vx")
            for s in ["Scale", "Topo"]
            for a in ["zero", G, B, P]
        }
        | {("PolarityFlip", D, a, "vx") for a in [N, F]}
        | {(s, Z, a, "vx") for s in ["InDist", "Scale"] for a in ["zero", Q, S]}
    )
    assert (
        len(c) == 16
        and set(c.iloc[:, :4].itertuples(index=False, name=None)) == expected
    )
    ps = []
    for r in c.itertuples():

        def vals(arm):
            return np.array([per[r.suite, arm, i] for i in range(31, 36)])

        x = vals(r.arm)
        y = vals(r.ref) if r.ref != "zero" else x * 0
        diff = x[:, 0] - y[:, 0] if r.metric == "vx" else 0.6 * y[:, 1] - x[:, 1]
        mid = diff.mean()
        se = np.sqrt(((diff - mid) ** 2).sum() / 20)
        w = student.isf(0.025, 4) * se
        p = 2 * student.sf(abs(mid) / se, 4)
        ps.append(p)
        np.testing.assert_allclose(
            [r.delta, r.lo, r.hi, r.p], [mid, mid - w, mid + w, p], atol=1e-12
        )
    for i, r in enumerate(c.itertuples()):
        h = min(1, max((16 - j) * p for j, p in enumerate(sorted(ps)) if p <= ps[i]))
        assert abs(h - r.holm) < 1e-10 and r.passed == (h < 0.05 and r.delta > 0)
    dev = json.load(open("dev.json"))
    assert not any(dev["calls"].values()) and np.isfinite(dev["rows"]).all()
    best = np.argmax(np.array(dev["rows"])[:, 0].reshape(16, 4).mean(0))
    assert dev["grid"][best] == json.load(open("frozen.json"))["chosen"]
    assert Path("REPORT.md").read_text() == render()
    with Image.open("figures/b3c_decentralized_l1.png") as fig:
        assert fig.size == (2880, 2880)
        fig.verify()


if __name__ == "__main__":
    assert Path("checksums.sha256").read_text() == hashes()
    evidence = audit()
    from test_local import check_local

    check_local(json.load(open("frozen.json"))["chosen"])
    assert evidence == json.load(open(out / "audit.json")) and not any(
        evidence["b3b_max_abs"].values()
    )
    independent()
    print(
        "PASS | 55 batches | 20 frozen pairs | 16 contrasts | B1 and B3b exact | report and SHA-256"
    )

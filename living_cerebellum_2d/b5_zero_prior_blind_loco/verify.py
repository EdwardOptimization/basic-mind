from audit import audit
from report import *
from scipy.stats import sem


def verify():
    assert not Path("frozen.json").exists() and not list(Path("raw").iterdir())
    manifest = Path("checksums.sha256")
    hashes = {line[66:]: line[:64] for line in manifest.read_text().splitlines()}
    assert hashes == {
        str(p): sha(p) for p in Path(".").rglob("*") if p.is_file() and p != manifest
    }
    checks = audit()
    assert checks == json.loads(Path("results/audit.json").read_text())
    out = tables()
    for k, v in out.items():
        assert v.to_csv(index=False)==Path(f"results/{k}.csv").read_text()
    assert render(out, checks) == Path("REPORT.md").read_text()
    raw = []
    for s in [1, 2]:
        for n in [3, 4]:
            f = np.load(f"dev/{s}_{n}.npz")
            x = f["data"][:, :, :, 0].astype(float).reshape(12, 50, 18, 24)
            late = x[6:].sum((0, 1)) / 300
            raw.append(late.mean(-1))
            df = out["detail"].query("seed==@s and n==@n")
            np.testing.assert_allclose(df.speed, late.mean(-1))
            np.testing.assert_allclose(
                df.lower, late.mean(-1) - sem(late, axis=1) * 2.06865761041904
            )
            np.testing.assert_allclose(df.net, x.sum((0, 1, 3)) / 1200)
    end = np.array(raw)[:, 1::2]
    assert end.mean(0).max() < 20 and end[::2].mean(0).max() < 20
    print("DEV AUDIT PASS | DEV GATE FAILED | FORMAL NOT RUN")


if __name__ == "__main__":
    verify()

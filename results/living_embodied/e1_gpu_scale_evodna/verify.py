"""Exit 2 for a valid stopped experiment, 1 for artifact or reproducibility failure."""

import sys, os, hashlib, re, csv, json
from pathlib import Path
from isolate import guard

guard()
from audit_data import compute, rows, sha, fields
from lineage import check_lineage
from sim import np, run


def sources():
    old = Path("../l1b_living_quadruped/raw/warm.pt")
    assert (
        sha(old) == "d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d"
    )
    for line in (
        Path("raw/pretrain.sha256").read_text()
        + Path("raw/extension.sha256").read_text()
    ).splitlines():
        digest, file = line.split()
        assert sha(file) == digest, file
    core = Path("core.hpp").read_text()
    assert not re.search(
        r"(?i)torque|qfrc|mjData|mjModel|gear|mask|seed|\bcap\b|w_best|if\s*\([^)]*\b(speed|td|v|mean)\b",
        core,
    )
    for f in [
        "evolve.py",
        "policy.py",
        "development.py",
        "sim.py",
        "core.hpp",
        "native.cpp",
        "prepare.py",
        "ablate.py",
        "extend.py",
        "refine.py",
        "screen.py",
        "initial.py",
        "feasibility.py",
    ]:
        code = Path(f).read_text()
        assert not re.search(
            r"healthy_basis|\bsynergy_stream\b|import common|from common|\bGate\b|\b(svd|eigh|backward|autograd|w_best)\b|%\s*35\b|\b60[1-9]\b|\b61[0-6]\b",
            code,
        ), f
    assert "torch.set_grad_enabled(False)" in Path("evolve.py").read_text()
    assert "mjCONE_ELLIPTIC" in Path("native.cpp").read_text()
    for name in ["healthy_basis.npz", "common.py", "synergy_stream.py"]:
        # Test the guard without opening any historical file.
        try:
            sys.audit("open", str(Path("../l1e_lowdim_synergy_stream") / name), "r", 0)
        except PermissionError:
            pass
        else:
            raise AssertionError(name)


def main():
    sources()
    with open("results/evolution.csv") as f:
        merged = list(csv.reader(f))[1:]
    with open("results/primary.csv") as f:
        primary = list(csv.reader(f))[1:]
    with open("results/continuation.csv") as f:
        extra = list(csv.reader(f))[2:]
    assert merged == [r + ["primary"] for r in primary] + [
        r + ["restart"] for r in extra
    ]
    assert len(merged) == 225
    for line in Path("checksums.sha256").read_text().splitlines():
        digest, filename = line.split(None, 1)
        assert sha(filename) == digest, filename
    counts = check_lineage()
    tables, a = compute()
    assert a["symmetry"]["double_check"] < 1e-6
    stored = json.loads(Path("results/audit.json").read_text())
    assert a == stored
    with open("results/dev_summary.csv") as f:
        reader = csv.reader(f)
        assert next(reader) == ["arm", "seed", *fields, "climb"]
        for got, exp in zip(reader, rows(tables), strict=True):
            assert got[0] == exp[0] and int(got[1]) == exp[1]
            np.testing.assert_allclose(np.array(got[2:], float), exp[2:], atol=1e-10)
    dna = np.load("raw/evo_dna.npz")["dna"]
    for gene, file in [
        (dna, "raw/validation_final.npy"),
        (np.load("raw/generations/v000.npz")["dna"], "raw/generations/v000.npz"),
    ]:
        v = run(gene, range(17, 25))[0]
        expected = np.load(file)
        np.testing.assert_array_equal(
            v, expected if file.endswith("npy") else expected["metrics"]
        )
    _, tr = run(dna, range(101, 109), trace=True)
    keep = np.arange(32) != 8
    np.testing.assert_array_equal(
        tr[0][:, :, keep], np.load("raw/EvoDNA.npz")["trace"][:, :, keep]
    )
    print(
        "Lineage, controller, validation, trace, replay and numerical checks PASS",
        counts,
    )
    for k in ["gate1", "gate2"]:
        print(k, "failed:", [n for n, r in a[k].items() if not r["passed"]])
    lock = Path("LOCK.md").read_text()
    assert a["dna_sha256"] in lock
    if not a["passed"]:
        for f in [
            "summary",
            "unseen_rear_summary",
            "unseen_hex12_summary",
            "contrasts",
        ]:
            assert not Path(f"results/{f}.csv").exists()
        assert not Path("raw/warm_hex12.pt").exists()
        print("STOP at development gate")
        return 2
    raise AssertionError("Formal audit required before exit 0")


if __name__ == "__main__":
    sys.exit(main())

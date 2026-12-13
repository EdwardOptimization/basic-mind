"""Create a new sealed roster without running any organisms. Never overwrite an existing run."""

from docket130 import *
import shutil

CORE = "format.h util.h tissue.h mirror.h clockwork.h race.cuh judge.h lab.py worker.py deliver.sh relay.h lockhouse.h relay.cu relay_ref.cc trace130.cc trace130.py receipts.cc receipts.py tape4.py stream4.py terminal130.py docket130.py".split()
TOOLS = """score130.py review130.py certify130.py pairs4.py test_score130.py test_pairs4.py
test_batch130.py test_relay.cc test_tape4.py test_stream4.py test_receipts.py bench_stream4.py
test_microscope.py microscope.html microscope.py balances.py prepare130.py""".split()


def prepare(freeze, case):
    assert sha(freeze / "SHA256SUMS") == D129
    assert sha(case / "HOLDOUT.md") == D127
    assert sha(case / "PHYSICS.md") == "57991970af5444030468a80aeae89d74c45716eb62eee9b421a0f809273308bd"
    for item in CORE[:10]:
        assert sha(SRC / item) == sha(freeze / "src" / item), item
    for item in CORE:
        assert sha(SRC / item) == sha(case / "fixture/src" / item), item
    assert load(case / "fixture/raw.json")["mismatches"] == 0
    assert load(case / "fixture/second.json")["discrepancies"] == 0
    a = np.load(freeze / "checked/programs.npy")
    assert digest(a) == GENE
    assert (freeze / "observer/v4.i8").read_bytes() == a[:, 0].tobytes()
    assert not any((case / n).exists() for n in ("src", "inputs", "request.json", "rtx", "cloud"))
    clone = case / "src"
    clone.mkdir()
    for name in CORE + TOOLS:
        shutil.copy2(SRC / name, clone / name)
    spec = write(case, a)
    assert sha(case / "inputs/programs.npy") == sha(freeze / "checked/programs.npy")
    for p in PANEL:
        read(case, p)
    print("frozen DNA", digest(a))
    print(
        {
            k: sum(u[k] for u in spec["panels"].values())
            for k in ("births", "groups", "worlds", "ticks", "prefix_ticks")
        }
    )


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))

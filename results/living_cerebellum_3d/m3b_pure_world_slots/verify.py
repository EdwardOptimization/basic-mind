"""Run from this directory, python3 -B verify.py."""

from audit import *
from independent import verify_tables
from replay import replay
from concurrent.futures import ProcessPoolExecutor
import subprocess, sys


def physics():
    with ProcessPoolExecutor(max_workers=10) as pool:
        result = list(pool.map(replay, sorted(Path("raw").glob("*.npz"))))
    assert len(result) == 10
    return len(result)


def main():
    full = sys.argv[1:] == []
    if full:
        from report import render
        assert render()==Path("REPORT.md").read_text()
    if full:
        subprocess.run(
            ["sha256sum", "--check", "--quiet", "checksums.sha256"], check=True
        )
    else:
        assert sys.argv[1:] == ["--audit"]
    assert Path("analysis_checked.py").read_text() == Path(
        "analysis.py"
    ).read_text().replace("ii // 180 == h + 1", "ii // 180 == h + 2")
    assert Path("counter_checked.py").read_text() == Path(
        "counter.py"
    ).read_text().replace("np deque int len", "np deque int float len")
    for name in ["contrasts", "slot_growth"]:
        assert digest(f"original_tables/{name}.csv") == digest(f"results/{name}.csv")
    import pandas as pd

    for name in ["summary", "per_seed"]:
        x, y = [
            pd.read_csv(f"{d}/{name}.csv").drop(columns=["hit", "ever", "first"])
            for d in ["original_tables", "results"]
        ]
        assert x.equals(y)
    audit = inspect_raw()
    verify_tables()
    print(
        "PASS frozen hashes, finite traces, prefixes and independent tables", flush=True
    )
    audit["replay_files"] = physics()
    print("PASS physical replay 604800 steps and 3024000 depth samples", flush=True)
    from counter_checked import counter, init, checked, q, t, check, World, mj

    assert check() == audit["physics"]["open_loop"] and q == audit["physics"]["q"]
    with t.no_grad():
        for seed in range(31, 36):
            init(seed)
            assert (
                digest(checked(f"raw/{seed}_SymNorm3D.pt"))
                == json.load(open("frozen.json"))[
                    str(checked(f"raw/{seed}_SymNorm3D.pt"))
                ]
            )
        audit["counter"] = counter()
    print("PASS torque substitution", audit["counter"], flush=True)
    path = Path("results/audit.json")
    if full:
        assert audit == json.load(open(path))

        assert render() == Path("REPORT.md").read_text()
        print("PASS M3b verification | checksums, report, replay and isolation")
    else:
        path.write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

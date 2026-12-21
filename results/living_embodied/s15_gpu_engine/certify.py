"""Run in this directory with the gpu_physics interpreter and -B."""

import runtime
import argparse
import hashlib
import sys
import subprocess
from pathlib import Path
import numpy as np
from evidence import dump, training, summarize


def native_transfer():
    from native import build, run

    g, info, _, _ = training()
    print("frozen", info, flush=True)
    lib = build()
    for name, seed, arm in [
        ("cpp_val", 8217, 0),
        ("cpp_dev", 8001, 0),
        ("cpp_control", 8001, 1),
    ]:
        np.save("results/" + name, run(lib, g, seed, arm))


def sign():
    files = sorted(
        [
            *Path(".").glob("*.py"),
            Path("cpp_ref.cpp"),
            Path("REPORT.md"),
            Path("USAGE.md"),
            *Path("results").glob("*"),
            *Path("raw").glob("*.npz"),
            Path("figures/s15_gpu_engine_cert.png"),
        ]
    )
    with open("checksums.sha256", "w") as f:
        for p in files:
            with p.open("rb") as stream:
                f.write(
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    + "  "
                    + str(p)
                    + "\n"
                )


def execute(script):
    subprocess.run([sys.executable, "-Bu", script], check=True)


if __name__ == "__main__":
    assert __debug__ and Path.cwd() == runtime.ROOT
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "stage",
        choices=["replay", "evolve", "bench", "cold", "report", "all"],
        nargs="?",
        default="all",
    )
    what = arg.parse_args().stage
    if what in ("all", "replay"):
        for script in ("native.py", "parity.py", "diagnostics.py", "rollouts.py"):
            execute(script)
    if what in ("all", "evolve") and not runtime.CHAMP.exists():
        execute("evolve.py")
    if what in ("all", "bench"):
        execute("benchmark.py")
    if what in ("all", "cold"):
        native_transfer()
    if what in ("all", "report"):
        from report import generate

        summary, audit = summarize()
        dump("summary", summary)
        dump("audit", audit)
        generate(summary, audit)
        sign()

"""Offline audit, D143–146 only. No training, CUDA, remote execution or world rollouts."""

import sys

sys.dont_write_bytecode = True
import argparse
import hashlib
import tarfile
import json
from pathlib import Path
import subprocess as sp
import tempfile
from concurrent.futures import ThreadPoolExecutor

import archive8
import access146
import audit144
import audit146
import check_more
import diagnostics146
import extract146
import freeze145
import opportunity146
import profile144
import receipt146
import render146
import rescore146
import review145
import score146
import tablecheck
from lab8 import sha

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[3] / "results" / "fast_track" / "embodied_cell_evolution"


def same(x, y):
    if x.read_bytes() != y.read_bytes():
        raise ValueError(("different files", x, y))


def read_json(p):
    return json.loads(p.read_bytes())


def snapshot(out, folder):
    out.mkdir()
    parts = [
        "local",
        "cloud/out",
        "inputs",
        "cpu",
        "request.json",
        "local.json",
        "design.json",
        "GRID.md",
        "observer",
    ]
    if (folder / "cpu").is_dir():
        parts.append("audit.json")  # D144 CPU request only, never a D146 output.
    for part in parts:
        entry = folder / part
        if entry.exists():
            target = out / part
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    return out


def stage_paths(root):
    return [root / f"development_d{n}_20261214_v8" for n in range(143, 147)]


def transfer(stage):
    """No extraction. Match local copies with the uploaded inputs and incoming output members."""
    cloud = stage / "cloud"
    inputs = {}
    for line in (cloud / "input.sha256").read_text().splitlines():
        digest, key = line.split("  ", 1)
        assert (cloud / key).resolve().is_relative_to(cloud.resolve())
        assert sha(cloud / key) == sha(stage / key) == digest
        inputs[key] = digest
    inputs["input.sha256"] = sha(cloud / "input.sha256")
    out = cloud / "out"
    outputs = {
        p.relative_to(out).as_posix(): sha(p) for p in out.rglob("*") if p.is_file()
    }
    assert int((out / "return.txt").read_text()) == 0
    for name, ref in [("in.tgz", inputs), ("out.tgz", outputs)]:
        read = {}
        with tarfile.open(cloud / name, mode="r:gz") as f:
            for member in f:
                if member.isdir():
                    continue
                assert (
                    member.isfile() and member.name not in read and member.name in ref
                )
                with f.extractfile(member) as handle:
                    read[member.name] = hashlib.file_digest(
                        handle, "sha256"
                    ).hexdigest()
        assert read == ref
    h = hashlib.sha256()
    for i, line in enumerate((cloud / "chunks").read_text().splitlines()):
        key, digest = line.split()
        assert key == f"{i:04d}"
        part = cloud / "parts" / key
        assert sha(part) == digest
        h.update(part.read_bytes())
    assert h.hexdigest() == sha(cloud / "out.tgz")
    print(stage.name, "transport", len(inputs), len(outputs), h.hexdigest())


def check_sources(a, b, f, g):
    for path in [a, b, f, g]:
        transfer(path)
        for name in ("brain.h", "scalar.h", "wire.h", "HOLDOUT.md"):
            same(HERE / name, path / "src" / name)
    for name in ("scalar.h", "wire.h", "shadow.cc", "mg8_shadow.py", "OBSERVER.md"):
        same(HERE / name, f / "observer" / name)
    same(a / "HOLDOUT.md", g / "HOLDOUT.md")
    assert sha(a / "HOLDOUT.md") == (a / "logs/hold.lock").read_text().split()[1]
    assert (
        sha(g / "logs/register.sha256")
        == (g / "logs/final.lock").read_text().split()[1]
    )
    for pair in (g / "logs/register.sha256").read_text().splitlines():
        digest, name = pair.split("  ", 1)
        assert (g / name).resolve().is_relative_to(g.resolve()) and sha(
            g / name
        ) == digest
    for rel in ("src", "analysis"):
        for entry in (g / rel).iterdir():
            if rel == "src" and entry.name == "audit146.py":
                assert sha(HERE / entry.name) != sha(entry)
                continue
            same(entry, HERE / entry.name)
    same(HERE / "audit146.py", g / "analysis/audit146.py")
    print(
        "Committed controller, preregistration and observation interfaces identical. Audit correction separately tracked."
    )
    same(a / "local/probe.json", a / "cloud/out/probe.json")
    same(a / "logs/asan.txt", a / "local/unit.txt")
    same(a / "local/unit.txt", a / "cloud/out/unit.txt")
    assert read_json(a / "local/probe.json")["differences"] == 0
    assert (a / "local/unit.txt").read_text().rstrip().endswith("PASS 62")


def ancestry(b, score, task):
    args = [sys.executable, "-B", str(HERE / task), str(b)]
    if task != "verify_inheritance.py":
        args.append(str(score))
    output = sp.check_output(args)
    if task == "verify_inheritance.py":
        assert json.loads(output) == read_json(b / "logs/ancestry.json")
    print("Genetic ledger verified", task)


def frozen(f, g, temp):
    q = snapshot(temp / "f", f)
    freeze145.freeze(q)
    orig = read_json(f / "FROZEN.json")
    replica = read_json(q / "FROZEN.json")
    for x in [orig, replica]:
        x.pop("time_utc")
    assert orig == replica
    for file in ["programs.npy", "modes.npy", "v8.i8", "FROZEN.json"]:
        same(f / file, g / "inputs" / file)
    for name, digest in orig["hashes"].items():
        assert sha(f / name) == digest
    assert review145.review(f) == read_json(f / "logs/audit.json")
    for base, relative in [
        (f / "observer/dev.z", f / "logs/shadow.json"),
        (g / "local/terminal.z", g / "logs/shadow.json"),
    ]:
        shot = json.loads(
            sp.check_output(
                [sys.executable, "-IB", str(f / "observer/mg8_shadow.py"), str(base)]
            )
        )
        known = read_json(relative)
        shot.pop("seconds")
        known.pop("seconds")
        assert shot == known and shot["differences"] == 0
        print("Shadow streams", shot["streams"], "positions", shot["positions"])


def replay(paths):
    if not __debug__:
        raise RuntimeError("disable Python optimization to enable assertions")
    a, b, f, g = paths
    check_sources(a, b, f, g)
    tablecheck.verify(g)
    check_more.verify(g)
    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=3) as jobs,
    ):
        temp = Path(tmp)
        q = snapshot(temp / "g", g)
        s = q / "score"
        s.mkdir()
        tasks = [
            jobs.submit(ancestry, b, s, task)
            for task in ["verify_inheritance.py", "mask_audit.py", "selection146.py"]
        ]
        births = snapshot(temp / "b", b)
        audit144.verify(births)
        profile144.main(births)
        for file in [
            "parents.npy",
            "verify.json",
            "lines.csv",
            "development.csv",
            "parents.csv",
            "census.json",
        ]:
            same(births / file, b / file)
        same(b / "parents.npy", f / "inputs/parents.npy")
        frozen(f, g, temp)
        audit146.audit(q)
        same(q / "audit.json", g / "audit.json")
        score146.score(q)
        rescore146.check(s)
        extract146.stats(q)
        diagnostics146.review(q, s)
        opportunity146.check(q, s)
        access146.access(q, s)
        receipt146.replay(q, f / "observer", s)
        for task in tasks:
            task.result()
        files = sorted(p.name for p in (g / "score").iterdir())
        assert len(files) == 26 and files == sorted(p.name for p in s.iterdir())
        for name in files:
            same(s / name, g / "score" / name)
        report = (g / "REPORT.md").read_text()
        for renderer in [render146.panels, render146.table]:
            assert renderer(q).strip() in report
        print(
            "PASS",
            len(files),
            "score files byte-identical. Main panels and all 50 report rows agree. No new simulations.",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT)
    paths = stage_paths(parser.parse_args().root.resolve())
    for folder in [HERE, *paths]:
        archive8.verify(folder, "readonly", 4)
    replay(paths)


if __name__ == "__main__":
    main()

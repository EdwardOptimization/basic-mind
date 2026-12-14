"""Offline audit, D151–D154 only. No training, CUDA, remote execution or world rollouts."""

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

HERE = Path(__file__).resolve().parent
if HERE.name == "analysis":
    HERE = (
        HERE.parents[4]
        / "fast_track"
        / "embodied_cell_evolution"
        / "development"
        / "mg10"
    )
sys.path.insert(0, str(HERE))
if not __debug__:
    raise RuntimeError("Assertions required for verification")
import archive10
import access154
import audit152
import audit154
import check_more
import diagnostics154
import extract154
import freeze153
import opportunity154
import profile152
import receipt154
import render154
import rescore154
import review153
import score154
import tablecheck
import learn_audit
import nursery
import pressure152
import ledger10
import check153
import wall_audit
import mechanism10
from lab10 import sha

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
        parts.append("cpu.json")  # D152 CPU request only, never a D154 output.
    for part in parts:
        entry = folder / part
        if entry.exists():
            target = out / part
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    return out


def stage_paths(root):
    return [root / f"development_d{n}_20261214_v10" for n in range(151, 155)]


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
    logged = (stage / "logs/colab.log").read_text()
    assert "[bm-cell-a100] gpu-a100-hm-euw4a0-16cbs42b58ci4" in logged
    assert f"V10_OUTPUT {h.hexdigest()} 0" in logged and logged.rstrip().endswith(
        "VERIFIED"
    )
    print(stage.name, "transport", len(inputs), len(outputs), h.hexdigest())


def check_sources(a, b, f, g):
    for path in [a, b, f, g]:
        transfer(path)
        for folder in (path / "src", path / "analysis"):
            if not folder.exists():
                continue
            for source in folder.iterdir():
                if (
                    path == g
                    and source.relative_to(g).as_posix() == "src/check_more.py"
                ):
                    # Standalone denominator audit. The scorer and panel already use 1250000000.
                    assert source.read_text().count("1_154_000_000") == 1
                    assert (
                        source.read_text().replace("1_154_000_000", "1_250_000_000")
                        == (HERE / source.name).read_text()
                    )
                else:
                    same(HERE / source.name, source)
        for name in ("brain.h", "scalar.h", "wire.h", "HOLDOUT.md"):
            same(HERE / name, path / "src" / name)
    for stage in (a, b, f, g):
        for src, sm in (("local", "sm_120"), ("cloud/out", "sm_80")):
            ptx = (stage / src / "build_gpu.log").read_text()
            assert (
                ptx.count(
                    "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
                )
                == 6
            )
            assert (
                sum("Compiling entry" in x and sm in x for x in ptx.splitlines()) == 6
            )
        manifests = [stage / "logs/register.sha256"]
        if stage == f:
            manifests += [f / "logs/grid_register.sha256", f / "logs/weights.sha256"]
        for manifest in manifests:
            for line in manifest.read_text().splitlines():
                h, name = line.split("  ", 1)
                assert (stage / name).resolve().is_relative_to(stage.resolve()) and sha(
                    stage / name
                ) == h
        if stage != a:
            loc = read_json(stage / "local.json")
            remote = read_json(stage / "request.json")
            assert loc["start_epoch"] == remote["start_epoch"]
        assert (stage / "logs/local.start").read_text() < (
            stage / "logs/cloud.end"
        ).read_text()
        assert (stage / "logs/cloud.start").read_text() < (
            stage / "logs/local.end"
        ).read_text()
    for stage in (b, f):
        starts = []
        for rel in ["logs/run.log", "cloud/out/worker.log"] + (
            ["logs/cpu.log"] if stage == b else []
        ):
            (sec,) = [
                float(line.split()[1])
                for line in (stage / rel).read_text().splitlines()
                if line.startswith("start ")
            ]
            starts.append(sec)
        if stage == b:
            assert max(starts) - min(starts) < 1.0
        else:
            from datetime import datetime

            logs = stage / "logs"
            assert "Connection was lost." in (logs / "lost.log").read_text()
            assert (
                (logs / "reconnect.log").read_text().startswith("preflight False True")
            )
            assert (
                sha(f / "cloud/in.tgz")
                == "5704c7320bb99b68d982ca8cb09e5dc50cee859e00210cdc775be1faeddfaa26"
            )
            assert 61.81 < starts[1] - starts[0] < 61.82
            end = datetime.fromisoformat(
                (logs / "local.end").read_text().strip()
            ).timestamp()
            assert end > max(starts) + 37
            print("D153 same-input transport recovery, local and cloud overlap >37 s")
    a0, a1 = [read_json(g / p / "elapsed.json") for p in ("local", "cloud/out")]
    assert max(z["start_epoch"] for z in (a0, a1)) < min(
        z["start_epoch"] + z["primary"] for z in (a0, a1)
    )
    local = read_json(g / "local/spot_time.json")
    remote = read_json(g / "cloud/out/spot_time.json")
    assert local["scalar"] and local["positions"] == 79849728
    assert (
        local["common_prefix_positions"] == 14758912
        and not remote["scalar"]
        and remote["positions"] == 34852608
    )
    assert "OMP_NUM_THREADS=30" in (g / "local/build_cpu.log").read_text()
    assert read_json(a / "local/probe.json")["positions"] == 1548288
    assert (a / "logs/empty.txt").read_text().strip().endswith("prior_files=0")
    assert (a / "logs/upstream.txt").read_text().splitlines()[
        0
    ] == "83df666dc8990d7b114b998f7552d0d0d8ed09f1"
    assert (
        sha(a / "HOLDOUT.md")
        == "af97e80ebe80033a735419ec45056709270c92bdfe23d576428d8d63d3a694ac"
    )
    assert (
        sha(f / "FROZEN.json")
        == "d41af9d80b5c412fc552b69566f29a2c3bbbe22de573d5c6f407b54eac0b4d2f"
    )
    assert (
        sha(g / "logs/register.sha256")
        == "43cfd5d9deeb7a689386ce4520cd245877ece82a0e0b050be519badd55a06044"
    )
    same(a / "logs/upstream.txt", g / "logs/upstream_final.txt")
    freeze = read_json(f / "FROZEN.json")["time_utc"]
    unlock = (g / "logs/unlock.txt").read_text().splitlines()
    assert sha(f / "FROZEN.json") == unlock[1].split()[0]
    assert sha(f / "SHA256SUMS") == unlock[2].split()[0]
    assert (
        (a / "logs/hold.lock").read_text().splitlines()[0]
        < freeze
        <= unlock[0]
        < (g / "logs/final.lock").read_text().splitlines()[0]
    )
    probe = read_json(a / "local/probe.json")
    assert (probe["fields"], probe["pool"]) == (56, 1920) and len(probe["chunks"]) == 12
    assert (g / "logs/fixture.txt").read_text().strip().endswith("OK")
    for name in ("scalar.h", "wire.h", "shadow.cc", "mg10_shadow.py", "OBSERVER.md"):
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
    same(g / "analysis/check_more.py", HERE / "check_more.py")
    same(HERE / "PROTOCOL154.md", g / "PROTOCOL154.md")
    assert "Status: IDLE" in (g / "logs/postrun.txt").read_text()
    assert len((a / "logs/upstream.txt").read_text().splitlines()) == 154
    assert not any(
        (s / "src/vault.h").exists() or (s / "src/vault_ref.h").exists()
        for s in (a, b, f)
    )
    assert "vault.h" not in unlock[5:] and "vault_ref.h" not in unlock[5:]
    assert (a / "logs/empty.txt").read_text().splitlines()[0] < (
        a / "logs/hold.lock"
    ).read_text().splitlines()[0]
    assert (g / "logs/final.lock").read_text().splitlines()[0] <= (
        g / "logs/local.start"
    ).read_text().strip()
    assert read_json(g / "local/elapsed.json")["primary"] > 0
    print("Committed controller, preregistration and observation interfaces identical.")
    same(a / "local/probe.json", a / "cloud/out/probe.json")
    same(a / "logs/asan.txt", a / "local/unit.txt")
    same(a / "local/unit.txt", a / "cloud/out/unit.txt")
    assert read_json(a / "local/probe.json")["differences"] == 0
    assert (a / "local/unit.txt").read_text().rstrip().endswith("PASS 116")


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
    freeze153.freeze(q)
    orig = read_json(f / "FROZEN.json")
    replica = read_json(q / "FROZEN.json")
    for x in [orig, replica]:
        x.pop("time_utc")
    assert orig == replica
    for file in ["programs.npy", "modes.npy", "v10.i8", "FROZEN.json"]:
        same(f / file, g / "inputs" / file)
    for name, digest in orig["hashes"].items():
        assert sha(f / name) == digest
    neg = read_json(f / "logs/negative.json")
    assert len(neg["negative"]) == 8 and check153.check(f / "observer") == neg
    print("Portable observer rejected all eight altered streams.")
    assert review153.review(f) == read_json(f / "logs/review.json")
    for base, relative in [
        (f / "observer/dev.z", f / "logs/shadow.json"),
        (g / "local/terminal.z", g / "logs/shadow.json"),
    ]:
        shot = json.loads(
            sp.check_output(
                [sys.executable, "-IB", str(f / "observer/mg10_shadow.py"), str(base)]
            )
        )
        known = read_json(relative)
        shot.pop("seconds")
        known.pop("seconds")
        assert shot == known and shot["differences"] == 0
        assert learn_audit.audit(f / "observer", base) == read_json(
            relative.parent / "learn.json"
        )
        print("Shadow streams", shot["streams"], "positions", shot["positions"])


def check_fixtures(a, g):
    # Synthetic bodies and pre-recorded natural-language output only, no world rollouts.
    with tempfile.TemporaryDirectory() as folder:
        for name, path in [
            ("unit", a / "logs/asan.txt"),
            ("test_readout", g / "logs/readout.txt"),
        ]:
            executable = Path(folder) / name
            sp.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    str(HERE / (name + ".cc")),
                    "-o",
                    str(executable),
                ],
                check=True,
            )
            got = sp.check_output([str(executable)], stderr=sp.STDOUT)
            assert got == path.read_bytes(), name
        for flags, label in (([], "rich"), (["-DPOOR4"], "poor")):
            exe = Path(folder) / label
            sp.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    *flags,
                    str(HERE / "test154.cc"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            assert (
                sp.check_output([str(exe)])
                == (g / "logs" / (label + ".txt")).read_bytes()
            )
        print("Synthetic D151, D154 terrain and readout fixtures identical.")


def replay(paths):
    if not __debug__:
        raise RuntimeError("disable Python optimization to enable assertions")
    a, b, f, g = paths
    check_sources(a, b, f, g)
    old = g / "baseline/v9"
    mechanism10.check_baseline(old, a / "logs/upstream.txt")
    assert read_json(g / "audit.json")["sample"] == 79849728
    verified = read_json(b / "verify.json")
    assert (
        verified["lines"],
        verified["generations"],
        verified["births"],
        verified["verified_generations"],
        verified["differences"],
    ) == (128, 32768, 402653184, 1024, 0)
    actual = read_json(g / "audit.json")
    for key, number in dict(
        worlds=7152,
        rows=786816,
        positions=4229922816,
        sample=79849728,
        shared_cluster=0,
        cross_card_samples=49,
        differences=0,
        fields=56,
        private_bytes=1920,
        online=201,
    ).items():
        assert actual[key] == number, key
    for line in (g / "logs/predecessors.sha256").read_text().splitlines():
        h, name = line.split("  ", 1)
        assert (old / name).resolve().is_relative_to(old.resolve()) and sha(
            old / name
        ) == h
    assert read_json(g / "score/tests.json")["family"] == 62
    tablecheck.verify(g)
    check_more.verify(g)
    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=3) as jobs,
    ):
        temp = Path(tmp)
        check_fixtures(a, g)
        q = snapshot(temp / "g", g)
        s = q / "score"
        s.mkdir()
        tasks = [
            jobs.submit(ancestry, b, s, task)
            for task in ["verify_inheritance.py", "mask_audit.py", "selection154.py"]
        ]
        births = snapshot(temp / "b", b)
        audit152.verify(births)
        profile152.main(births)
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
        assert nursery.report() == read_json(b / "room_audit.json")
        pressure152.inspect(b, births)
        for name in ("main_trajectory.csv", "pressure.csv", "pressure.json"):
            same(births / name, b / name)
        frozen(f, g, temp)
        audit154.audit(q)
        same(q / "audit.json", g / "audit.json")
        score154.score(q)
        rescore154.check(s)
        extract154.stats(q)
        diagnostics154.review(q, s)
        opportunity154.check(q, s)
        access154.access(q, s)
        receipt154.replay(q, f / "observer", s)
        for task in tasks:
            task.result()
        dx = q / "diagnostics"
        dx.mkdir()
        wall_audit.audit(q, f / "observer", dx)
        mechanism10.audit(q, old, dx)
        ds = sorted(p.name for p in dx.iterdir())
        assert len(ds) == 16 and ds == sorted(
            p.name for p in (g / "diagnostics").iterdir()
        )
        for name in ds:
            same(dx / name, g / "diagnostics" / name)
        print(
            "PASS",
            len(ds),
            "diagnostic tables byte-identical from fixed streams and counters.",
        )
        files = sorted(p.name for p in (g / "score").iterdir())
        assert len(files) == 26 and files == sorted(p.name for p in s.iterdir())
        for name in files:
            same(s / name, g / "score" / name)
        story = (g / "MECHANISM.md").read_text()
        details = ledger10.sections(q, old)
        assert len(details) == 18
        for name, table in details.items():
            assert story.count(table) == 1, name
        print("PASS", len(details), "mechanism tables match the regenerated ledgers.")
        report = (g / "REPORT.md").read_text()
        for renderer in [render154.panels, render154.table]:
            assert renderer(q).strip() in report
        print(
            "PASS",
            len(files),
            "score files byte-identical. Main panels and all 62 report rows agree. No new simulations.",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT)
    paths = stage_paths(parser.parse_args().root.resolve())
    for folder in [HERE, *paths]:
        archive10.verify(folder, "readonly", 4)
        archive10.links(folder)
        for p in [folder, *folder.rglob("*")]:
            assert (p.stat().st_mode & 0o7777) == (0o555 if p.is_dir() else 0o444), p
    doc = HERE.parents[3] / "docs/META_GENOME_V10_HANDOFF.md"
    code, what = (paths[-1] / "logs/handoff.sha256").read_text().strip().split("  ", 1)
    assert what == "docs/META_GENOME_V10_HANDOFF.md" and sha(doc) == code
    assert (doc.stat().st_mode & 0o7777) == 0o444
    replay(paths)
    print("PASS D151-D154. Offline, no panel launches.")


if __name__ == "__main__":
    main()

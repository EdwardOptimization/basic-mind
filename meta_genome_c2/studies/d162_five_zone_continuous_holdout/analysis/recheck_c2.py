"""Offline audit for Continuous Meta-Genome c2. No Colab CLI, GPU, internet or edits to the campaign."""

import sys

sys.dont_write_bytecode = True
import argparse, hashlib, tarfile, json, tempfile, subprocess as sp, os, csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
if HERE.name == "analysis":
    HERE = (
        HERE.parents[4]
        / "fast_track"
        / "embodied_cell_evolution"
        / "development"
        / "cmg2"
    )
sys.path.insert(0, str(HERE))
if not __debug__:
    raise RuntimeError("python -O disables verification")
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="30",
    OMP_THREAD_LIMIT="30",
    OMP_DYNAMIC="FALSE",
)
import numpy as np
import archive_c2
from labc import sha, probe_inputs, Runner, build, POOL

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
        parts.append("cpu.json")  # D160 CPU request only.
    for part in parts:
        entry = folder / part
        if entry.exists():
            target = out / part
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    return out


def stage_paths(root):
    return [root / f"development_d{n}_20261214_c2" for n in range(159, 163)]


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
    assert (
        "[bm-cell-a100]" in logged
        and "Hardware: A100" in logged
        and "Shape: High-RAM" in logged
    )
    assert f"C2_OUTPUT {h.hexdigest()} 0" in logged and logged.rstrip().endswith(
        "VERIFIED"
    )
    print(stage.name, "transport", len(inputs), len(outputs), h.hexdigest())


def manifest(stage, name):
    paths = set()
    for line in (stage / "logs" / name).read_text().splitlines():
        h, item = line.split("  ", 1)
        path = stage / item
        assert (
            path.resolve().is_relative_to(stage.resolve())
            and sha(path) == h
            and item not in paths
        )
        paths.add(item)
    return paths


def code(stage):
    transfer(stage)
    registered = manifest(stage, "register.sha256")
    files = {
        str(f.relative_to(stage)) for f in (stage / "src").glob("*") if f.is_file()
    }
    if (stage / "inputs").is_dir():
        files.update(
            str(f.relative_to(stage))
            for f in (stage / "inputs").rglob("*")
            if f.is_file()
        )
    files.update(
        q for q in ["local.json", "request.json", "cpu.json"] if (stage / q).is_file()
    )
    assert files == registered
    for f in (stage / "src").iterdir():
        same(HERE / f.name, f)
    for folder, arch in (("local", "sm_120"), ("cloud/out", "sm_80")):
        log = (stage / folder / "build_gpu.log").read_text()
        assert (
            log.count("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
            == 6
        )
        assert (
            sum("Compiling entry" in line and arch in line for line in log.splitlines())
            == 6
        )
    starts = [(stage / "logs" / (s + ".start")).read_text() for s in ["local", "cloud"]]
    ends = [(stage / "logs" / (s + ".end")).read_text() for s in ["local", "cloud"]]
    assert max(starts) < min(ends)
    assert (
        read_json(stage / "local.json")["start_epoch"]
        == read_json(stage / "request.json")["start_epoch"]
    )


def engineering(a, tmp, full):
    assert (a / "logs/empty.txt").read_text().strip().endswith("prior_files=0")
    assert (a / "logs/upstream.txt").read_text().splitlines()[
        0
    ] == "771fe77522f000618cf0c3ae8915a9e06a93f3e1"
    same(a / "HOLDOUT.md", HERE / "HOLDOUT.md")
    same(a / "BODY.md", HERE / "BODY.md")
    assert (
        sha(a / "HOLDOUT.md")
        == (a / "logs/hold.lock").read_text().split()[1]
        == "293a27d35e26bf199dea9f406632a1ec57cd0035b2191f6d74cc3b6974fdb95e"
    )
    same(a / "local/probe.json", a / "cloud/out/probe.json")
    same(a / "local/unit.txt", a / "cloud/out/unit.txt")
    same(a / "logs/sanitized.txt", a / "local/unit.txt")
    assert (a / "local/unit.txt").read_text().endswith("102 tests passed\n")
    d = read_json(a / "local/probe.json")
    assert (d["pool"], d["fields"], d["positions"], d["differences"]) == (
        2000,
        86,
        2016000,
        0,
    )
    assert len(d["chunks"]) == 15 and d["totals"][2] == 1233744
    if full:
        cmd = [
            "g++",
            "-O1",
            "-g",
            "-no-pie",
            "-fno-omit-frame-pointer",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-std=c++17",
            str(HERE / "unit.cc"),
            "-o",
            str(tmp / "san"),
        ]
        sp.run(cmd, check=True)
        assert (
            sp.check_output([str(tmp / "san")]) == (a / "local/unit.txt").read_bytes()
        )
        for name, ref in [
            ("witness", "witness.txt"),
            ("impact", "impact.txt"),
            ("replicate", "replication.log"),
        ]:
            path = tmp / name
            sp.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    "-I",
                    str(HERE),
                    str(a / "logs" / (name + ".cc")),
                    "-o",
                    str(path),
                ],
                check=True,
            )
            assert sp.check_output([str(path)]) == (a / "logs" / ref).read_bytes()
        cpu = Runner(build(tmp, "cpu"))
        for i, record in enumerate(d["chunks"]):
            s = [1, 4, 6][i % 3]
            x = probe_inputs(s, 336 // s, 400, 159 + i)
            assert record[:2] == [s, sha(*x)]
            results = cpu(*x, 400, True)
            assert record[2:] == [sha(z) for z in results]
            del results
    print("D159 signed probes", d["positions"], "positions")


def selection(b, tmp, full):
    import audit160, ledger160

    dest = snapshot(tmp / "d160", b)
    audit160.verify(dest)
    for f in ("lines.csv", "development.csv", "parents.npy", "verify.json"):
        same(b / f, dest / f)
    receipts = read_json(b / "verify.json")
    assert receipts["births"] == 402653184 and receipts["verified_generations"] == 1024
    assert receipts["differences"] == 0 and receipts["lines"] == 128
    for f in ("ledger160.py", "attribution.py"):
        same(b / "analysis" / f, HERE / f)
    import runpy

    runpy.run_path(str(b / "analysis/families.py"))["breakdown"](
        b / "audit", dest / "families.csv"
    )
    same(b / "families.csv", dest / "families.csv")
    totals = ledger160.summary(b / "audit")
    assert totals == read_json(b / "audit/totals.json")
    for c in range(16):
        ranks = b / ("local" if c % 4 < 3 else "cloud/out") / f"line_{8 * c:03}.npz"
        z = np.load(ranks)
        with (b / "audit" / f"ledger_{c:02}.csv").open() as f:
            rows = list(csv.DictReader(f))
        for t in [0, 255]:
            group = [row for row in rows if int(row["generation"]) == t]
            assert all(int(row["row"]) == z["winner"][t] for row in group)
            assert sum(int(row["R"]) for row in group) == z["pay"][t].max()
        z.close()
    if full:
        env = os.environ.copy()
        import attribution

        attribution.evaluate(b, dest / "pressure.csv")
        same(dest / "pressure.csv", b / "pressure.csv")
        v = sp.check_output(
            [sys.executable, "-B", str(HERE / "verify_inheritance.py"), str(b)], env=env
        )
        assert json.loads(v) == read_json(b / "logs/ancestry.json")
        runpy.run_path(str(b / "analysis/shear.py"))["trace"](b, dest / "socket.csv")
        same(dest / "socket.csv", b / "audit/socket.csv")
        ledger160.replay(b, dest, range(16))
        for p in (b / "audit").glob("ledger_*.csv"):
            same(p, dest / p.name)
    print("D160 registered lineage ledger", receipts["generations"], "generations")


def calibration(b, f, tmp, full):
    import review161, freeze161, check161

    manifest(f, "grid_register.sha256")
    manifest(f, "weights.sha256")
    same(b / "parents.npy", f / "inputs/parents.npy")
    for fn in ("wire.h", "scalar.h", "shadow.cc", "cmg2_shadow.py", "OBSERVER.md"):
        same(HERE / fn, f / "observer" / fn)
    report = review161.review(f)
    assert report == read_json(f / "logs/rank.json")
    _, flags = review161.grid()
    with (f / "tied_flags.csv").open() as file:
        tie_table = list(csv.DictReader(file))
    assert len(tie_table) == 16
    for c, row in enumerate(tie_table):
        with np.load(
            f / ("local" if c < 10 else "cloud/out") / f"grid_{c:02}.npz"
        ) as grid:
            score = grid["r1_1"] + grid["r1_4"]
            leaders = grid["pick0"][score == score.max()]
            tallies = [int(np.sum(flags[leaders] == k)) for k in (0, 2, 4, 6)]
            assert [c, len(leaders), *tallies] == [
                int(row[k])
                for k in ("cluster", "ties", "free", "off", "nodiff", "off_nodiff")
            ]
            assert int(leaders.min()) == report["winners"][c]
    target = snapshot(tmp / "d161", f)
    import runpy

    runpy.run_path(str(f / "analysis/ranking161.py"))["tables"](
        f, target, review161.grid
    )
    same(target / "selection.csv", f / "selection.csv")
    same(target / "tied_flags.csv", f / "tied_flags.csv")
    freeze161.freeze(target)
    for name in ("programs.npy", "modes.npy", "c2.i8", "grid.csv"):
        same(target / name, f / name)
    v = read_json(target / "FROZEN.json")
    e = read_json(f / "FROZEN.json")
    assert v.pop("time_utc") and e.pop("time_utc") and v == e
    verify_shadow(f / "observer", f / "observer/dev.z", 64, f / "logs/shadow.json")
    if full:
        assert check161.check(f / "observer") == read_json(f / "logs/negative.json")
    print("D161 manual scores", 16 * 32768, "programs")


def verify_shadow(folder, stream, n, receipt):
    out = json.loads(
        sp.check_output(
            [sys.executable, "-IB", str(folder / "cmg2_shadow.py"), str(stream)]
        )
    )
    saved = read_json(receipt)
    for d in [out, saved]:
        d.pop("seconds")
        assert d["streams"] == n and d["differences"] == 0
    assert out == saved


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument(
        "--results",
        type=Path,
        default=DEFAULT,
        help="Parent containing the four c2 archives",
    )
    arg.add_argument(
        "--full",
        action="store_true",
        help="Also rebuild ASan tests, D159 scalar commitments, 32768 genetic winners, 2048 original focal births and all registered held-out sample positions.",
    )
    arg.add_argument(
        "--readonly",
        action="store_true",
        help="Enforce original 0555/0444 archive modes (Git exports may lose them).",
    )
    opts = arg.parse_args()
    a, b, f, g = stage_paths(opts.results.resolve())
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        for q in [HERE, a, b, f, g]:
            archive_c2.verify(q, "readonly" if opts.readonly else "verify", 4)
            if opts.readonly:
                assert all(
                    (p.stat().st_mode & 511) == (0o555 if p.is_dir() else 0o444)
                    for p in [q, *q.rglob("*")]
                )
            archive_c2.links(q)
        for s in [a, b, f, g]:
            code(s)
        engineering(a, tmp, opts.full)
        selection(b, tmp, opts.full)
        calibration(b, f, tmp, opts.full)
        terminal(a, b, f, g, tmp, opts.full)
    print("All c2 offline checks passed", flush=True)


def synchrony(g):
    logs = [read_json(g / base / "elapsed.json") for base in ("local", "cloud/out")]
    overlap = min(r["start_epoch"] + r["primary"] for r in logs) - max(
        r["start_epoch"] for r in logs
    )
    assert overlap > 0
    print("D162 primary GPU run overlap", round(overlap, 6), "s")


def terminal(a, b, f, g, tmp, full):
    import audit162, extra162, score162, rescore162, analysis162, recruit162, render162
    import contrast162, trace162
    from datetime import datetime

    same(a / "logs/upstream.txt", g / "logs/upstream_final.txt")
    same(a / "HOLDOUT.md", g / "HOLDOUT.md")
    handoff = HERE.parents[3] / "docs/CONTINUOUS_META_GENOME_C2_HANDOFF.md"
    assert sha(handoff) == (g / "logs/handoff.sha256").read_text().split()[0]
    assert "prefix positions, no mismatches" in (g / "logs/cpu_offline.log").read_text()
    for p in [f / "logs/observer_gpu.log"] + (
        [g / "logs/extra_build_gpu.log"]
        if read_json(g / "supplement.json")["blocks"]
        else []
    ):
        assert (
            p.read_text().count(
                "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
            )
            == 6
        )
    assert "Status: IDLE" in (g / "logs/session_final.txt").read_text()
    for name in ("compile_sm120.log", "compile_sm80.log"):
        assert (g / "logs" / name).read_text().count(
            "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
        ) == 6
    assert (
        sha(g / "inputs" / "c2.i8")
        == "f4058db2b371098241729283a418362181e841d75bf2ed46eb239cbf0c656b2d"
    )
    for r in (a, b, f, g):
        same(a / "HOLDOUT.md", r / "src/HOLDOUT.md")
    for source in (a, b, f):
        assert not (source / "src/vault.h").exists()
    for item in (g / "inputs").iterdir():
        same(item, f / item.name)
    assert (
        sha(f / "FROZEN.json")
        == "e12ea10647033662af7e626cb51f22c487e9227ff70f8891f2065b85a7a4e416"
    )
    times = [
        (a / "logs/hold.lock").read_text().splitlines()[0],
        read_json(f / "FROZEN.json")["time_utc"],
    ]
    for lock, base, names in [
        ("unlock.txt", f, ["FROZEN.json", "SHA256SUMS", "c2.i8"]),
        ("final.lock", g, ["logs/register.sha256", "design.json"]),
    ]:
        t, *entries = (g / "logs" / lock).read_text().splitlines()
        assert entries == [sha(base / key) + "  " + key for key in names]
        times.append(t)
    times.append((g / "logs/local.start").read_text().strip())
    seq = list(map(datetime.fromisoformat, times))
    assert seq == sorted(seq) and seq[0] < seq[1] < seq[2] < seq[3]
    source_files = {t.name for t in (g / "src").iterdir() if t.is_file()}
    analysis_files = {t.name for t in (g / "analysis").iterdir() if t.is_file()}
    assert not source_files.intersection(analysis_files)
    assert source_files | analysis_files == {
        q.name for q in HERE.iterdir() if q.is_file() and q.name != "SHA256SUMS"
    }
    for fn in (g / "analysis").glob("*"):
        same(fn, HERE / fn.name)
    synchrony(g)
    audit = audit162.verify(g)
    assert audit == read_json(g / "audit.json") and audit["differences"] == 0
    ext = read_json(g / "supplement.json")
    extra162.validate(g, ext)
    assert (
        audit["scalar_positions"] + ext["count"] == ext["total_positions"]
        and ext["total_real"] >= 50000000
    )
    verify_shadow(f / "observer", g / "local/terminal.z", 128, g / "logs/shadow.json")
    dest = snapshot(tmp / "d162", g)
    for fn in ("audit.json", "supplement.json"):
        (dest / fn).write_bytes((g / fn).read_bytes())
    scores = dest / "score"
    scores.mkdir()
    score162.score(dest)
    rescore162.check(scores)
    original = sp.check_output([sys.executable, "-IB", str(HERE / "raw162.py"), str(g)])
    assert original == (g / "logs/standalone.txt").read_bytes()
    print(original.decode().strip())
    analysis162.produce(dest, scores)
    recruit162.inspect(f / "observer", g / "local/terminal.z", scores / "recruit.csv")
    contrast162.summarize(g, scores)
    # Replay the same registered held-out spot checks for the post hoc physics notes.
    # For the shorter path the sealed original tables still have their archives' hash checks.
    trace_tables = ("easy_spot.csv", "intervals.csv")
    if full:
        assert trace162.prove(g, scores) == (48, 288)
    else:
        for name in trace_tables:
            (scores / name).write_bytes((g / "score" / name).read_bytes())
    render162.compare(dest, dest)
    expect = {p.name for p in (g / "score").iterdir()}
    assert {"tests.json", "gates.csv", "recruit.csv"} <= expect and {
        p.name for p in scores.iterdir()
    } == expect
    for fn in expect:
        same(scores / fn, g / "score" / fn)
    for fn in ("REPORT.md", "MECHANISM.md"):
        same(dest / fn, g / fn)
    print(
        "D162 original ledger, pairings, 48 tests, report tables and 128 streams verified",
        flush=True,
    )
    if full:
        replay_pools(g, dest, ext, audit)


def replay_pools(g, tmp, ext, audit):
    """Regenerate bounded batches in RAM from the fixed deployment. Never invoke a GPU."""
    import final162 as sim
    from concurrent.futures import ThreadPoolExecutor

    dna, modes = sim.deployment(g / "inputs")
    cpu = Runner(build(tmp, "cpu", True), sim.WIDTH)
    compare = sim.raw_comparator(tmp)
    receipts = read_json(g / "local/spot.json")
    total = prefix = actual = 0
    with ThreadPoolExecutor(8) as pool:
        for key, proof in sorted(receipts.items()):
            c, p = int(key[1:3]), int(key[-1])
            n = sim.sample_count(c, p)
            j, i = sim.plan(c, p, modes)
            j, i = j[:n], i[:n]
            m, f, b = cpu(
                dna,
                j.reshape(-1, 6),
                i.reshape(-1, sim.seats(p)),
                88 * sim.LAPS[p],
                True,
            )
            assert sha(m) == proof["result"] and sha(j, i) == proof["input"]
            assert sim.commitment(pool, f, b) == proof["fields_then_pools"], key
            prefix += sim.prefix_test(compare, j, p, f, b)
            total += b.size // POOL
            actual += int(np.count_nonzero(f[..., 3]))
            del m, f, b
            if p == 6:
                print("D162 scalar", c, total, "positions", flush=True)
    assert (
        total == audit["scalar_positions"]
        and actual == audit["actual_actions"]
        and prefix == audit["common_prefix"]
    )
    for offset, c, p, positions, reals, h0, h1, h2 in ext["blocks"]:
        j, i = sim.plan(c, p, modes)
        j, i = j[offset : offset + 1], i[offset : offset + 1]
        m, f, b = cpu(
            dna, j.reshape(-1, 6), i.reshape(-1, sim.seats(p)), 88 * sim.LAPS[p], True
        )
        assert [sha(j, i), sha(m), sha(f, b)] == [
            h0,
            h1,
            h2,
        ] and positions == b.size // POOL
        assert reals == int(np.count_nonzero(f[..., 3]))
        prefix += sim.prefix_test(compare, j, p, f, b)
        total += positions
        actual += reals
        del m, f, b
    assert (
        total == ext["total_positions"]
        and actual == ext["total_real"]
        and actual >= 50000000
    )
    print(
        "D162 independent C++ scalar",
        total,
        "positions",
        actual,
        "actual steps",
        prefix,
        "prefix positions, no mismatches",
    )


if __name__ == "__main__":
    main()

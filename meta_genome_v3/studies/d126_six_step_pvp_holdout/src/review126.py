"""No score calculations until frozen source, all panels and receipts have been compared."""

from exam import *
from movements126 import read_compact, convert, cross_references
from prepare126 import verify_worlds
from grade126 import comfort_inputs, finalize, table
import tempfile


def validation(root):
    for name in ("protocol.sha256", "design.sha256"):
        subprocess.run(["sha256sum", "-c", "--quiet", name], cwd=root, check=True)
    for path, name in [("rtx", "local.json"), ("a100/out", "cloud.json")]:
        conf = read(root / name)
        verify_source(root, conf)
        info = read(root / path / "machine.json")
        assert conf["gpu"] in info["device"][0]
        assert info["client"] == sha(root / name)
        assert info["batch"] == list(BATCH) and info["grain"] == GRAIN
        if path == "rtx":
            assert info["threads"] == 30
        log = read(root / path / "complete.json")
        assert log["completed"] == 112 and [r[:2] for r in log["progress"]] == conf["order"]
    assert read(root / "local.json")["files"] == read(root / "cloud.json")["files"]
    cloud = root / "a100"
    subprocess.run(["sha256sum", "-c", "--quiet", "input.sha256"], cwd=cloud, check=True)
    chunks = (cloud / "chunks").read_text().strip().splitlines()
    assert chunks
    for i, line in enumerate(chunks):
        label, digest_expected = line.split()
        assert label == f"{i:04}" and sha(cloud / "parts" / label) == digest_expected
    proofs = [x.split() for x in (cloud / "remote.log").read_text().splitlines() if x.startswith("V3_OUTPUT ")]
    assert proofs == [["V3_OUTPUT", sha(cloud / "out.tgz"), "0"]]
    assert (cloud / "out/return.txt").read_text().strip() == "0"
    assert sha(cloud / "request.json") == sha(root / "cloud.json")
    verify_worlds(root / "inputs")
    metadata = read(root / "inputs/schema.json")
    assert metadata["fields"] == METRICS and metadata["windows"] == WINDOWS
    assert metadata["programs"] == digest(np.load(root / "inputs/genes.npy"))


def portable_comfort(z):
    both = (z[:, 0, 2] > 0) & (z[:, 1, 2] > 0)
    totals = z[both].astype("i8").sum(axis=0)
    return np.array(
        [both.sum(), totals[0, 20], totals[1, 20], totals[0, 21], totals[1, 21], totals[0, 19], totals[0, 16]],
        dtype="i8",
    )


def inspect_seed(source, p, i, sha_pool, library, local, cloud):
    w = len(source)
    stem = f"p{p}_{i:02}"
    file = stem + ".npz"
    main = local / "raw"
    matched = 0
    compared = 0
    prefix = 0
    captured = 0
    with np.load(local / file) as a, np.load(cloud / file) as b:
        assert sorted(a.files) == sorted(b.files) == ["check", "ending", "selection", "sha", "sums"]
        for tag in a.files:
            primary, remote = a[tag], b[tag]
            matching(primary, remote, tag)
            matched += 1
            compared += primary.nbytes
        certificate = a["sha"]
        stats = a["sums"]
        with np.load(main / (stem + "_trace.npz")) as sample:
            saved = sample["trace"]
            cut = int(source[0, 0, 7]) * 6
            length = int(source[0, 0, 2]) * 6
            assert saved.shape == (min(18, source.shape[1]), length, 48)
            eq(
                a["selection"],
                np.stack([saved[:, j : j + 36] for j in [0, cut - 36, cut, length - 36]], axis=1),
            )
        with np.load(main / file) as rec:
            r = rec["records"]
            snaps = rec["states"]
            eq(r[0, :18, 0, :48], a["ending"])
            eq(snaps[0, :18], a["check"])
            eq(stats, r.sum(axis=0, dtype="i8"))
    sums = []
    assert certificate.shape[0] == w // BATCH[p] and certificate.shape[1] == 6
    for k, lo in enumerate(range(0, w, BATCH[p])):
        rows = slice(lo, lo + BATCH[p])
        s = source[rows]
        capture = snaps[rows]
        archive = r[rows]
        stream = read_compact(main / f"{stem}_{lo:03}.ticks.zst", s)
        d = commitments(sha_pool, s, np.ascontiguousarray(archive[:, :, 0, :48]), capture, archive, stream)
        eq(certificate[k, [0, 1, 3, 4, 5]], d)
        actual = convert(library, stream, s)
        eq(actual, cross_references(archive))
        sums.append(actual)
        # All public receipt bytes up to the fork, independently of the two live prefix checks.
        if p < 3:
            reps = [(j, 0) for j in range(10, 14)]
        elif p == 6:
            reps = [(1, 0), (2, 0)]
        else:
            reps = [(18 * a + 6 * b + c, 18 * a + c) for a in range(6) for b in [1, 2] for c in range(6)]
        for j, reference in reps:
            eq(capture[:, j], capture[:, reference])
            starts = s[:, j, 7].astype("i8") * 6
            assert (starts == s[:, reference, 7] * 6).all()
            prefix += int(starts.sum())
            captured += int(capture[:, j, 0].sum())
            for u, n in enumerate(starts):
                matching(stream[u, j, :n], stream[u, reference, :n], "packed prefix")
        del stream
    decoded = np.concatenate(sums, axis=0)
    assert not r[:, :, :, 35].any()
    assert r.shape == (w, len(layout(p)), 18, 80)
    assert (r[:, :, 0, 27] == (r[:, :, 0, 0] > 0)).all()
    eq(r[:, :, 0, 1], np.maximum(0, r[:, :, 0, 0] - 32768))
    assert (r[:, :, 0, 2] > 0).all()
    # Windows that must each partition whole histories even if death precedes a boundary.
    additive = [k for k in range(2, 80) if k not in (24, 25, 27, 28)]
    for x in [r[:, :, 1:3], r[:, :, 5:12]]:
        eq(x[:, :, :, additive].sum(axis=2), r[:, :, 0, additive])
    eq(r[:, :, 1, 0] + r[:, :, 2, 0] + 32768, r[:, :, 0, 0])
    eq(r[:, :, 5:12, 0].sum(axis=2) + 32768, r[:, :, 0, 0])
    eq((r[:, :, 0, 2] > source[:, :, 7] * 6).astype("u1"), snaps[:, :, 0])
    rotation = w * 6 if team(p) else w
    note = dict(
        panel=PANELS[p],
        seed=i,
        births=w * source.shape[1],
        trajectories=rotation,
        checks=matched,
        compared=compared,
        bootblocks=certificate.shape[0],
        sha_blocks=certificate.shape[0] * certificate.shape[2],
        scheduled=w * source.shape[1] * int(source[0, 0, 2]) * 6,
        ticks=int(stats[:, 0, 2].sum()),
        moves=int(stats[:, 0, 3].sum()),
        alive=int(stats[:, 0, 27].sum()),
        reached=int(snaps[:, :, 0].sum()),
        prefix_ticks=prefix,
        prefix_pairs=w * len(reps),
        paired_states=captured,
    )
    return (
        note,
        stats,
        decoded.sum(axis=0, dtype="i8"),
        (comfort_inputs(r), portable_comfort(decoded)) if p == 6 else (None, None),
    )


def review(root, out):
    validation(root)
    out.mkdir()
    logs = []
    ordinary = []
    independent = []
    comfort = []
    alt = []
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(12) as workers:
        compile_lib(d, "cpu", "receipts126")
        for p in range(7):
            loaded = np.load(root / "inputs" / f"p{p}.npy", mmap_mode="r")
            rows = []
            derived = []
            for i, s in enumerate(np.split(loaded, 16)):
                report, stats, receipts, extra = inspect_seed(
                    s, p, i, workers, Path(d) / "cpu.so", root / "rtx", root / "a100/out"
                )
                logs.append(report)
                rows.append(stats)
                derived.append(receipts)
                if p == 6:
                    comfort.append(extra[0])
                    alt.append(extra[1])
            ordinary.append(np.stack(rows))
            independent.append(np.stack(derived))
            print("panel", p, "verified", flush=True)
    totals = {name: sum(line[name] for line in logs) for name in logs[0] if name not in ("panel", "seed")}
    assert totals["births"] == 700416 and totals["scheduled"] == 3784310784 and totals["checks"] == 560
    totals["event_bytes_per_gpu"] = totals["scheduled"] * 192
    totals["event_words_per_gpu"] = totals["scheduled"] * 48
    totals["seal"] = sha(root / "protocol.sha256")
    totals["mismatches"] = 0
    save(out / "verification.json", totals)
    table(out / "checks.csv", logs)
    print("PASS", totals, flush=True)
    answer = finalize(out, ordinary, np.stack(comfort), independent, np.stack(alt))
    print("Registered decision", answer)


if __name__ == "__main__":
    review(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())

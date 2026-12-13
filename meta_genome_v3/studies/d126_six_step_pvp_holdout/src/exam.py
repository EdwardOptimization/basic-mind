"""D126 single frozen execution. Every device independently runs the scalar verifier, physical ledger,
all paired prefixes and state captures. The remote returns commitments, totals and witness samples."""

from frame126 import *
from concurrent.futures import ThreadPoolExecutor
import zipfile, resource, traceback

BATCH = (128, 128, 128, 16, 16, 16, 256)
GRAIN = 32


def packed(file, **data):
    # ZIP storing portable .npy members at low compression for streaming compatibility.
    with zipfile.ZipFile(
        file, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as target:
        for name, z in data.items():
            with target.open(name + ".npy", "w", force_zip64=True) as handle:
                np.lib.format.write_array(handle, np.ascontiguousarray(z), allow_pickle=False)


def commitments(pool, *arrays):
    blocks = []
    for x in arrays:
        assert x.flags.c_contiguous
        flattened = x.reshape(x.shape[0] * x.shape[1], -1)
        blocks.extend(flattened[j : j + GRAIN] for j in range(0, len(flattened), GRAIN))
    return np.stack(list(pool.map(fingerprint, blocks))).reshape(len(arrays), -1, 32)


def snapshot_sample(data, first):
    # The first physical world per founder, all solo rows or all three copies of the first rotation.
    birth, tape, states = data
    a = tape[0, :18]
    cut = 6 * int(first)
    limits = (0, cut - 36, cut, a.shape[1] - 36)
    t = np.stack([a[:, j : j + 36] for j in limits], axis=1)
    return dict(selection=t, check=states[0, :18].copy(), ending=birth[0, :18].copy())


def moves(library, tape):
    table = ct.CDLL(str(library)).archive_moves
    table.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    table.restype = None
    result = np.empty((*tape.shape[:3], 2), np.uint32)
    table(tape.ctypes.data, tape.shape[0] * tape.shape[1], tape.shape[2], result.ctypes.data)
    return result


def observe(records):
    return np.sum(records, axis=0, dtype="i8")


def process(settings, path, archive, program, deck, p, i, pool, synthetic=False):
    height = deck.shape[0]
    groups = deck.shape[1]
    assert deck.shape == (height, len(layout(p)), 12)
    width = BATCH[p] if not synthetic else height
    assert height % width == 0
    stem = f"p{p}_{i:02}"
    key = archive / (stem + ".npz")
    full = settings["save_local"]
    if key.exists():
        raise FileExistsError(key)
    parts = []
    proof = None
    if full:
        raw = np.empty((height, groups, len(WINDOWS), len(METRICS)), dtype=np.int32)
        saved = np.empty((height, groups, 968), dtype=np.uint8)
    blends = np.zeros((groups, len(WINDOWS), len(METRICS)), dtype=np.int64)
    timing = []
    for start in range(0, height, width):
        clip = slice(start, start + width)
        intervals = [time.monotonic()]
        rows = deck[clip]
        gpu = run(path / "gpu.so", program, rows)
        intervals.append(time.monotonic())
        ref = run(path / "independent.so", program, rows)
        intervals.append(time.monotonic())
        identical(gpu, ref, (p, i, start))
        del ref
        intervals.append(time.monotonic())
        records = book(path / "ledger.so", rows, gpu)
        intervals.append(time.monotonic())
        blends += observe(records)
        compact = moves(path / "ledger.so", gpu[1])
        parts.append(commitments(pool, rows, *gpu, records, compact))
        if full:
            import zstandard

            with (archive / "raw" / f"{stem}_{start:03}.ticks.zst").open("xb") as stream:
                c = zstandard.ZstdCompressor(level=2, threads=8, write_checksum=True)
                stream.write(c.compress(memoryview(compact)))
            raw[clip] = records
            saved[clip] = gpu[2]
        intervals.append(time.monotonic())
        if not start:
            proof = snapshot_sample(gpu, rows[0, 0, 7])
            if full:
                packed(archive / "raw" / (stem + "_trace.npz"), trace=gpu[1][0, :18])
        del records, gpu, compact
        intervals.append(time.monotonic())
        timing.append(np.diff(intervals).tolist())
    if full:
        eq(blends, observe(raw))
        packed(archive / "raw" / (stem + ".npz"), records=raw, states=saved)
    packed(key, sha=np.stack(parts), sums=blends, **proof)
    return np.sum(timing, axis=0).round(5).tolist()


def build_all(directory):
    directory.mkdir()
    compile_lib(directory, "gpu", "stage126")
    compile_lib(directory, "independent", "stage126")
    compile_lib(directory, "cpu", "ledger126")
    (directory / "cpu.so").rename(directory / "ledger.so")
    used = ct.CDLL(str(directory / "independent.so")).actual_threads()
    if used != int(os.environ["OMP_NUM_THREADS"]):
        raise RuntimeError(("omp", used))
    return used


def verify_source(root, s):
    assert s["stage"] == 126 and s["script"] == "exam.py"
    for loc, h in s["files"].items():
        if sha(root / loc) != h:
            raise ValueError("locked input " + loc)
    assert sorted(
        path.relative_to(root).as_posix()
        for name in ["src", "inputs"]
        for path in (root / name).rglob("*")
        if path.is_file()
    ) == sorted(s["files"])
    assert len(s["order"]) == 112
    assert sorted(s["order"]) == [[p, i] for p in range(7) for i in range(16)]


def memory():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)


def main(root, request, out):
    s = read(root / request)
    verify_source(root, s)
    device = hardware()
    assert s["gpu"] in device[0] and s["save_local"] == ("5080" in device[0])
    build = out / "build"
    if s["save_local"]:
        (out / "raw").mkdir()
    threads = build_all(build)
    if s["save_local"]:
        assert threads == 30
    hashes = min(12, threads)
    runinfo = dict(
        device=device,
        threads=threads,
        hash_workers=hashes,
        client=sha(root / request),
        numpy=np.__version__,
        python=sys.version,
        platform=platform.platform(),
        cxx=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        cuda=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1],
        batch=BATCH,
        grain=GRAIN,
    )
    save(out / "machine.json", runinfo)
    print("Locked executor", runinfo, flush=True)
    folder = root / "inputs"
    genes = np.load(folder / "genes.npy", allow_pickle=False)
    decks = [np.load(folder / f"p{p}.npy", mmap_mode="r", allow_pickle=False) for p in range(7)]
    progress = []
    with ThreadPoolExecutor(hashes) as pool:
        for done, (p, i) in enumerate(s["order"]):
            m = size(p) // 16
            started = time.monotonic()
            row = decks[p][i * m : i * m + m]
            data = process(s, build, out, genes[i], row, p, i, pool)
            elapsed = time.monotonic() - started
            progress.append([p, i, elapsed, memory(), *data])
            print(
                f"verified {done + 1:3d}/112 panel {p} founder {i:2d} seconds {elapsed:.2f} max_rss_GiB {memory():.2f}",
                flush=True,
            )
    verify_source(root, s)
    save(
        out / "complete.json",
        dict(
            completed=len(progress),
            seconds=sum(a[2] for a in progress),
            progress=progress,
            timing=[
                "panel",
                "seed",
                "total",
                "maxRSS",
                "gpu",
                "independent",
                "memcmp",
                "inventory",
                "hash",
                "sample",
            ],
        ),
    )
    print("COMMITTED 112/112, no scores ranked here", flush=True)


if __name__ == "__main__":
    dest = Path(sys.argv[3]).resolve()
    try:
        main(Path(sys.argv[1]).resolve(), sys.argv[2], dest)
    except BaseException:
        (dest / "failure.txt").write_text(traceback.format_exc())
        raise

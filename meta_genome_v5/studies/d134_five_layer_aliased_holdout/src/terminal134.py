"""D134 locked opening. Each physical batch compared locally. Store on RTX host, digest on A100 host."""

from field134 import *
from stream5 import Prefix, WriteLog, compare_batch, attest, STRIPE
from slab5 import Slab
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import platform, resource


def encode(row):
    return json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"


def tape_name(panel, arm):
    return f"{panel}-{arm}.mg5"


def piece_name(panel, arm, lo):
    return f"{panel}-{arm}-{lo:05d}.npz"


def filenames(root, i):
    return root / f"rtx{i}", root / f"cloud{i}" / "out"


def attest_extra(threads, d):
    assert list(d) == ORDERED
    return {name: attest(threads, d[name]) for name in ORDERED[1:]}


def record(panel, key, lo, hi, first, extra, checked, n, p, t):
    assert hi - lo == n
    return dict(
        panel=panel,
        arm=key,
        lo=lo,
        hi=hi,
        births=n * p,
        slots=t * n * p,
        prefix=checked,
        summary=first[0],
        frames=first[1],
        state=first[2],
        **extra,
    )


def counts(d):
    s = d["summary"]

    def l(k):
        return int(s[..., M[k]].sum(dtype="i8"))

    return dict(
        operated=l("ticks"),
        issued=l("steps"),
        deaths=int((s[..., M["dead"]] > 0).sum()),
        recovered=int((d["sensory"][..., 0] > 0).sum()),
        blind_positions=int((d["sensory"][..., 0] > 0).sum()),
    )


def test_locks(key, ids, ch, d):
    s, a, y = d["summary"], d["graph"], d["post"]

    def clean(role, names):
        mask = ids % 10 == ORDER.index(role)
        for k in names.split():
            assert not s[..., M[k]][mask].any(), (role, k)

    clean("unicell", "mitosis join lease queries")
    clean("nosynapse", "join lease rx")
    clean("nonplan", "queries")
    assert not s[..., M["bad"]].any()
    role = ch[:, 2]
    focal = y[np.arange(len(ids)), role, :]
    ri = np.arange(len(ids))
    for name in {
        "unsynapse": "use move enable hop",
        "lone": "birth die bond shear drop use alt origin queries",
        "noplan": "queries pivot",
        "norelay": "enable hop",
        "bill": "pivot",
        "noprune": "die shear drop",
        "noedgeprune": "shear",
        "nocellprune": "die drop",
    }.get(key, "").split():
        assert not focal[:, Y["post_" + name]].any(), (key, name)
    if key == "unsynapse":
        eq(focal[:, Y["post_use"]], 0)
    if key != "mask":
        assert not s[..., M["latewrite"]].any() and not y[..., Y["post_blind"]].any()
    if key != "scramble_tags":
        assert not a[..., H["altered"]].any()
    else:
        eq(s[ri, role, M["swaps"]], focal[:, Y["post_tag"]])
    if key == "mask":
        eq(focal[:, Y["post_visible"]], 0)
        eq(focal[:, Y["post_blind"]], s[ri, role, M["depleted"]] - a[ri, role, H["empty_seen"]])


def process(root, out, panel, kind, meta, genes, tools, memory, workers, pool, submitter, stream, local):
    schedule = read(root, panel, kind)
    gpu, ref, proofs = tools
    actor, shadow = memory
    span = meta["span"]
    p = meta["seats"]
    batch = meta["step"]
    low = meta["lo"]
    high = meta["hi"]
    counts0 = {
        k: 0
        for k in (
            "blocks",
            "births",
            "slots",
            "prefix",
            "operated",
            "issued",
            "deaths",
            "recovered",
            "blind_positions",
        )
    }
    started = time.perf_counter()
    gpu_time = 0
    cpu_time = 0
    clocks = []
    with ExitStack() as context:
        log = (
            {
                arm: context.enter_context(WriteLog(out / "tapes" / tape_name(panel, arm), span, p))
                for arm in arms(panel)
            }
            if local
            else {}
        )
        for lo in range(low, high, batch):
            reference = None
            original = None
            hi = lo + batch
            start = time.perf_counter()
            cuts = schedule["first"][lo:hi]
            assert hi <= high
            for j, key in enumerate(arms(panel)):
                ids, w, ch, until = assignments(panel, schedule, key, lo, hi)
                args = (genes, ids, w, span, ch)
                future = submitter.submit(shadow.play, ref, *args)
                top = actor.play(gpu, *args)
                other = future.result()
                assert ct.CDLL(str(ref)).team() == workers
                gpu_time += top[-1]
                cpu_time += other[-1]
                raw = compare_batch(pool, top, other)
                del other, future
                s, f, b, _ = top
                common = 0
                if j == 0:
                    assert not until.any()
                    reference = Prefix(f, b, int(cuts.max()))
                    original = raw
                elif until.any():
                    assert np.all(until > 0)
                    common = reference.compare(pool, f, b, until)
                    assert common == int(until.sum()) * p
                if key == "mask" and p == 1:
                    assert original == raw
                rows = evidence(proofs, genes, ids, w, ch, cuts, s, f, b)
                test_locks(key, ids, ch, rows)
                if key == "stop":
                    assert not f[32:, np.arange(batch), ch[:, 2], J["baby"]].any()
                aux = attest_extra(pool, rows)
                if local:
                    pack(out / "small" / piece_name(panel, key, lo), **rows)
                    log[key].append(pool, f, b)
                item = record(panel, key, lo, hi, raw, aux, common, batch, p, span)
                stream.write(encode(item))
                stream.flush()
                counts0["blocks"] += 1
                for name in ("births", "slots", "prefix"):
                    counts0[name] += item[name]
                batchinfo = counts(rows)
                batchinfo["blind_positions"] *= span
                for name, value in batchinfo.items():
                    counts0[name] += value
                del s, f, b, top, rows
            del reference, original
            elapsed = time.perf_counter() - start
            clocks.append(round(elapsed, 3))
            if lo == low or hi == high or ((hi - low) // batch) % 2 == 0:
                print(
                    "verified",
                    panel,
                    hi - low,
                    "/",
                    high - low,
                    "positions",
                    counts0["slots"],
                    "seconds",
                    round(time.perf_counter() - started, 1),
                    "peak_KiB",
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    flush=True,
                )
    for name in ("prefix", "births", "slots", "blocks"):
        assert counts0[name] == meta[name]
    return counts0, dict(
        block=clocks,
        gpu=round(gpu_time, 4),
        cpu=round(cpu_time, 4),
        wall=round(time.perf_counter() - started, 3),
    )


def stage(root, request, out, option="digest"):
    root = Path(root).resolve()
    out = Path(out).resolve()
    request = Path(request).resolve()
    assert option in ("digest", "store") and __debug__
    local = option == "store"
    meta = load(request)
    kind = meta["kind"]
    chunk = meta["chunk"]
    assert meta == plan(root, kind, slices(kind)[chunk], chunk)
    card = hardware()
    workers = int(os.environ["OMP_NUM_THREADS"])
    assert workers == (30 if local else 12)
    assert ("5080" if local else "A100") in card[0]
    genes = bank(root, kind)
    if local:
        (out / "small").mkdir()
        (out / "tapes").mkdir()
    start = time.perf_counter()
    trace = out / "blocks.jsonl"
    tools = (build(out, "gpu", "atrium"), build(out, "scalar", "atrium"), suites(out))
    cap = max(seats(panel) * length(panel) * batch(kind, panel) for panel in PANEL)
    memory = [Slab(cap), Slab(cap)]
    memory[0].paint(57)
    memory[1].paint(196)
    detail = {}
    timing = {}
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        ThreadPoolExecutor(max_workers=1) as witness,
        trace.open("x") as fp,
    ):
        for panel in PANEL:
            stats, cost = process(
                root,
                out,
                panel,
                kind,
                meta["panels"][panel],
                genes,
                tools,
                memory,
                workers,
                pool,
                witness,
                fp,
                local,
            )
            detail[panel] = stats
            timing[panel] = cost
    totals = {name: sum(x[name] for x in detail.values()) for name in detail[PANEL[0]]}
    for k, v in meta["total"].items():
        assert totals[k] == v
    elapsed = time.perf_counter() - start
    save(
        out / "evidence.json",
        dict(
            version=VERSION,
            kind=kind,
            chunk=chunk,
            selection=meta["groups"],
            bank=digest(genes),
            request=sha(request),
            blocks=sha(trace),
            roles=list(ORDER),
            labels=LABELS,
            frames=FIELD,
            bytes=BYTES,
            panels=detail,
            total=totals,
            slab=cap,
            stripe=STRIPE,
            card=card,
            omp=workers,
            level=option,
            python=platform.python_version(),
            host=platform.machine(),
            numpy=np.__version__,
            assembly=timing,
            raw_mismatch=0,
            prefix_mismatch=0,
            seconds=round(elapsed, 3),
        ),
    )
    print("done", kind, chunk, round(elapsed, 2), totals, sha(trace), flush=True)


if __name__ == "__main__":
    stage(*sys.argv[1:])

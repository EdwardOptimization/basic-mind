"""One immutable trial. Remote writes compact cross-device digests. Local also writes all event and pool blocks."""

from docket130 import *
from trace130 import measures, compiler, audit_binary, COLUMNS, EXTRA, K, X
from stream4 import Prefix, compare_batch, WriteLog, attest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import platform


def build_all(out):
    return (build(out, "gpu", "relay"), build(out, "scalar", "relay"), (audit_binary(out), compiler(out)))


def encode(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"


def proof(panel, arm, lo, hi, birth, labels, prefix, steps):
    return dict(
        panel=panel,
        arm=arm,
        lo=lo,
        hi=hi,
        births=birth,
        slots=birth * steps,
        prefix=prefix,
        summary=labels[0],
        frames=labels[1],
        state=labels[2],
        bills=labels[3],
        mechanics=labels[4],
    )


def filepart(panel, arm, lo):
    return f"{panel}-{arm}-{lo:05d}.npz"


def tapename(panel, arm):
    return f"{panel}-{arm}.mg4"


def stage(root, out, panel, config, fixture, dna, tools, threads, scheduler, log, local):
    start = time.perf_counter()
    data = read(root, panel, fixture)
    xgpu, xcpu, account = tools
    actual = ct.CDLL(str(xcpu)).team
    names = arms(panel)
    assert list(names) == config["arms"]
    n = len(data["world"])
    p = data["ids"].shape[-1]
    batch = config["step"]
    assert (
        n % batch == 0 and batch == (16 if p == 1 else 24)
        if fixture
        else n % batch == 0 and batch == BATCH[PANEL.index(panel)]
    )
    keep = int(data["prefix"].max())
    t = 24 * HOURS[PANEL.index(panel)]
    units = 0
    splits = 0
    slots = 0
    acted = 0
    charged = 0
    death = 0
    blocks = 0
    with ExitStack() as stack:
        tapes = (
            [stack.enter_context(WriteLog(out / "tapes" / tapename(panel, arm), t, p)) for arm in names]
            if local
            else []
        )
        for lo in range(0, n, batch):
            end = lo + batch
            reference = base = None
            for j, name in enumerate(names):
                ids, world, span, mods, ends, before = planned(panel, data, j, lo, end)
                args = (dna, ids, world, span, mods, True, 1)
                # Both implementations receive the same bytes, never each other's decisions.
                cpu = scheduler.submit(run, xcpu, *args)
                top = run(xgpu, *args)
                independent = cpu.result()
                assert actual() == int(os.environ["OMP_NUM_THREADS"])
                checks = compare_batch(threads, top, independent)
                del independent, cpu
                summary, events, state, dt = top
                tested = 0
                if not j:
                    reference = Prefix(events, state, keep)
                elif before.any():
                    tested = reference.compare(threads, events, state, before)
                    assert tested == int(before.sum() * p)
                book, other = measures(account, summary, events, state, world, mods, ends)
                checks.extend(attest(threads, x) for x in (book, other))
                if not j:
                    base = checks
                if p == 1 and name == "mask":
                    assert base == checks
                if local:
                    pack(out / "small" / filepart(panel, name, lo), summary=summary, book=book, other=other)
                    tapes[j].append(threads, events, state)
                sent = proof(panel, name, lo, end, batch * p, checks, tested, span)
                log.write(encode(sent))
                log.flush()
                blocks += 1
                units += batch * p
                slots += batch * p * span
                splits += tested
                charged += int(summary[..., M["ticks"]].sum())
                acted += int(summary[..., M["steps"]].sum())
                death += int(np.count_nonzero(summary[..., M["dead"]]))
                del top, events, state, book, other, summary
            del reference
            if lo == 0 or end == n or (end // batch) % 4 == 0:
                print(
                    "validated",
                    panel,
                    end,
                    n,
                    "slots",
                    slots,
                    "s",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    assert config["prefix_ticks"] == splits and units == config["births"] and config["ticks"] == slots
    return dict(
        blocks=blocks, prefix=splits, ticks=slots, charged=charged, actions=acted, deaths=death, births=units
    )


def start(root, request, out, option="digest"):
    assert option in ("store", "digest")
    local = option == "store"
    root = Path(root).resolve()
    request = Path(request).resolve()
    out = Path(out).resolve()
    req = load(request)
    assert req["protocol"] == VERSION and tuple(req["order"]) == ORDER
    assert req["fingerprint"] == sha(root / "inputs/programs.npy")
    for name in PANEL:
        assert sha(root / "inputs" / (name + ".npz")) == req["panels"][name]["hash"]
    fixture = req["fixture"]
    dna = bank(root, fixture)
    workers = int(os.environ["OMP_NUM_THREADS"])
    assert 1 <= workers <= 30
    if local and not fixture:
        assert workers == 30
    card = hardware()
    if not fixture:
        assert ("5080" if local else "A100") in card[0]
    if local:
        (out / "small").mkdir()
        (out / "tapes").mkdir()
    start_time = time.perf_counter()
    libs = build_all(out)
    stats = {}
    time_by_name = {}
    sheet = out / "blocks.jsonl"
    with (
        ThreadPoolExecutor(max_workers=workers) as threads,
        ThreadPoolExecutor(max_workers=1) as scheduler,
        sheet.open("x") as handle,
    ):
        for name in PANEL:
            now = time.perf_counter()
            stats[name] = stage(
                root, out, name, req["panels"][name], fixture, dna, libs, threads, scheduler, handle, local
            )
            time_by_name[name] = round(time.perf_counter() - now, 3)
    tota = {k: sum(x[k] for x in stats.values()) for k in stats[PANEL[0]]}
    save(
        out / "evidence.json",
        dict(
            protocol=VERSION,
            schedule=sha(request),
            bank=digest(dna),
            fixture=fixture,
            blocks=sha(sheet),
            panels=stats,
            shape=[METRIC, FIELD, BYTES, COLUMNS, EXTRA],
            total=tota,
            raw_differences=0,
            prefix_differences=0,
            hidden_plate_solo_differences=0,
        ),
    )
    save(
        out / "host.json",
        dict(
            card=card,
            threads=workers,
            local=local,
            python=platform.python_version(),
            numpy=np.__version__,
            elapsed=round(time.perf_counter() - start_time, 3),
            timer=time_by_name,
        ),
    )
    print("complete", card, workers, tota, flush=True)


if __name__ == "__main__":
    start(*sys.argv[1:])

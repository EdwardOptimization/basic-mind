"""Independent inventory, integrity check, and optional complete offline reconstruction of the compact outputs."""

from terminal130 import *
from stream4 import restore, exact, Log
import tempfile
from contextlib import nullcontext


def load_small(out, panel, name, lo):
    with np.load(out / "small" / filepart(panel, name, lo)) as obj:
        assert sorted(obj.files) == ["book", "other", "summary"]
        return tuple(obj[k] for k in ["summary", "book", "other"])


def batches(root, local, remote, mode, workers):
    heavy = mode == "raw"
    assert mode in ("raw", "small")
    spec = load(root / "request.json")
    data = load(local / "evidence.json")
    host = load(local / "host.json")
    fixture = spec["fixture"]
    assert spec["protocol"] == data["protocol"] == VERSION
    assert data["schedule"] == sha(root / "request.json") and data["blocks"] == sha(local / "blocks.jsonl")
    assert data["bank"] == digest(bank(root, fixture))
    assert not any(
        data[k] for k in ("raw_differences", "prefix_differences", "hidden_plate_solo_differences")
    )
    assert data["shape"] == [METRIC, FIELD, BYTES, COLUMNS, EXTRA]
    if not fixture:
        assert "5080" in host["card"][0] and host["threads"] == 30
    assert host["local"]
    assert (local / "evidence.json").read_bytes() == (remote / "evidence.json").read_bytes()
    assert (local / "blocks.jsonl").read_bytes() == (remote / "blocks.jsonl").read_bytes()
    cloud = load(remote / "host.json")
    assert "A100" in cloud["card"][0] and not cloud["local"]
    records = (local / "blocks.jsonl").read_text().splitlines()
    assert len(records) == len(list((local / "small").glob("*.npz"))) == data["total"]["blocks"]
    assert len(list((local / "tapes").glob("*.mg4"))) == sum(len(arms(p)) for p in PANEL)
    ticked = 0
    divided = 0
    depleted = 0
    autopsy = 0
    lines = 0
    actions = 0
    born = 0
    asked = 0
    fall = 0
    records = iter(records)
    elapsed = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool, tempfile.TemporaryDirectory() as tmp:
        if heavy:
            extra = audit_binary(Path(tmp)), compiler(Path(tmp))
        for j, panel in enumerate(PANEL):
            truth = read(root, panel, fixture)
            z = spec["panels"][panel]
            assert sha(root / "inputs" / (panel + ".npz")) == z["hash"]
            step = z["step"]
            n = len(truth["world"])
            p = truth["ids"].shape[-1]
            span = HOURS[j] * 24
            ids = truth["world"][:, 0]
            start = (801 + j if fixture else 410 + j) * 1000000
            eq(ids, np.repeat(np.arange(start, start + n // p), p))
            eq(truth["founder"], np.repeat(np.arange(16), n // 16))
            if p == 6:
                slots = truth["ids"][0].reshape(-1, 6, 6)
                eq(slots // 10, np.broadcast_to(truth["founder"].reshape(-1, 6, 1), slots.shape))
                for r, arm in enumerate(ROLES):
                    code = (slots % 10) == ORDER.index(arm)
                    eq(code.sum(axis=2), 1)
                    eq(code.sum(axis=1), 1)
                    eq(code.argmax(axis=2), (np.broadcast_to(np.arange(6), code.shape[:2]) + r) % 6)
                assert np.all(truth["ids"] == truth["ids"][0])
            with ExitStack() as stack:
                files = []
                for name in arms(panel):
                    log = stack.enter_context(Log(local / "tapes" / tapename(panel, name)))
                    assert (log.seats, log.n, log.t) == (p, p * n, span)
                    files.append(log)
                for lo in range(0, n, step):
                    stop = lo + step
                    ref = None
                    for idx, name in enumerate(arms(panel)):
                        token = json.loads(next(records))
                        layout, w, t, mods, ends, prefix = planned(panel, truth, idx, lo, stop)
                        a, b, c = load_small(local, panel, name, lo)
                        assert (
                            a.shape == (step, p, 44)
                            and a.dtype == "i4"
                            and b.shape == (step, ends.shape[1], p, len(K))
                        )
                        assert c.shape == (*b.shape[:3], len(X))
                        assert not a[..., M["bad"]].any()
                        eq(a[..., 1], np.maximum(0, a[..., 0] - 43200))
                        eq(a[..., M["finalcount"]], 1 + a[..., M["mitosis"]] - a[..., M["pruned"]])
                        eq(a[..., M["dead"]] > 0, a[..., 0] <= 0)
                        eq(a[..., M["think"]], 2 * a[..., M["queries"]])
                        eq(a[..., M["food"]], b[..., K["harvest"]].sum(axis=1))
                        eq(a[..., M["pain"]], b[..., K["penalty"]].sum(axis=1))
                        eq(a[..., M["food"]].sum(axis=-1), b[..., K["even"]].sum(axis=(1, 2)))
                        eq(a[..., M["build"]], a[..., M["paid"]] + a[..., M["subsidy"]])
                        eq(
                            a[..., M["energy"]],
                            43200
                            + a[..., M["food"]]
                            - a[..., M["pain"]]
                            - a[..., M["rent"]]
                            - a[..., M["basal"]]
                            - a[..., M["motion"]]
                            - a[..., M["think"]]
                            - a[..., M["paid"]],
                        )
                        assert not a[layout % 10 == 2, M["mitosis"]].any()
                        if name != "mask":
                            assert not a[..., M["latewrite"]].any()
                        if p == 1:
                            assert not a[..., M["depleted"]].any()
                        if name == "simple":
                            eq(a[..., M["pain"]], 0)
                            eq(a[..., M["plates"]], a[..., M["meals"]])
                        if heavy:
                            f, s = restore(pool, files[idx], lo, stop)
                            assert attest(pool, f) == token["frames"] and attest(pool, s) == token["state"]
                            rec = measures(extra, a, f, s, w, mods, ends)
                            exact(rec[0], b)
                            exact(rec[1], c)
                            if idx == 0:
                                ref = Prefix(f, s, int(truth["prefix"].max()))
                            elif prefix.any():
                                assert token["prefix"] == ref.compare(pool, f, s, prefix)
                            del f, s
                        fp = [
                            attest(pool, a),
                            token["frames"],
                            token["state"],
                            attest(pool, b),
                            attest(pool, c),
                        ]
                        assert all(len(bytes.fromhex(v)) == 32 for v in fp)
                        pass_ticks = int(prefix.sum() * p)
                        wanted = proof(panel, name, lo, stop, p * step, fp, pass_ticks, t)
                        assert token == wanted
                        if idx == 0:
                            baseline = fp
                        if p == 1 and name == "mask":
                            assert baseline == fp
                        ticked += token["slots"]
                        divided += pass_ticks
                        lines += 1
                        depleted += int(a[..., M["depleted"]].sum())
                        autopsy += int((a[..., M["dead"]] > 0).sum())
                        actions += int(a[..., M["steps"]].sum())
                        born += p * step
                        asked += int(a[..., M["ticks"]].sum())
                        fall += int(a[..., M["mitosis"]].sum())
                    del ref
                    if heavy and (stop // step) % 8 == 0:
                        print(
                            "restored",
                            panel,
                            stop,
                            n,
                            "s",
                            round(time.perf_counter() - elapsed, 1),
                            flush=True,
                        )
            print("verified", panel, "blocks", lines, "slots", ticked, flush=True)
    table = dict(
        ticks=ticked,
        prefix=divided,
        blocks=lines,
        deaths=autopsy,
        actions=actions,
        births=born,
        charged=asked,
    )
    assert data["total"] == table and next(records, None) is None
    assert fixture or (born == 557056 and lines == 2032)
    return dict(
        source=sha(local / "evidence.json"),
        fixture=fixture,
        from_all_logs=heavy,
        **table,
        late=depleted,
        mitoses=fall,
        event_ints=64 * ticked,
        memory_bytes=2040 * ticked,
        summary_ints=44 * born,
        raw_bytes=2296 * ticked,
        compressed_bytes=sum(p.stat().st_size for p in (local / "tapes").glob("*.mg4")),
        host=host["card"][0],
        cloud=cloud["card"][0],
        threads=[host["threads"], cloud["threads"]],
        mismatches=0,
    )


def main(root, local, other, mode, output):
    result = batches(Path(root), Path(local), Path(other), mode, int(os.environ.get("OMP_NUM_THREADS", 1)))
    print(result)
    save(output, result)


if __name__ == "__main__":
    main(*sys.argv[1:])

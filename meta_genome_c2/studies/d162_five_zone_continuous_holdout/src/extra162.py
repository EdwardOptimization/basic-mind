"""Sequential conformance extension only. Never changes scores or selects worlds by outcome."""

from final162 import *
import json


def additional(root, temp):
    d, m = deployment(root / "inputs")
    base = json.loads((root / "local/spot.json").read_text())
    reached = sum(v["actual"] for v in base.values())
    evidence = dict(initial=reached, blocks=[], count=0, pre=0)
    if reached >= 50000000:
        evidence.update(total_real=reached, differences=0)
        return evidence
    with ThreadPoolExecutor(3) as pool:
        a = pool.submit(build, temp, "gpu", True)
        b = pool.submit(build, temp, "cpu", True)
        k = pool.submit(raw_comparator, temp)
        run = Runner(a.result(), WIDTH)
        cpu = Runner(b.result(), WIDTH)
        test = k.result()
    for offset in range(3, 96):
        for c in range(16):
            if reached >= 50000000:
                break
            with np.load(
                root / ("local" if c < 10 else "cloud/out") / f"c{c:02}.npz"
            ) as recorded:
                for p in range(7):
                    j, i = plan(c, p, m)
                    j, i = j[offset : offset + 1], i[offset : offset + 1]
                    args = (
                        d,
                        j.reshape(-1, 6),
                        i.reshape(-1, seats(p)),
                        88 * LAPS[p],
                        True,
                    )
                    summary, events, body = run(*args)
                    other, f, b = cpu(*args)
                    equal(summary, other)
                    equal(events, f)
                    equal(body, b)
                    equal(summary, recorded[f"p{p}"][offset].reshape(*summary.shape))
                    pre = prefix_test(test, j, p, events, body)
                    pos = body.size // POOL
                    real = int(np.count_nonzero(events[..., 3]))
                    assert real == int(summary[..., INDEX["ACT"]].sum())
                    reached += real
                    evidence["count"] += pos
                    evidence["pre"] += pre
                    evidence["blocks"].append(
                        [
                            offset,
                            c,
                            p,
                            pos,
                            real,
                            sha(j, i),
                            sha(summary),
                            sha(events, body),
                        ]
                    )
                    del events, body, f, b
            print("supplement", c, reached, flush=True)
        if reached >= 50000000:
            break
    assert reached >= 50000000
    evidence.update(total_real=reached, differences=0)
    return evidence


def validate(root, report):
    d, m = deployment(root / "inputs")
    base = json.loads((root / "local/spot.json").read_text())
    real = sum(v["actual"] for v in base.values())
    assert real == report["initial"] and report["differences"] == 0
    n = prefix = 0
    for num, r in enumerate(report["blocks"]):
        row, c, p, pos, x, input_hash, summary, commit = r
        assert [row, c, p] == [3 + num // 112, num // 7 % 16, num % 7] and len(
            commit
        ) == 64
        if not p:
            assert real < 50000000
        j, i = plan(c, p, m)
        assert input_hash == sha(j[row], i[row])
        assert pos == i[row].size * 88 * LAPS[p]
        with np.load(
            root / ("local" if c < 10 else "cloud/out") / f"c{c:02}.npz"
        ) as data:
            v = data[f"p{p}"][row]
            assert summary == sha(v) and x == int(v[..., INDEX["ACT"]].sum())
        n += pos
        real += x
        prefix += seats(p) * sum(
            j[row, z, 3]
            for z in range(len(arms(p)))
            if (z > 0 and (p != 6 or z != 2) and (p >= 3 or z >= 10))
        )
    assert (
        len(report["blocks"]) % 7 == 0
        and real >= 50000000
        and report["total_real"] == real
        and n == report["count"]
        and n + sum(b["positions"] for b in base.values()) == report["total_positions"]
        and report["pre"] == int(prefix)
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as t:
        info = additional(root, Path(t))
        info["total_positions"] = (
            json.loads((root / "audit.json").read_bytes())["scalar_positions"]
            + info["count"]
        )
        validate(root, info)
        put(root / "supplement.json", info)
        for path in Path(t).glob("*.log"):
            (root / "logs" / ("extra_" + path.name)).write_bytes(path.read_bytes())

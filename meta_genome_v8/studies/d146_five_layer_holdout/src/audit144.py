"""Check digest overlap, ranks and conservation from the compact logs. No extra simulated births."""

from evolve144 import *
import csv


def verify(path):
    local = path / "local"
    cloud = path / "cloud/out"
    cpu = path / "cpu"
    progs = np.zeros((16, 9, NGENE), np.int8)
    rows = []
    checks = {}
    sources = [local, cloud, cpu]
    spec = [
        set(json.loads((path / f).read_text())["lines"])
        for f in ["local.json", "request.json", "audit.json"]
    ]
    assert spec[0] & spec[1] == spec[2] == set(CANARY) and spec[0] | spec[1] == set(
        range(128)
    )
    for src, ks in zip(sources, spec):
        assert {int(f.stem[5:]) for f in src.glob("line_*.npz")} == ks
    by_line = {}
    for src, ks in zip(sources, spec):
        rates = np.loadtxt(src / "rates.csv", delimiter=",", dtype=np.int64)
        assert rates.shape == (len(ks) * T, 6)
        for k in ks:
            r = rates[rates[:, 0] == k]
            equal(r[:, 1], np.arange(T, dtype=np.int64))
            if k in by_line:
                equal(r, by_line[k])
            by_line[k] = r
    for k in range(128):
        c, axis = divmod(k, 8)
        folder = local if k % 32 < 21 else cloud
        name = f"line_{k:03}.npz"
        with np.load(folder / name) as f:
            a = dict(f)
        assert a["pay"].shape == (256, 192) and a["receipt"].shape == (256, 32)
        assert a["steps"].shape == (256, 15) and np.all(a["pay"] >= 0)
        equal(a["pay"].sum(1), a["steps"][:, 0])
        equal(by_line[k][:, 2:], a["steps"][:, [2, 8, 12, 10]])
        if axis == 4:
            assert not a["steps"][:, 12].any()
        assert (a["steps"][:, 2] >= a["steps"][:, 10]).all()
        if k in CANARY:
            for src in sources:
                with np.load(src / name) as b:
                    assert set(a) == set(b.files)
                    for n in b.files:
                        equal(a[n], b[n], (k, src, n))
            checks[k] = sha(a["receipt"])
        if axis != 1:
            equal(a["winner"], a["pay"].argmax(1).astype(np.uint8))
        else:
            for t, y in enumerate(a["pay"]):
                q = ballots(y, c, t, axis)
                assert len(np.unique(q)) == 192 and (y > 0).sum() >= 1
                if (y > 0).sum() > 1:
                    assert not np.any((q == np.arange(N)) & (y > 0))
                assert int(a["winner"][t]) == int(y[q].argmax())
        assert a["pay"].max(1).min() > 0
        equal(a["best"][0], founders(c)[a["winner"][0]])
        assert np.abs(a["best"].astype(int)).max() <= 48
        if axis == 2:
            assert a["steps"][:, 7:11].sum() == 0
        if axis == 3:
            assert a["steps"][:, 8:11].sum() == 0
        if axis == 5:
            assert a["steps"][:, 10].sum() == 0
        progs[c, axis] = a["best"][-1]
        progs[c, 8] = founders(c)[0]
        denom = 240 * W
        rows.append(
            [
                k,
                c,
                AXES[axis],
                folder.name,
                sha(a["receipt"]),
                int(a["winner"][-1]),
                int((a["pay"] > 0).sum(1).min()),
                a["pay"][0].mean() / denom,
                a["pay"][-1].mean() / denom,
                a["pay"][-1, a["winner"][-1]] / denom,
                *a["steps"].sum(0).tolist(),
            ]
        )
    with (path / "development.csv").open("w") as dev:
        wr = csv.writer(dev)
        wr.writerow(
            "axis generation actions formations silent_writes multi_reads formations_per_1000 silent_writes_per_1000 multi_reads_per_1000".split()
        )
        for i in range(8):
            for t, raw in enumerate(sum(by_line[j][..., 2:] for j in range(i, 128, 8))):
                wr.writerow(
                    [AXES[i], t, *raw, *((1000 * raw[1:] / max(raw[0], 1)).round(8))]
                )
    np.save(path / "parents.npy", progs)
    with (path / "lines.csv").open("w") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            "line cluster axis source sha256 winner min_positive initial_R final_R chosen_R total_R time actions calories harm tax deaths_code_sum new edge reads multi silent quietwrite ctx boot".split()
        )
        writer.writerows(rows)
    counts = np.array([x[-15:] for x in rows], np.int64).sum(0)
    report = dict(
        lines=len(rows),
        generations=len(rows) * T,
        births=len(rows) * T * N * W,
        alive_ticks=int(counts[1]),
        actions=int(counts[2]),
        verified_generations=len(CANARY) * 256,
        canaries=checks,
        parents=sha(path / "parents.npy"),
        differences=0,
    )
    put(path / "verify.json", report)
    print(report)
    for axis in range(8):
        vec = np.array([row[7:10] for row in rows[axis::8]])
        print(AXES[axis], np.round(vec.mean(0), 3))


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())

"""Factorial benchmark fixed before any calibration. None of the 15 factors depend on champion DNA."""

from lab10 import *
import tempfile

LENGTH = 48 * 48
COUNT = 1 << 15


def grid():
    rows = np.arange(COUNT, dtype=np.int32)

    def v(k, x, y):
        return np.where((rows >> k) & 1, y, x)

    x = np.zeros((COUNT, NGENE), np.int8)
    # Two expression templates, one forced homogeneous.
    for k in range(6):
        x[:, 8 * k] = v(0, 0, 2 * (-1) ** k)
        x[:, 8 * k + 1 + k] = 8
        x[:, 8 * k + 7] = 18 * (-1) ** k
    x[:, 48] = 18
    x[:, 49] = 6
    x[:, 56] = v(4, -18, 30)
    x[:, 58] = 10
    x[:, 64] = v(5, 14, -2)
    x[:, 67] = v(5, 4, 26)
    x[:, 72] = 12
    x[:, 76] = 9
    x[:, 80] = x[:, 88] = 13
    x[:, 86] = v(6, 0, 11)
    x[:, 95] = v(6, 0, 11)
    x[:, 96] = v(3, -8, 3)
    x[:, 97] = 24
    x[:, 98] = 4
    x[:, 99] = v(3, -32, -8)
    x[:, 100] = 2
    x[:, 103] = v(6, 4, -8)
    x[:, 104] = v(7, 22, -4)
    x[:, 106] = v(1, 0, 19)
    x[:, 107] = v(2, -44, 14)
    x[:, 105] = v(8, -8, 14)
    x[:, 109] = v(10, -21, 25)
    x[:, 110] = v(11, -44, 12)
    for lane in range(4):
        x[:, 112 + lane] = v(9, 1, [39, 23, 13, 7][lane])
        x[:, 116 + lane] = v(12, lane // 2, lane % 2)
    x[:, 101] = v(13, -14, 24)
    x[:, 102] = v(13, -19, 17)
    x[:, 111] = v(14, -48, 16)
    flags = v(0, 4, 0).astype(np.uint32)
    assert np.unique(x, axis=0).shape[0] == COUNT
    return x, flags


def worlds(cluster, stage, s, number):
    j = np.zeros((number, 6), np.int32)
    j[:, 0] = (
        1230000000
        + cluster * 100000
        + stage * 10000
        + (s == 4) * 2000
        + np.arange(number)
    )
    j[:, 1] = np.asarray([0, 1, 1, 2, 2, 2, 3, 4])[np.arange(number) % 8]
    j[:, 5] = -1
    return j


def evaluate(run, genes, flags, ind, c, stage, s):
    n = len(ind)
    w = (24, 512)[stage]
    descriptor = worlds(c, stage, s, w)
    codes = ind.astype(np.uint32) + (flags[ind] << 16)
    foes = [COUNT, COUNT + 3 + (MASK[3] << 16), COUNT + 6]
    digest = hashlib.sha256()
    totals = np.zeros(n, np.int64)
    ticks = 0
    actions = 0
    step = 65536 // n
    for start in range(0, w, step):
        world = descriptor[start : start + step]
        m = len(world)
        j = np.repeat(world, n, 0)
        player = np.empty((m, n, s), np.uint32)
        player[:, :, 0] = codes
        if s == 4:
            player[:, :, 1:] = foes
            for z in range(m):
                player[z] = np.roll(player[z], (z + start) % 4, axis=1)
        ids = player.reshape(-1, s)
        rc = run(genes, j, ids, LENGTH).reshape(m, n, s, 15)
        digest.update(j)
        digest.update(ids)
        digest.update(rc)
        for z in range(m):
            totals += rc[z, :, (start + z) % s, 0]
        ticks += int(rc[:, :, :, 1].sum())
        actions += int(rc[:, :, :, 2].sum())
    return totals, digest.hexdigest(), ticks, actions


def main():
    root, req, out = setup()
    parents = root / "inputs" / "parents.npy"
    assert sha(parents) == req["parents"]
    bank = np.load(parents)
    hand, flags = grid()
    assert sha(hand, flags) == req["table"]
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as target:
        tmp = Path(target)
        run = Runner(build(tmp))
        (out / "build_gpu.log").write_bytes((tmp / "build_gpu.log").read_bytes())
        time.sleep(max(0, req.get("start_epoch", 0) - time.time()))
        print("start", time.time(), flush=True)
        for c in req["clusters"]:
            rec = {}
            rows = np.arange(COUNT, dtype=np.int32)
            pop = np.vstack([hand, bank[c]])
            for stage in [0, 1]:
                for s in [1, 4]:
                    data, digest, ticks, actions = evaluate(
                        run, pop, flags, rows, c, stage, s
                    )
                    rec[f"r{stage}_{s}"] = data
                    rec[f"h{stage}_{s}"] = np.frombuffer(
                        bytes.fromhex(digest), dtype=np.uint8
                    )
                    rec[f"t{stage}_{s}"] = np.array([ticks, actions], np.int64)
                both = rec[f"r{stage}_1"] + rec[f"r{stage}_4"]
                rows = rows[np.lexsort((rows, -both))[: (512, 1)[stage]]]
                rec[f"pick{stage}"] = rows
            np.savez_compressed(out / f"grid_{c:02}.npz", **rec)
            print(
                "cluster",
                c,
                "champion",
                int(rows[0]),
                "seconds",
                round(time.monotonic() - start, 3),
                flush=True,
            )
    put(
        out / "elapsed.json",
        dict(clusters=req["clusters"], seconds=time.monotonic() - start),
    )


if __name__ == "__main__":
    main()

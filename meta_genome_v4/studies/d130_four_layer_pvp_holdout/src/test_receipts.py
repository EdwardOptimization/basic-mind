from receipts import *
import tempfile


def test(lib):
    with tempfile.TemporaryDirectory() as tmp:
        sub = audit_binary(tmp)
        rng = np.random.default_rng(4141)
        genome = draw(rng, 80)
        runs = 0
        for width in [1, 4, 6]:
            n = 48
            layout = meadows(301300000 + width * 100, n, 77)
            ids = rng.integers(0, len(genome), (n, width), dtype="u2")
            turns = np.arange(16, 513, 16, dtype="i4")
            ends = np.tile(turns, (n, 1))
            option = change(n)
            option[:, 0] = 48
            option[:, 2] = np.arange(n) % width
            option[:, 1] = np.resize([1, 2, 4, 8, 16, 32, 64, 128], n)
            option[2::5, 3] = 1
            option[4::7, 3] = 256
            logs, x, y, _ = run(lib, genome, ids, layout, 512, option, True, 1)
            first = receipt(sub, logs, x, y, option, ends, 16)
            second = receipt(sub, logs, x, None, option, ends[:, [-1]].copy(), 16)
            eq(first[:, -1, :, K["restated"]], second[:, -1, :, K["restated"]])
            assert not np.any(second[:, :, 0, K["restated"]] > logs[:, 0, None, 1])
            never = logs[..., M["subsidy"]] == 0
            eq(second[:, 0, :, K["restated"]][never], logs[..., 1][never])
            if width > 1:
                assert (logs[..., M["depleted"]] > 0).any()
            for key in ["y1", "count1", "net", "reads", "cash", "time", "end"]:
                x[0, 0, 0, J[key]] += 1
                try:
                    receipt(sub, logs, x, y, option, ends, 16)
                except ValueError:
                    runs += 1
                else:
                    raise RuntimeError("missing invalid " + key)
                x[0, 0, 0, J[key]] -= 1
            print(
                "seats",
                width,
                "charged",
                int(logs[..., 2].sum()),
                "claims",
                int(logs[..., 16].sum()),
                "late",
                int(logs[..., 17].sum()),
                "deaths",
                int(np.count_nonzero(logs[..., 18])),
            )
            del logs, x, y
        print("caught mismatches", runs, flush=True)


if __name__ == "__main__":
    test(sys.argv[1])

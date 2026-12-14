"""Read-only reproducibility checks against score vectors and paired genome commitments."""

from grid161 import *


def review(p):
    frozen = json.loads((p / "FROZEN.json").read_text())
    for name, digest in frozen["hashes"].items():
        assert sha(p / name) == digest
    weights = np.load(p / "programs.npy")
    parents = np.load(p / "inputs/parents.npy")
    modes = np.load(p / "modes.npy")
    equal(weights[:, :9], parents)
    equal(modes[:, :9], np.broadcast_to(np.asarray(MASK[:9], np.uint32), (16, 9)))
    assert (
        (p / "c2.i8").read_bytes()
        == weights[:, 0].tobytes()
        == (p / "observer/c2.i8").read_bytes()
    )
    hands, flags = grid()
    # Verify the candidate table and allocation against the declared search, not only the winning row.
    assert (
        hands.dtype == np.int8
        and hands.shape == (32768, NGENE)
        and flags.dtype == np.uint32
    )
    assert np.abs(hands.astype(int)).max() <= 48
    assert sha(hands, flags) in (p / "GRID.md").read_text()
    assert set(hands[:, 111]) == {0, 32}
    assert np.array_equal(
        flags,
        (
            np.where(np.arange(len(hands)) % 2, 0, 4)
            | np.where(np.arange(len(hands)) < 16384, 2, 0)
        ),
    )
    for bit in range(15):
        twins = hands[np.arange(32768) ^ (1 << bit)]
        assert np.all((twins != hands).any(1))
    winners = []
    tables = set()
    for c in range(16):
        fn = p / ("local" if c < 10 else "cloud/out") / f"grid_{c:02d}.npz"
        with np.load(fn) as z:
            ids = list(range(32768))
            for rnd, size in enumerate([24, 512]):
                for seats in [1, 4]:
                    w = worlds(c, rnd, seats, size)[:, 0]
                    assert (
                        len(set(w)) == size
                        and w.min() >= 1430000000
                        and w.max() < 1440000000
                    )
                    assert not tables.intersection(w)
                    tables.update(w.tolist())
                for seats in (1, 4):
                    paid = z[f"r{rnd}_{seats}"]
                    assert paid.dtype == np.int64 and np.all(paid >= 0)
                    assert int(paid.max()) <= size * 48 * 600 * 240
                    ticks, actions = map(int, z[f"t{rnd}_{seats}"])
                    assert 0 <= actions <= ticks <= len(ids) * size * seats * 48 * 80
                totals = {
                    g: int(a) + int(b)
                    for g, a, b in zip(ids, z[f"r{rnd}_1"], z[f"r{rnd}_4"], strict=True)
                }
                ids = sorted(ids, key=lambda g: (-totals[g], g))[
                    : (512 if rnd == 0 else 1)
                ]
                assert ids == z[f"pick{rnd}"].tolist()
            winners.append(ids[0])
            equal(weights[c, 9], hands[ids[0]])
            assert modes[c, 9] == flags[ids[0]]
    return dict(
        winners=winners,
        flags=modes[:, 9].tolist(),
        dev_worlds=len(tables),
        rank_disagreements=0,
        hash_disagreements=0,
        freeze=sha(p / "FROZEN.json"),
    )


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]))))

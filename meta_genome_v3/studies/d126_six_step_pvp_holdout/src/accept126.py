"""Final rehearsals, unrelated identifiers and artificial genomes exclusively."""

from review126 import *
from grade126 import decompose, decision, rotate


def threshold():
    # Synthetic formulas with a known sign at every fork.
    rows = []
    for p in range(7):
        cols = 3 if p == 6 else 18 if p >= 3 else 14
        a = np.zeros((16, cols, 18, 80), "i8")
        a[:, 0, 0, 1] = 64
        a[:, 0, 0, 27] = 10
        a[:, :, 2, 3] = 1000
        if p < 6:
            a[:, 0, 2, 38] = 49
            a[:, 2, 2, 38] = 55
            a[:, 0, 0, 3] = 900
            if p < 3:
                a[:, 10, 0, 9] = 1
                a[:, 10, 0, 27] = 9
        rows.append(a)
    x = np.tile([10, 5, 10, 3, 5, 5, 1], (16, 1)).astype("i8")
    values, more = decompose(rows, x)
    stats, measure, rule = decision(values, more)
    assert len(stats) == 17 and len(measure) == 17 * 16
    assert rule["passed_directions"] == 17 and rule["scientific_joint"]
    assert stats[-1]["effect"] == 0.6
    assert stats[0]["effect"] == 1 / 512 and stats[4]["effect"] == 1 / 384
    assert stats[10]["effect"] == 3 and all(z["tails"] == 1 for z in stats)
    rows[4][:, 0, 2, 38] = 50
    values, more = decompose(rows, x)
    assert not more["zero_panels"][4]["under"] and more["zero_panels"][5]["under"]
    for p in range(3):
        rows[p][0, 2, 2, 3] = 0
        rows[p][0, 2, 2, 38] = 0
        rows[p][:, 10, 0, 3] = 904
        rows[p][:, 10, 0, 1] = 64
        rows[p][:, 10, 0, 27] = 10
    x[0, :] = 0
    values, more = decompose(rows, x)
    assert sum(v is None for _, v, _, _ in values) == 3
    end = decision(values, more)[-1]
    assert (
        end["comparisons"]
        and not end["scientific_joint"]
        and not end["apoptosis"]
        and not end["lookahead"]
        and end["branching"]
    )
    print("PASS positive, empty, tie, exact 5%, no matched comfort and damage-only exposure checks")


def pipeline(path):
    local = path / "local"
    cloud = path / "remote"
    local.mkdir()
    cloud.mkdir()
    (local / "raw").mkdir()
    reg = []
    decoded = []
    co = None
    edge = {}
    with ThreadPoolExecutor(12) as pool:
        for p in range(7):
            spec = synthetic(p, BATCH[p], 600000 + 600 * p)
            x = controls(745 + p)
            for folder in [local, cloud]:
                process(dict(save_local=folder == local), path, folder, x, spec, p, 0, pool, True)
            rep, r, c, match = inspect_seed(spec, p, 0, pool, path / "rebuild.so", local, cloud)
            print("PASS batch", p, rep["births"], rep["prefix_pairs"], flush=True)
            if team(p):
                z = rotate(p, r[None].repeat(16, axis=0))[0]
                for k in range(18):
                    eq(z[k], r[(spec[0, :, 8] == k % 6) & (np.arange(108) // 6 % 3 == k // 6)].sum(axis=0))
            reg.append(np.stack([r] * 16))
            decoded.append(np.stack([c] * 16))
            if p == 6:
                co = [np.stack([m] * 16) for m in match]
    # Cloning identical dummy blocks is solely for shape and accounting checks. Scores aren't reported.
    test = path / "format"
    test.mkdir()
    finalize(test, reg, co[0], decoded, co[1])
    print("PASS final summaries, score and independent compact accounting interfaces")


if __name__ == "__main__":
    threshold()
    pipeline(Path(sys.argv[1]).resolve())

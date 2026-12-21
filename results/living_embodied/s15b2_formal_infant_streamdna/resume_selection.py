"""Recovery of the signed run after the advanced indexing failure. See RECOVERY.md."""

from evolve import (
    R,
    F,
    check,
    sign,
    library,
    streams,
    final_jobs,
    components,
    run,
    balanced,
    dev,
)
import time, csv, numpy as np


def main():
    assert __debug__ and not F.exists() and not (R / "selection.npz").exists()
    for name in ("initial", "protocol", "training", "repair"):
        check(name)
    lib = library("./tmp/resume.so")
    pools = []
    for rep in (0, 1):
        with np.load(R / f"training{rep}.npz") as tr:
            pools.append((tr["candidates"], [f"rep{rep}_{t}" for t in tr["tags"]]))
    candidates = np.concatenate([x for x, _ in pools])
    tags = sum([t for _, t in pools], [])
    train_wall = float(list(csv.DictReader((R / "evolution.csv").open()))[-1]["wall_s"])
    t0 = time.monotonic()
    c = components(
        run(lib, streams(8217, 8), final_jobs(len(candidates)), candidates, 330)[0]
    )
    values = balanced(c, 8)
    z = c.reshape(-1, 4, 8, 10)
    assert np.all(z[:, :3, :, :1] == z[:, :1, :, :1]) and np.all(
        z[:, :3, :, 5] == z[:, :1, :, 5]
    )
    h = z[:, :, :, 0][:, [0, 3], :].mean(2)
    up = z[:, :, :, 5][:, [0, 3], :].sum(2)
    assert h.shape == up.shape == (24, 2)
    old = list(csv.reader((R / "selection.interrupted.csv").open()))
    assert len(old) == 3
    for i, row in enumerate(old[1:]):
        assert row[0] == tags[i] and float(row[1]) == values[i]
        assert np.array_equal(np.array(row[2:26], float), h[:, i])
        assert np.array_equal(np.array(row[26:50], float), up[:, i])
        assert np.array_equal(
            np.array(row[-3:], float),
            [z[i, :, :, 7].sum(), z[i, :, :, 8].sum(), z[i, :, :, 3].mean()],
        )
    valid = ((h >= 80) & (up >= 7)).all(1)
    best = int(np.where(valid, values, -np.inf).argmax()) if valid.any() else -1
    with open(R / "selection.csv", "x") as out:
        w = csv.writer(out)
        w.writerow(
            "candidate score quad_health crawler_health quad_up60 crawler_up60 eligible selected upright success read".split()
        )
        for i, t in enumerate(tags):
            w.writerow(
                [
                    t,
                    values[i],
                    *h[i],
                    *up[i],
                    int(valid[i]),
                    int(i == best),
                    z[i, :, :, 7].sum(),
                    z[i, :, :, 8].sum(),
                    z[i, :, :, 3].mean(),
                ]
            )
    with open(R / "selection.npz", "xb") as f:
        np.savez(
            f, c=c, values=values, best=best, wall=train_wall + time.monotonic() - t0
        )
    print("Recovered 96/96 health and upright values, best index", best, flush=True)
    files = [
        "training.sha256",
        "repair.sha256",
        R / "selection.npz",
        R / "selection.csv",
    ]
    if best < 0:
        sign("selection", files)
        raise SystemExit(2)
    with open(F, "xb") as f:
        np.savez(f, g=candidates[best])
    assert F.stat().st_size <= 512 and candidates[best].nbytes == 240
    sign("frozen", [*files, F])
    dev(lib)


if __name__ == "__main__":
    main()

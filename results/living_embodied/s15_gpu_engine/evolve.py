"""200 full generations, no early termination. Checkpoint after every generation."""

import runtime
import time, json, os
import numpy as np
from rollouts import Batch, init
from protocol import PGPE, score, pool, selection


def train():
    pg = PGPE(128)
    t0 = time.monotonic()
    b = Batch(256, 8201)
    path = runtime.ROOT / "raw/train.npz"
    elapsed = 0.0
    records = []
    if path.exists():
        rec = np.load(path)
        for i, c in enumerate(rec["components"]):
            g = pg.ask()
            np.testing.assert_array_equal(g, rec["genes"][i])
            pg.update(score(c))
            row = [rec[k][i] for k in rec.files]
            if row[-2].shape[1] == 6:
                row[-2] = np.pad(row[-2], ((0, 0), (0, 1)))
            records.append(tuple(row))
        elapsed = float(records[-1][-1])
    for gen in range(len(records), 200):
        g = pg.ask()
        c = b.run(g, gen)
        scores = score(c)
        pg.update(scores)
        sec = time.monotonic() - t0 + elapsed
        stats = np.array(
            [
                [
                    r[k]
                    for k in (
                        "worlds",
                        "nacon",
                        "nefc",
                        "overflow",
                        "checks",
                        "nonzero",
                        "solver_limit_worlds",
                    )
                ]
                for r in b.audit
            ]
        )
        records.append((g, c, scores, pg.m.astype("f"), pg.sd.copy(), stats, sec))
        np.savez(
            "tmp/next.npz",
            **dict(
                zip(
                    ("genes", "components", "scores", "centers", "sd", "audit", "wall"),
                    map(np.array, zip(*records)),
                )
            ),
        )
        os.replace("tmp/next.npz", path)
        print(
            gen,
            round(sec, 2),
            round(scores.mean(), 2),
            round(scores.max(), 2),
            int(c[..., 8].sum()),
            stats[:, 2].tolist(),
            flush=True,
        )
    del b
    d = np.load(path)
    candidates, tags = pool(d["centers"], d["genes"], d["scores"])
    b = Batch(len(candidates), 8217)
    t = time.monotonic()
    c = b.run(candidates)
    best, valid, values = selection(c)
    np.savez(
        "raw/selection.npz",
        g=candidates,
        tags=tags,
        components=c,
        valid=valid,
        scores=values,
        best=best,
        wall=time.monotonic() - t,
    )
    open("results/validation_audit.json", "w").write(json.dumps(b.audit))
    print("validation", tags, values, valid, c[..., 0][:, [0, 3]].mean(2), flush=True)
    with runtime.CHAMP.open("xb") as f:
        np.savez(f, g=candidates[best])
    print("frozen", tags[best], values[best])


if __name__ == "__main__":
    init()
    train()

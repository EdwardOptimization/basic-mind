"""Post-stop read-only diagnostic replay of the same 24 x 32 selection lives."""

import tempfile, csv, sys
import numpy as np
from evolve import R, library, streams, final_jobs, run, components, check
from stats import table, save


def main(write):
    for key in ("initial", "analysis", "protocol", "training", "repair", "selection"):
        check(key)
    with np.load(R / "selection.npz") as z:
        assert z["best"] == -1
        expected = z["c"]
    if write:
        assert not (R / "selection_per_seed.csv").exists()
    pools = []
    for k in range(2):
        with np.load(R / f"training{k}.npz") as data:
            pools.append(data["candidates"])
    tags = [z["candidate"] for z in csv.DictReader((R / "selection.csv").open())]
    jobs = final_jobs(24)
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        x, h, t = run(
            library(tmp + "/trace.so"),
            streams(8217, 8),
            jobs,
            np.concatenate(pools),
            330,
            True,
        )
    assert np.array_equal(components(x), expected)
    assert np.all((t > 0) & (t < 0.2))
    n = np.tile(np.repeat([8, 8, 8, 6], 8), 24)[:, None]
    values = {
        "rms": np.sqrt(x[:, :, 15:17].sum(2) / (n * 21)),
        "intact": 50 * x[:, :, 11] / x[:, :, 13],
        "affected": 50 * x[:, :, 12] / x[:, :, 14],
    }
    assert np.ptp(x[:, 270:300, 10:19], axis=1).max() == 0
    lines = []
    for j, (field, idx, _, k) in enumerate(jobs):
        row = expected[j]
        hits = int(x[j, 270:300, 1].sum())
        lines.append(
            dict(
                candidate=tags[k],
                field=["front10", "rear160", "gain03", "mask40"][field],
                seed=8217 + idx % 8,
                health=row[0],
                up60=int(row[5]),
                upright=int(row[7]),
                read=row[3],
                success=int(row[8]),
                captures=hits,
                with_capture=int(row[8] and hits > 0),
                checks=int(row[9]),
                sha256=h[j].tobytes().hex(),
            )
        )
    save("selection_per_seed.csv", table(lines), write)
    group = []
    for rep in range(2):
        for sec in range(330):
            group.append(
                dict(
                    rep=rep,
                    second=sec,
                    **{
                        k: v[384 * rep : 384 * (rep + 1), sec].mean()
                        for k, v in values.items()
                    },
                )
            )
    save("selection_dynamics.csv", table(group), write)
    print("Matched", len(lines), "selection lives. Replay max p99 ms", max(t))


if __name__ == "__main__":
    main(sys.argv[1:] == ["--record"])

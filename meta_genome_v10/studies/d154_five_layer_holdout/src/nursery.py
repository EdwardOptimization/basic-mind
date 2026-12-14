"""No organism decisions. Check the actual list of starts and the space their ecology exposes."""

from pathlib import Path
from evolve152 import field
from grid153 import worlds
import hashlib, json, numpy as np, os, subprocess as sp, tempfile

here = Path(__file__).resolve().parent


def report():
    train = []
    for c in range(16):
        for t in range(256):
            jobs, ids = field(c, t, 0)
            assert np.all(np.sort(ids.reshape(64, 192), axis=1) == np.arange(192))
            job = jobs.reshape(64, 48, 6)
            assert np.all(job[:, 0:1] == job)
            rows = job[:, 0, :2]
            assert np.array_equal(np.bincount(rows[:, 1]), [4, 12, 20, 20, 8])
            if t in (0, 127, 255):
                for axis in range(1, 8):
                    j, index = field(c, t, axis)
                    assert np.array_equal(index, ids) and np.array_equal(
                        j[:, :2], jobs[:, :2]
                    )
            train.append(rows)
    dev = np.concatenate(
        [
            worlds(c, stage, s, n)[:, :2]
            for c in range(16)
            for stage, n in enumerate([24, 512])
            for s in (1, 4)
        ]
    )
    data = np.ascontiguousarray(np.concatenate([*train, dev]), dtype="<u4")
    assert len(np.unique(data[:, 0])) == len(data) == 262144 + 17152 and np.all(
        (data[:, 0] >= 1210000000) & (data[:, 0] < 1240000000)
    )
    with tempfile.TemporaryDirectory() as folder:
        dest = str(Path(folder) / "map")
        sp.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fopenmp",
                str(here / "nursery.cc"),
                "-o",
                dest,
            ],
            check=True,
        )
        binary = sp.check_output(
            [dest], input=data.tobytes(), env=dict(os.environ, OMP_NUM_THREADS="10")
        )
    counts = np.frombuffer(binary, "<u4").reshape(len(data), 27)
    assert np.all(counts[:, -1] == 48)
    result = {
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "reference_sha256": hashlib.sha256(binary).hexdigest(),
    }
    for label, cond in [
        ("training", data[:, 0] < 1230000000),
        ("calibration", data[:, 0] >= 1230000000),
    ]:
        fields = []
        for mode in range(5):
            rows = counts[cond & (data[:, 1] == mode)]
            sums = rows.sum(axis=0).tolist()
            assert sum(sums[18:22]) == sum(sums[22:24]) == 48 * len(rows)
            if mode >= 2:
                assert sum(sums[2:18]) == 48 * len(rows) and min(sums[2:18]) > 0
            fields.append(
                dict(
                    mode=mode,
                    worlds=len(rows),
                    reachable_min=int(rows[:, 0].min()),
                    reachable_max=int(rows[:, 0].max()),
                    mean_distinct_reachable=round(float(rows[:, 0].mean()), 4),
                    mean_on_rich_route=round(float(rows[:, 1].mean()), 4),
                    lengths=sums[2:18],
                    cues=sums[18:22],
                    target=sums[22:24],
                    boundaries=sums[24],
                    changed=sums[25],
                )
            )
        result[label] = fields
    return result


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))

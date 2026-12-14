"""Accounting of D148 mask-frequency changes under the registered mating rule.
Use only archived integer pay and genetic draws. No world calls or new outcomes.
"""

from evolve148 import *
from fractions import Fraction
import csv


def write(path, items):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def split(root, out):
    check = json.loads((root / "logs/ancestry.json").read_text())["population_hash"]
    rec = []
    summary = []
    for line in range(128):
        cluster, axis = divmod(line, 8)
        folder = "local" if line % 32 < 21 else "cloud/out"
        with np.load(root / folder / f"line_{line:03d}.npz") as z:
            totals = z["pay"].astype(np.int64)
        p = founders(cluster)
        h = hashlib.sha256()
        initial = int((p[:, 112:116] == 0).sum())
        a = b = c = Fraction(0)
        positive = 0
        for t in range(T):
            h.update(p)
            if t == T - 1:
                break
            nxt, assign, rewards, rank, chosen, swap, mutation = season(
                p, cluster, t, axis, totals[t]
            )
            n = int((rewards > 0).sum())
            e = min(12, n)
            pool = min(48, n)
            masks = p[:, 112:116]
            null = (masks == 0).sum(1)
            start = int(null.sum())
            expected = int(null[rank[:e]].sum()) + Fraction(
                (N - e) * int(null[rank[:pool]].sum()), pool
            )
            selected = chosen[np.arange(N), swap[:, 28]]
            assert np.array_equal(
                nxt[:, 112:116],
                np.clip(
                    masks[selected].astype(np.int16) + mutation[:, 112:116], -48, 48
                ),
            )
            mixture = int(null[selected].sum())
            final = int((nxt[:, 112:116] == 0).sum())
            a += expected - start
            b += mixture - expected
            c += final - mixture
            positive += expected > start
            p = nxt
        assert h.hexdigest() == check[line]
        assert final - initial == a + b + c
        rec.append(
            dict(
                cluster=cluster,
                axis=AXES[axis],
                start=initial,
                finish=final,
                steps_positive=positive,
                selection_sites=float(a),
                draw_sites=float(b),
                mutation_sites=float(c),
                realized_parent_sites=int(a + b),
                observed_change_sites=final - initial,
            )
        )
    for axis in AXES[:8]:
        rows = [r for r in rec if r["axis"] == axis]
        n = len(rows)

        def pts(key):
            return sum(r[key] for r in rows) * 100 / (4 * N * n)

        summary.append(
            dict(
                axis=axis,
                initial=pts("start"),
                final=pts("finish"),
                selection=pts("selection_sites"),
                sampling=pts("draw_sites"),
                mutation=pts("mutation_sites"),
                parent_draw=pts("realized_parent_sites"),
                net=pts("observed_change_sites"),
                clusters_positive=sum(v["selection_sites"] > 0 for v in rows),
                clusters_increase=sum(v["finish"] > v["start"] for v in rows),
            )
        )
        assert (
            abs(
                summary[-1]["net"]
                - summary[-1]["selection"]
                - summary[-1]["sampling"]
                - summary[-1]["mutation"]
            )
            < 1e-8
        )
    write(out / "selection.csv", summary)
    write(out / "selection_cluster.csv", rec)
    for row in summary:
        print(row)


if __name__ == "__main__":
    split(Path(sys.argv[1]), Path(sys.argv[2]))

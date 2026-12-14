"""D152 genotype census on the recorded main pedigrees. No additional calls to the simulator."""

from evolve152 import founders, season, N, T, W
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np


def traits(g):
    # Counts and raw alleles only. g110 < -32 rules out all writes, irrespective of GRN.
    x = g.astype(np.int64)
    return np.column_stack(
        [
            (x[:, 112:116] == 0).sum(1),
            x[:, 110] < -32,
            x[:, 111] + 48,
            x[:, 64],
            x[:, 97],
            x[:, 110],
            x[:, 107],
            x[:, 109],
        ]
    )


def inspect(path, out):
    expected = json.loads((path / "logs/ancestry.json").read_text())["population_hash"]
    names = [
        "zero_masks",
        "write_impossible",
        "relax_256",
        "motor_bias",
        "novelty",
        "write_bias",
        "gamma_gene",
        "step_gene",
    ]
    records = []
    aggregate = []
    for c in range(16):
        k = c * 8
        with np.load(
            path / ("local" if k % 32 < 21 else "cloud/out") / f"line_{k:03d}.npz"
        ) as z:
            pay = z["pay"].astype(np.int64)
            winners = z["best"]
            stats = z["steps"]
        p = founders(c)
        h = hashlib.sha256()
        for t in range(T):
            h.update(p)
            nxt, assign, credit, order, pa, swap, mut = season(p, c, t, 0, pay[t])
            assert np.array_equal(winners[t], p[order[0]])
            v = traits(p)
            assert np.all((v[:, 2] >= 0) & (v[:, 2] <= 96))
            n = min(48, int(np.sum(pay[t] > 0)))
            keep = min(12, n)
            exp = (v[order[:keep]].sum(0) + (N - keep) * v[order[:n]].mean(0)) / N
            if t != T - 1:
                pool = p.reshape(N, 30, 4)
                child = pool[pa[np.arange(N)[:, None], swap], np.arange(30)].reshape(
                    N, -1
                )
                assert np.array_equal(np.clip(child.astype(int) + mut, -48, 48), nxt)
                realised = traits(child).mean(0)
            for j, name in enumerate(names):
                current = v[:, j].mean()
                if not t:
                    records.append(
                        dict(
                            cluster=c,
                            trait=name,
                            initial=current,
                            selection=0.0,
                            sampling=0.0,
                            mutation=0.0,
                        )
                    )
                summary = records[-len(names) + j] if t else records[-1]
                if t == T - 1:
                    summary.update(final=current, winner=int(v[order[0], j]))
                    assert (
                        abs(
                            summary["initial"]
                            + sum(
                                summary[key]
                                for key in ("selection", "sampling", "mutation")
                            )
                            - current
                        )
                        < 1e-9
                    )
                else:
                    summary["selection"] += exp[j] - current
                    summary["sampling"] += realised[j] - exp[j]
                    summary["mutation"] += traits(nxt)[:, j].mean() - realised[j]
            aggregate.append(
                [
                    c,
                    t,
                    float(pay[t].mean() / (240 * W)),
                    *v.mean(0).tolist(),
                    *v[order[0]].tolist(),
                    *map(int, stats[t, [2, 8, 12, 10]]),
                ]
            )
            p = nxt
        assert h.hexdigest() == expected[k]
    with (out / "pressure.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    with (out / "main_trajectory.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cluster",
                "generation",
                "mean_R",
                *names,
                *("winner_" + k for k in names),
                "actions",
                "edges",
                "writes",
                "dual",
            ]
        )
        w.writerows(aggregate)
    summary = {}
    for name in names:
        rows = [r for r in records if r["trait"] == name]
        summary[name] = {
            k: round(sum(r[k] for r in rows) / 16, 8)
            for k in ["initial", "selection", "sampling", "mutation", "final", "winner"]
        }
        summary[name]["positive_selection_clusters"] = sum(
            int(r["selection"] > 0) for r in rows
        )
    (out / "pressure.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True))

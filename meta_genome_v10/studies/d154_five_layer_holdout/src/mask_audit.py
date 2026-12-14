"""Post-test mask census, no additional worlds. Reproduces D152's population hashes."""

from evolve152 import *
import csv
from collections import Counter
from itertools import product


def reachable(g):
    # Upper bound for any carrier code at fixed motor cell, ANY nonempty incoming set.
    # Treat nonzero projections as independent arbitrary scalar bits. This overcounts actual possibilities.
    weights = [
        (1 + (int(x) & 1)) if g[112 + j] else 0 for j, x in enumerate(g[116:120])
    ]
    return sorted(
        {
            1 + sum(b * w for b, w in zip(bits, weights)) % 4
            for bits in product((0, 1), repeat=4)
        }
    )


def save(f, rows):
    with f.open("w") as x:
        w = csv.DictWriter(x, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(root, out):
    reference = json.loads((root / "logs/ancestry.json").read_text())["population_hash"]
    summaries = []
    samples = []
    segments = []
    clones = []
    for k in range(128):
        c, ax = divmod(k, 8)
        path = root / ("local" if k % 32 < 21 else "cloud/out") / f"line_{k:03d}.npz"
        with np.load(path) as z:
            winners = z["best"]
            pay = z["pay"].astype(np.int64)
        pop = founders(c)
        h = hashlib.sha256()
        for t in range(T):
            h.update(pop)
            next_pop, assign, credit, order, *_ = season(pop, c, t, ax, pay[t])
            assert (pop[order[0]] == winners[t]).all()
            zero = (pop[:, 112:116] == 0).sum(1)
            blank = pop[:, 110] < -32
            eligible = int((credit > 0).sum())
            top = order[: min(12, eligible)]
            summaries.append(
                dict(
                    line=k,
                    cluster=c,
                    axis=AXES[ax],
                    generation=t,
                    genes=N * 4,
                    zeros=int(zero.sum()),
                    alleles_off=int(blank.sum()),
                    max_one_informative=int((zero >= 3).sum()),
                    top_genes=len(top) * 4,
                    top_zero=int(zero[top].sum()),
                    best_zero=int(zero[order[0]]),
                )
            )
            pop = next_pop
        assert h.hexdigest() == reference[k]
        win = winners[-1]
        top = reachable(win)
        clones.append(
            dict(
                cluster=c,
                axis=AXES[ax],
                g110=int(win[110]),
                g112=int(win[112]),
                g113=int(win[113]),
                g114=int(win[114]),
                g115=int(win[115]),
                zeros=int((win[112:116] == 0).sum()),
                weights=" ".join(map(str, 1 + (win[116:120] & 1))),
                upper_slots=len(top),
                slots=" ".join(map(str, top)),
            )
        )
    for ax in AXES[:8]:
        sel = [r for r in summaries if r["axis"] == ax]
        totals = {t: Counter() for t in range(T)}
        for r in sel:
            for name in (
                "genes",
                "zeros",
                "alleles_off",
                "max_one_informative",
                "top_genes",
                "top_zero",
                "best_zero",
            ):
                totals[r["generation"]][name] += r[name]
        for t, y in totals.items():
            samples.append(
                dict(
                    axis=ax,
                    generation=t,
                    **y,
                    pop_zero_fraction=y["zeros"] / y["genes"],
                    top_zero_fraction=y["top_zero"] / y["top_genes"],
                    winner_zero_fraction=y["best_zero"] / 64,
                )
            )
    save(out / "mask_gen.csv", samples)
    save(out / "mask_founders.csv", clones)
    save(out / "mask_lines.csv", summaries)
    print(
        "128 histories, 32768 population generations. All population digests match. No simulations."
    )
    for x in samples:
        if x["generation"] in (0, 15, 63, 127, 191, 255) and (
            x["axis"] == "main" or x["generation"] == 255
        ):
            print(
                x["axis"],
                x["generation"],
                x["zeros"],
                x["top_zero"],
                x["best_zero"],
                x["alleles_off"],
                x["max_one_informative"],
            )


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))

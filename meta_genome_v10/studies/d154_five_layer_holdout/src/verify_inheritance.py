"""Recreate only the genetic ledger from integer energy sums. No trial simulation."""

from lab10 import *
from evolve152 import founders, N, T


def check(path):
    digests = []
    for k in range(128):
        file = path / ("local" if k % 32 < 21 else "cloud/out") / f"line_{k:03d}.npz"
        cluster, axis = divmod(k, 8)

        def rng(t, wire):
            return np.random.default_rng([152, 90127, cluster, t, wire])

        with np.load(file) as a:
            paid = a["pay"].astype(np.int64)
            winners = a["winner"]
            elite = a["best"]
        population = founders(cluster)
        h = hashlib.sha256()
        for t in range(T):
            rewards = paid[t].copy()
            eligible = np.where(rewards > 0)[0]
            if axis == 1 and len(eligible) > 1:
                rng(t, 3).shuffle(eligible)
                rewards[eligible] = paid[t, np.r_[eligible[-1], eligible[:-1]]]
            ranking = np.lexsort((np.arange(N), -rewards))
            assert ranking[0] == winners[t] and rewards[ranking[0]] > 0
            equal(population[ranking[0]], elite[t], (k, t))
            h.update(population)
            if t + 1 == T:
                break
            r = rng(t, 4)
            ix = ranking[r.integers(min(len(eligible), 48), size=(N, 2))]
            assert np.all(paid[t, ix] > 0)
            which = r.integers(2, size=(N, NGENE // 4), dtype=np.uint8)
            random = r.integers(256, size=population.shape, dtype=np.int16)
            amount = r.integers(-24, 25, size=population.shape, dtype=np.int16)
            level = 1 if t >= 208 else 3 if t >= 128 else 6
            delta = np.where(
                random >= 16 + level,
                0,
                np.where(random < level, amount, np.where(amount < 0, -1, 1)),
            )
            offspring = population.view("V4")[
                ix[np.arange(N)[:, None], which], np.arange(NGENE // 4)
            ].view("i1")
            child = np.clip(offspring + delta, -48, 48).astype("i1")
            kept = min(12, len(eligible))
            child[:kept] = population[ranking[:kept]]
            population = child
        digests.append(h.hexdigest())
    print(
        json.dumps(
            dict(
                simulated_births=0,
                champion_rows=T * 128,
                disagreements=0,
                population_hash=digests,
            )
        )
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))

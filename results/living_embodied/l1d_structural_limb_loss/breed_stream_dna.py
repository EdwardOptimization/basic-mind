from postnatal_dna import *
import csv


def fitness(job):
    seed, p = job
    r = np.random.default_rng(seed)
    dead = tuple(r.choice(8, r.integers(2, 5), replace=False))
    a = Stream(seed, 0.001, 0.22, 0.85, p)
    q = Quad(seed)
    x = q.reset()
    score = 0
    gate = Gate()
    for i in range(1700):
        u = a.act(x, gate.active)
        y, v, c = q.step(u, dead if i >= 200 else (), audit=False)
        assert abs(q.d.time - (i + 1) * 0.02) < 1e-7 and np.isfinite(y).all(), (
            seed,
            dead,
            i,
        )
        if gate.active:
            a.learn(x, u, v, y)
        gate.observe(x, u, y)
        x = y
        if i >= 200:
            score += v + 0.2 * (y[24] > 0.7)
    return score / 1500


if __name__ == "__main__":
    r = np.random.default_rng(197)
    p = r.normal(0, 0.18, 242).astype("f")
    with mp.Pool(5) as pool, open("results/breeding_curve.csv", "w") as out:
        w = csv.writer(out)
        w.writerow(["generation", "candidate", "fitness", "selected"])
        for g in range(4):
            pop = [p] + [(p + r.normal(0, 0.24, 242)).astype("f") for _ in range(4)]
            scores = np.mean(
                np.reshape(
                    pool.map(
                        fitness,
                        [(s, c) for c in pop for s in range(501, 517)],
                        chunksize=1,
                    ),
                    (5, 16),
                ),
                1,
            )
            p = pop[scores.argmax()]
            for i, t in enumerate(scores):
                w.writerow([g, i, t, int(i == scores.argmax())])
            out.flush()
    torch.save(torch.from_numpy(p), "raw/stream_dna.pt")

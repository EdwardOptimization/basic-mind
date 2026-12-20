from run_g2 import *
import models


def trial(arg):
    k, m, lr, b, s = arg
    models.RECRUIT, models.REST = [(0.009, 0.28), (0.006, 0.20)][k]
    if m == 3:
        models.ADAM = lr
    elif m < 2:
        models.RATE = lr
    z = rollout(b, m, s)
    return [
        k,
        m,
        lr,
        b,
        s,
        float(z["error"][3900:4500].mean() * (1 if b else 2)),
        int((z["gate"][4499] >= 0.5).sum()),
        float(z["sleep"][:4500].mean()),
        int((z["gate"][7499] >= 0.5).sum()),
    ]


def select(rows):
    def score(k, m, r):
        group = [x for x in rows if x[:3] == [k, m, r]]
        return float(np.mean([x[5] + 0.25 * max(0, x[6] - 3) for x in group]))

    def pick(k):
        return [min(grid, key=lambda r: score(k, m, r)) for m, grid in grids.items()]

    k = min(range(2), key=lambda k: sum(score(k, m, r) for m, r in zip(grids, pick(k))))
    return [pick(k)[-1], pick(k)[0], *[(0.009, 0.28), (0.006, 0.20)][k]]


grids = {0: [0.0004, 0.0015, 0.005], 2: [0], 3: [0.0003, 0.001, 0.003]}
if __name__ == "__main__":
    with mp.get_context("fork").Pool(14) as pool:
        rows = list(
            pool.imap_unordered(
                trial,
                [
                    (k, m, r, b, s)
                    for k in range(2)
                    for m, grid in grids.items()
                    for r in grid
                    for b in range(2)
                    for s in (1, 2)
                ],
            )
        )
    Path("results/dev.json").write_text(json.dumps(sorted(rows)))
    print(select(rows))

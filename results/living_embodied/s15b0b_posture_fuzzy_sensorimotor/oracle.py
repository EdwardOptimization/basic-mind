from engine import Engine, oracle_fields, fields, R, np


def candidate(rng, parent, sigma):
    # Exchangeable local random coefficients, smoothed only around the sensory circle.
    t = np.zeros(170)
    t[:2] = (
        rng.uniform([0.65, 0.75], [2.25, 1.25])
        if parent is None
        else rng.normal(0, 0.09, 2)
    )
    w = t[2:].reshape(8, 21)
    a = rng.normal(size=(8, 8, 2))
    a = (
        a
        + 0.65 * (np.roll(a, 1, 1) + np.roll(a, -1, 1))
        + 0.42 * rng.normal(size=(8, 1, 2))
    ) / 1.42
    w[:, :16] = sigma * a.reshape(8, 16)
    w[:, 16:] = sigma * 0.40 * rng.normal(size=(8, 5))
    if parent is not None:
        t += parent
        t[:2] = t[:2].clip([0.4, 0.55], [3, 1.6])
    return t


def evaluate(e, f, pool, seconds, ns):
    jobs = [(f, s, -1, i) for i in range(len(pool)) for s in range(8001, 8001 + ns)]
    z = e.run(jobs, seconds, np.array(pool))
    x = z["rows"].reshape(len(pool), ns, seconds, 48)
    a = np.stack(
        (x[:, :, :, 0].mean(2) * 20, x[:, :, :, 2].min(2), x[:, :, :, 1].sum(2)),
        axis=-1,
    )
    return a, z["p99"].max()


def rank(x, healthy=False):
    v, u, _ = x.T
    ok = int(((v >= 40) & (u > 0)).sum())
    robust = np.minimum(v, 135).mean() + 0.30 * v.min() + 25 * u.mean()
    if healthy:
        return (int((u > 0).sum()), ok, robust)
    return (ok, int((u > 0).sum()), robust)


def search(e):
    out = {}
    winners = []
    maxms = 0
    for f in oracle_fields:
        rng = np.random.default_rng(507100 + f)
        champions = []
        history = []
        finals = []
        scores = []
        for batch in range(4):
            elite = [] if not champions else [champions[0][1]]
            archive = []
            for gen in range(6):
                pop = []
                for i in range(24):
                    if not elite or i < 3:
                        p = None
                        sigma = rng.uniform(0.22, 0.80)
                    else:
                        p = elite[int(rng.integers(len(elite)))]
                        sigma = rng.uniform(0.045, 0.25) * (1 - 0.105 * gen)
                    pop.append(candidate(rng, p, sigma))
                a, ms = evaluate(e, f, pop, 15, 4)
                maxms = max(ms, maxms)
                history.append(a)
                archive.extend((rank(x), p) for x, p in zip(a, pop))
                archive.sort(key=lambda v: v[0], reverse=True)
                elite = [v[1] for v in archive[:4]]
            pool = [v[1] for v in archive[:6]]
            a, ms = evaluate(e, f, pool, 30, 8)
            maxms = max(ms, maxms)
            finals.extend(pool)
            scores.extend(a)
            champions.extend((rank(x, f >= 5), p) for x, p in zip(a, pool))
            champions.sort(key=lambda v: v[0], reverse=True)
            print(fields[f], batch + 1, champions[0][0], flush=True)
            if champions[0][0][:2] == (8, 8):
                break
        out["screen" + str(f)] = np.array(history)
        out["final" + str(f)] = np.array(finals)
        out["score" + str(f)] = np.array(scores)
        winners.append(champions[0][1])
    out["theta"] = np.array(winners)
    out["maxms"] = np.array(maxms)
    return out


def record(e, out):
    jobs = [
        (f, s, -1, i) for i, f in enumerate(oracle_fields) for s in range(8001, 8009)
    ]
    return e.run(jobs, 30, out["theta"], record=True)


def passed(z):
    x = z["rows"]
    u = (x[:, :, 2].min(1) > 0).reshape(6, 8)
    ok = u & (x[:, :, 0].mean(1).reshape(6, 8) * 20 >= 40)
    print("upright", u.sum(1), "passed", ok.sum(1), flush=True)
    return ok[:4].sum() >= 26 and u[4:].sum(1).min() >= 7


if __name__ == "__main__":
    assert __debug__ and not (R / "search.npz").exists()
    e = Engine("./.work/main.so")
    out = search(e)
    np.savez_compressed(R / "search.npz", **out)
    z = record(e, out)
    np.savez_compressed(R / "oracle_raw.npz", **z)
    if passed(z):
        print("GO")
    else:
        print("STOP")

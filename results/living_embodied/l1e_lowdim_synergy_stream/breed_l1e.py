from common import *
from synergy_stream import Stream
from multiprocessing import Pool
import csv


def fit(arg):
    s, dna = arg
    q = Quad(s)
    x = q.reset()
    n = 2000
    noise, f = weather(s, n + 3000)
    dead = tuple(np.random.default_rng(s).choice(8, 2, replace=False))
    gate = Gate(8)
    agent = Stream(8, 128, basis_load(), s, dna=dna)
    score = 0
    awake = 0
    for i in range(n):
        agent.tick()
        a = x + noise[3000 + i]
        h, y = net(a)
        on = gate.check(a)
        u = agent.act(h, y) if on else np.tanh(y)
        gate.predict(a, u)
        x, v, _ = q.step(u, dead, f[3000 + i], False)
        if on:
            agent.update(v)
            awake += 1
        score += v + 0.2 * (x[24] > 0.7)
    return score / n, awake


if __name__ == "__main__":
    r = np.random.default_rng(74)
    p = r.normal(size=224).astype("f") * 0.18
    with Pool(10) as pool, open("results/breeding_curve.csv", "w") as file:
        log = csv.writer(file)
        log.writerow(["round", "candidate", "score", "active_steps", "selected"])
        for g in range(4):
            pop = [p] + [
                p + 0.14 * r.standard_normal(224).astype("f") for i in range(4)
            ]
            a = (
                np.array(
                    pool.map(
                        fit,
                        [(s, w) for w in pop for s in range(501 + 4 * g, 505 + 4 * g)],
                    )
                )
                .reshape(5, 4, 2)
                .mean(1)
            )
            k = a[:, 0].argmax()
            p = pop[k]
            for i, b in enumerate(a):
                log.writerow([g, i, *b, int(i == k)])
            file.flush()
    torch.save(torch.from_numpy(p), "raw/stream_dna.pt")

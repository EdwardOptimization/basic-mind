from postnatal_dna import *


def trial(args):
    s, dead, params = args
    q = Quad(s)
    x = q.reset()
    n, F = noise(s)
    gate = Gate()
    a = Stream(s, *params)
    R = []
    on = []
    for i in range(16500):
        x = x + n[i]
        on.append(gate.active)
        u = a.act(x, gate.active)
        y, v, c = q.step(u, dead if 3000 <= i < 15000 else (), F[i], False)
        if gate.active:
            a.learn(x, u, v, y + n[i + 1])
        gate.observe(x, u, y + n[i + 1])
        x = y
        R.append(v)
    return np.round(
        [
            np.mean(R[3000:4000]) * 1000,
            np.mean(R[3000:15000]) * 1000,
            np.mean(R[12000:15000]) * 1000,
            sum(on[:3000]),
            sum(on[3000:15000]),
            sum(on[15000:]),
        ],
        1,
    )


if __name__ == "__main__":
    with mp.Pool(10) as p:
        jobs = [
            (s, d, (l, sig, 0.94))
            for d in [(1, 3), (0, 1), (1, 3, 5, 7)]
            for l in [0.002, 0.006, 0.01]
            for sig in [0.23, 0.45]
            for s in [1, 2]
        ]
        for j, v in zip(jobs, p.imap(trial, jobs)):
            print(j, v, flush=True)

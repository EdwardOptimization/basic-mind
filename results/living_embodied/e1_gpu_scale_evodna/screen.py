from isolate import guard

guard()
from sim import *
from policy import scores


# Use full exogenous schedules; only eliminate on irrevocably failed constraints.
def prefix(dna, seed, t, ctx):
    wx, goals, noise = ctx
    a = np.empty((len(dna), 1, 20))
    g = dna.astype("d")
    cfg = np.array([[10.0, 1.0, 1.0]])
    lib.batch(
        len(g),
        1,
        t,
        13500,
        15000,
        ptr(wx),
        ptr(goals),
        ct.c_void_p(noise.ctypes.data),
        ptr(cfg),
        ptr(g),
        0,
        ptr(a),
        None,
    )
    return a[:, 0]


def safe(a):
    return (a[:, [1, 2, 3, 10, 11, 18]] == 0).all(1)


def audit_screen():
    r = np.random.default_rng(2128)
    center = np.load("raw/generations/v160.npz")["center"]
    four = weather([4], 16500)
    six = weather([6], 16500)
    both = weather([4, 6], 16500)
    for iteration in range(8):
        Z = center + r.normal(0, 0.18, (1024, 52))
        Z[:, :17] = r.normal(0, 1.9, (len(Z), 17))
        Z[:, 3] += 1.2
        Z[:, 5] += 1
        Z[:, 4] -= 0.5
        Z[:, 7] += 2.0
        Z[:, 10] += 1.8
        Z[:, 11:13] += 1
        d = decode(Z)
        b = prefix(d, 6, 1500, six)
        j = np.where(safe(b))[0]
        a = prefix(d[j], 4, 3300, four)
        k = j[safe(a)]
        metrics = run(d[k], [4, 6], data=both) if len(k) else np.empty((0, 2, 20))
        print(iteration, len(j), len(k), np.isfinite(scores(metrics)).sum(), flush=True)
        np.savez(f"raw/filter{iteration}.npz", Z=Z, b=b, a=a, j=j, k=k, metrics=metrics)


if __name__ == "__main__":
    audit_screen()

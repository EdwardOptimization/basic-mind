"""Domain-free numerical checks, with a second construction using sums of signed subsets."""

from pairs4 import *
import collections


def second(x):
    counts = collections.Counter({0: 1})
    for a in x:
        nxt = collections.Counter()
        for s, c in counts.items():
            nxt[s - a] += c
            nxt[s + a] += c
        counts = nxt
    return sum(c for s, c in counts.items() if s >= sum(x))


def verify(k, rep, key, j):
    engine = ClusterSample(k, rep, key, j)
    ind = np.random.default_rng(key).choice(k, size=(rep, k), replace=True)
    examples = [
        [0] * k,
        [1] * k,
        [-1] * k,
        [1] + [0] * (k - 1),
        [((-1) ** t) * t for t in range(k)],
        [((-1) ** t) * (3 ** (t % 11)) for t in range(k)],
        [1000000000001 if t % 3 == 0 else -1000000000000 for t in range(k)],
    ]
    for i, v in enumerate(examples):
        actual = engine.test(v, 60 * k)
        assert actual["p_ge"] == second(v)
        if i == 0:
            assert actual["p"] == 1 and not actual["passes"]
        if i == 1:
            assert actual["p_ge"] == 1 and actual["passes"] == (20 * j <= 2**k)
        if i == 3:
            assert actual["p"] == 0.5 and not actual["passes"]
        sample = np.take(np.asarray(v, dtype="i8"), ind).sum(axis=1)
        assert actual["bootstrap_hash"] == hashlib.sha256(sample.tobytes()).hexdigest()
        expected = np.quantile(sample, 0.05 / j, method="linear") / (60 * k * k)
        assert math.isclose(actual["lower"], expected, rel_tol=1e-12, abs_tol=1e-13)
        assert actual["positive"] + actual["zero"] + actual["negative"] == k
    for v in [[1] * max(0, k - 1), [1.5] * k, [2**62] * k]:
        try:
            engine.test(v, 1)
        except (ValueError, OverflowError):
            pass
        else:
            raise RuntimeError("bad input")
    print(k, rep, key, j, len(examples), "vectors matched", engine.index_hash)


if __name__ == "__main__":
    for n in range(-13, 14):
        for d in range(1, 12):
            for u in (1, 10**9):
                assert nearest(n, d, u) == round(Fraction(n * u, d))
    try:
        nearest(0, 0)
    except ValueError:
        pass
    else:
        raise RuntimeError("empty")
    verify(6, 250, 0, 1)
    verify(12, 10000, 719, 4)
    verify(16, 200000, 130417, 22)

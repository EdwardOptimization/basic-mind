"""Integer paired inference. No simulator, program, environment or data-loading paths."""

import numpy as np
from functools import lru_cache
from fractions import Fraction

ONE = 1_000_000_000
N = 16
DRAWS = 200_000
FAMILY = 17
ALPHA = 0.05 / FAMILY
SEED = 126013


def rounded(n, d):
    """Nearest multiple of 10^-9. Exact halfway cases go to the even integer."""
    if not isinstance(n, (int, np.integer)) or not isinstance(d, (int, np.integer)):
        raise TypeError
    if d <= 0:
        raise ValueError("zero exposure")
    q, r = divmod(abs(int(n)) * ONE, int(d))
    return (-1 if n < 0 else 1) * (q + int(2 * r > d or (2 * r == d and q % 2 == 1)))


def ratio(x, n):
    x = np.asarray(x)
    n = np.asarray(n)
    if x.shape != n.shape:
        raise ValueError("unmatched denominator")
    return np.asarray([rounded(a, b) for a, b in zip(x.flat, n.flat)], dtype="i8").reshape(x.shape)


@lru_cache(maxsize=1)
def design():
    indices = np.arange(2**N, dtype="i8")[:, None]
    signs = 1 - 2 * ((indices >> np.arange(N)) & 1)
    sample = np.random.default_rng(SEED).integers(0, N, size=(DRAWS, N))
    counts = np.zeros((DRAWS, N), dtype="i8")
    rows = np.arange(DRAWS)
    for k in range(N):
        counts[rows, sample[:, k]] += 1
    signs.flags.writeable = False
    counts.flags.writeable = False
    return signs, counts


def test_effect(deltas, unit):
    values = np.asarray(deltas)
    if values.shape != (N,) or values.dtype.kind != "i":
        raise ValueError("sixteen signed integer blocks required")
    if type(unit) is not int or unit <= 0:
        raise ValueError("common positive unit required")
    if max(abs(int(x)) for x in values) >= (1 << 62) // N:
        raise OverflowError
    values = values.astype("i8")
    signs, counts = design()
    observed = int(values.sum())
    tails = int(np.count_nonzero(signs @ values >= observed))
    p = tails / 2**N
    p_adjust = min(1.0, FAMILY * p)
    totals = counts @ values
    low = float(np.quantile(totals, ALPHA, method="linear") / (N * unit))
    return dict(
        effect=observed / (N * unit),
        lower=low,
        tails=tails,
        p=p,
        adjusted=p_adjust,
        wins=int((values > 0).sum()),
        ties=int((values == 0).sum()),
        losses=int((values < 0).sum()),
        passes=bool(observed > 0 and low > 0 and p_adjust <= 0.05),
    )


def independent(deltas, unit):
    """Second enumeration by subset sums, explicit sample rows and exact rational interpolation."""
    cells = [int(x) for x in deltas]
    assert len(cells) == 16 and type(unit) is int
    mass = [0]
    for v in cells:
        mass += [s + v for s in mass]
    hits = sum(z <= 0 for z in mass)
    r = np.random.default_rng(126013)
    x = np.array(cells, dtype="i8")
    points = []
    for _ in range(20):
        pick = r.integers(16, size=(10000, 16))
        points.append(x[pick].sum(axis=1))
    data = np.sort(np.concatenate(points))
    j, a = divmod(199999, 340)
    lower = Fraction((340 - a) * int(data[j]) + a * int(data[j + 1]), 340 * 16 * unit)
    return hits, float(lower), bool(sum(cells) > 0 and lower > 0 and hits * 340 <= 65536)


if __name__ == "__main__":
    assert rounded(1, 2_000_000_000) == 0 and rounded(-3, 2_000_000_000) == -2
    assert rounded(5, 2_000_000_000) == 2 and rounded(5, 3) == 1666666667
    try:
        rounded(3, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("missing denominator")
    fixtures = [
        np.zeros(16, "i8"),
        np.ones(16, "i8"),
        np.arange(-8, 8),
        -np.ones(16, "i8"),
        np.r_[1, np.zeros(15, "i8")],
        np.arange(16) * 1_000_000_000,
        np.random.default_rng(13).integers(-500_000_000, 1_000_000_000, 16),
    ]
    for data in fixtures:
        a = test_effect(data, 2500)
        n, lo, p = independent(data, 2500)
        assert a["tails"] == n and abs(a["lower"] - lo) < 1e-9 and a["passes"] == p
    assert test_effect(fixtures[0], 1)["tails"] == 65536
    assert test_effect(fixtures[1], 1)["tails"] == 1
    assert test_effect(fixtures[4], 1)["tails"] == 32768
    print(
        "PASS 7 synthetic paired contrasts, ties, sign counts, exact one-sided quantile and missing denominators"
    )

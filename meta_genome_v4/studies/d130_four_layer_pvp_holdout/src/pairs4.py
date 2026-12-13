"""Paired-cluster arithmetic with integer sign comparisons and exact quantile interpolation.

Inputs are signed integer contrasts on a common scale, already reduced to one row
per independent cluster. No landscape, episode, program or sampling logic belongs here.
"""

from fractions import Fraction
import hashlib
import math
import numpy as np


def nearest(numerator, denominator, units=10**9):
    a, b = int(numerator), int(denominator)
    if b <= 0:
        raise ValueError("positive denominator required")
    sign = -1 if a < 0 else 1
    q, r = divmod(abs(a) * int(units), b)
    if r + r > b or r + r == b and q % 2:
        q += 1
    return sign * q


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).view("u1")).hexdigest()


class ClusterSample:
    def __init__(self, n, replicates, seed, family, alpha=Fraction(1, 20)):
        if not (
            1 <= n <= 20 and replicates > 1 and family >= 1 and 0 < alpha < 1 and isinstance(alpha, Fraction)
        ):
            raise ValueError("sample configuration")
        self.n = n
        self.nrep = replicates
        self.family = family
        self.seed = seed
        self.alpha = alpha
        self.rank = alpha * (replicates - 1) / family
        draw = np.random.default_rng(seed).integers(0, n, size=(replicates, n), dtype="<i8")
        self.index_hash = _sha(draw)
        weights = np.zeros((replicates, n), dtype="<i8")
        np.add.at(weights, (np.arange(replicates)[:, None], draw), 1)
        assert np.all(weights.sum(axis=1) == n)
        self.weights = weights
        self.codes = 2 * ((np.arange(2**n, dtype="<i8")[:, None] >> np.arange(n)) & 1) - 1
        self.weights.setflags(write=False)
        self.codes.setflags(write=False)

    def test(self, values, denominator):
        if not isinstance(denominator, (int, np.integer)) or denominator <= 0:
            raise ValueError("common scale")
        if len(values) != self.n or any(not isinstance(x, (int, np.integer)) for x in values):
            raise ValueError("integer cluster vector")
        if max(abs(int(x)) for x in values) > np.iinfo("i8").max // self.n:
            raise OverflowError("integer sum")
        v = np.array(values, dtype="<i8")
        scale = int(denominator) * self.n
        signs = self.codes @ v
        total = int(sum(map(int, values)))
        assert int(signs[-1]) == total and int(signs[0]) == -total
        ge = int(np.count_nonzero(signs >= total))
        assert 0 < ge <= len(signs)
        p = Fraction(ge, len(signs))
        adjusted = min(Fraction(1), self.family * p)
        idx = math.floor(self.rank)
        samples = self.weights @ v
        proof = _sha(samples)
        samples.partition((idx, idx + 1))
        lo, hi = int(samples[idx]), int(samples[idx + 1])
        lower = (Fraction(lo) + (hi - lo) * (self.rank - idx)) / scale
        center = Fraction(total, scale)
        return dict(
            n=self.n,
            family=self.family,
            replicates=self.nrep,
            index_sha256=self.index_hash,
            scale=int(denominator),
            raw=v.tolist(),
            sum=total,
            mean=float(center),
            mean_exact=str(center),
            p_ge=ge,
            p_denominator=len(signs),
            p=float(p),
            p_corrected=float(adjusted),
            bootstrap_hash=proof,
            rank=str(self.rank),
            neighbors=[lo, hi],
            lower=float(lower),
            lower_exact=str(lower),
            positive=int(np.sum(v > 0)),
            zero=int(np.sum(v == 0)),
            negative=int(np.sum(v < 0)),
            passes=bool(center > 0 and lower > 0 and adjusted <= self.alpha),
        )

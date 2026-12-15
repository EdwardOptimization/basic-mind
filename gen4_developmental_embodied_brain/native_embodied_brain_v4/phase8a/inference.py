"""Offline estimands. All signs are paired within the same physical recipient."""

from collections import Counter, defaultdict
from math import comb

import numpy as np

# Left better than right. These are the only confirmatory contrasts.
FAMILY = (
    ("H1", "33", "3P3", "solved"),
    ("H2", "03", "0P0", "solved"),
    ("H3", "03", "0P0", "joint"),
    ("H4", "03", "X03", "solved"),
    ("H5", "33", "X33", "solved"),
    ("H6", "03", "33", "joint"),
    ("H7", "03", "00", "joint"),
)
BLOCKS = ("world", "layer", "seed", "component")
REPS = 100000


def outcome(first, second):
    d1 = bool(first["damaged"] or first["collateral_fragile_broken"])
    d2 = bool(second["damaged"] or second["collateral_fragile_broken"])
    ok = bool(second["success"] and not d2)
    return dict(
        solved=int(ok),
        broken=int(d2),
        joint=int(ok and not d1),
        any_broken=int(d1 or d2),
        first_solved=int(first["success"]),
        first_broken=int(d1),
        first_only=int(d1 and not d2),
        both_broken=int(d1 and d2),
        lost=int(ok and d1),
        rescued=int(ok and not d1 and not first["success"]),
    )


def holm(pvalues):
    n = len(pvalues)
    ans = [1.0] * n
    cap = 0.0
    for i, k in enumerate(sorted(range(n), key=pvalues.__getitem__)):
        cap = max(cap, (n - i) * pvalues[k])
        ans[k] = min(cap, 1.0)
    return ans


def sign_null(sums):
    # Exact enumeration by integer convolution, including the tie at the observed boundary.
    w = Counter({0: 1})
    for v in sums:
        new = Counter()
        for a, n in w.items():
            new[a + int(v)] += n
            new[a - int(v)] += n
        w = new
    obs = sum(sums)
    den = 1 << len(sums)
    assert sum(w.values()) == den
    return (
        sum(n for a, n in w.items() if a >= obs) / den,
        sum(n for a, n in w.items() if abs(a) >= abs(obs)) / den,
    )


def paired(d):
    win = sum(x > 0 for x in d)
    loss = sum(x < 0 for x in d)
    assert all(x in (-1, 0, 1) for x in d)
    n = win + loss
    p = sum(comb(n, k) for k in range(win, n + 1)) / (1 << n)
    return dict(
        win=win,
        loss=loss,
        tie=len(d) - n,
        diff=win - loss,
        n=len(d),
        p=p,
        p_two=min(
            1.0, 2 * sum(comb(n, k) for k in range(min(win, loss) + 1)) / (1 << n)
        ),
    )


def blocks(keys, rows, by):
    if by == "world":
        return list(keys)
    if by == "component":
        # Shared seed for P/S/Q, and edges s <-> (s XOR 4) for Q.
        return [(rows[k]["seed"] - 18100) & ~4 for k in keys]
    return [rows[k][by] for k in keys]


def group_sums(d, labels):
    g = defaultdict(int)
    for a, b in zip(d, labels, strict=True):
        g[b] += int(a)
    return [g[k] for k in sorted(g)]


def ci_points(d, labels, divisor=1):
    # Equal-sized blocks, resampled jointly. Same index draws in all comparisons.
    assert len(set(Counter(labels).values())) == 1
    z = np.asarray(group_sums(d, labels))
    i = np.random.default_rng(801001).integers(0, len(z), size=(REPS, len(z)))
    dif = z[i].sum(1) * 100.0 / (len(d) * divisor)
    return np.quantile(dif, [0.025, 0.975], method="inverted_cdf").tolist()


def tests(rows):
    keys = sorted(rows)
    assert len(keys) == 144
    pairs = []
    for name, a, b, metric in FAMILY:
        d = [rows[k]["arms"][a][metric] - rows[k]["arms"][b][metric] for k in keys]
        w = paired(d)
        lo, hi = ci_points(d, blocks(keys, rows, "component"))
        for block in BLOCKS:
            t = group_sums(d, blocks(keys, rows, block))
            p1, p2 = sign_null(t)
            if block == "world":
                assert (p1, p2) == (w["p"], w["p_two"])
            pairs.append(
                dict(
                    id=name,
                    left=a,
                    right=b,
                    metric=metric,
                    block=block,
                    groups=len(t),
                    **{k: v for k, v in w.items() if not k.startswith("p")},
                    diff_pp=100 * sum(d) / len(keys),
                    ci_lo_pp=lo,
                    ci_hi_pp=hi,
                    p_one=p1,
                    p_two=p2,
                    block_sums=t,
                )
            )
    for block in BLOCKS:
        group = [t for t in pairs if t["block"] == block]
        for col in ("one", "two"):
            pv = holm([t["p_" + col] for t in group])
            for t, p in zip(group, pv, strict=True):
                t["holm_" + col] = p
    return pairs

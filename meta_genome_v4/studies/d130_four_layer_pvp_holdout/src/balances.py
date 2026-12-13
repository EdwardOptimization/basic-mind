"""Signed decomposition of survivor surplus in integer ticks. Retain all births."""

from lab import *


def ledger(series):
    assert series.dtype in ("i4", "i8") and series.ndim == 2 and series.shape[1] == len(M)
    v = series.astype("i8", copy=False)

    def take(k):
        return v[:, M[k]]

    cost = ("pain", "basal", "rent", "motion", "think", "paid")
    raw = take("food") - sum(map(take, cost))
    eq(take("energy"), raw + E0)
    eq(take("dead") > 0, take("energy") <= 0)
    eq(take("surplus"), np.maximum(0, raw))
    eq(take("build"), take("paid") + take("subsidy"))
    eq(take("finalcount"), 1 + take("mitosis") - take("pruned"))
    entries = dict(food=take("food"), **{k: -take(k) for k in cost}, floor=np.maximum(0, -raw))
    eq(take("surplus"), sum(entries.values()))
    return {name: int(x.sum()) for name, x in entries.items()}


def difference(a, b):
    assert a.shape == b.shape
    x, y = ledger(a), ledger(b)
    dif = {k: x[k] - y[k] for k in x}
    total = int((a[:, M["surplus"]].astype("i8") - b[:, M["surplus"]]).sum())
    assert total == sum(dif.values())
    return dict(advantage=total, **dif)

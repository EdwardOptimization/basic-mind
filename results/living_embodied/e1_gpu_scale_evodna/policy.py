import numpy as np

GEN, POP = 160, 48


def scores(a):
    ok = (
        (a[:, :, [1, 2, 3, 5, 10, 11, 18]] == 0).all((1, 2))
        & (a[:, :, 4].max(1) <= 200)
        & (a[:, :, 12].min(1) > 0)
    )
    value = (
        0.68 * a[:, :, 6]
        + 0.22 * a[:, :, 8]
        + 0.10 * a[:, :, 17]
        + 2 * a[:, :, 7]
        + 0.25 * a[:, :, 13]
    )

    def robust(v):
        return 0.5 * v.mean(1) + 0.5 * np.median(v, axis=1)

    val = robust(value)
    if a.shape[1] == 4:
        val = 0.65 * val + 0.35 * robust(value[:, :2])
    return np.where(ok, val, -np.inf)


def finalists(a):
    ranks = scores(a)
    return ranks.argmax() if np.isfinite(ranks).any() else None

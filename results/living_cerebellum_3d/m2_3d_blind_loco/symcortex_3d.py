import numpy as np
from claiming_3d import modes

# signed frequency, amplitude, phase gradient, lift/sweep offset, lift scale
bank = np.array(
    [
        [s * f, a, k, b, h]
        for f, a, k, b, h in [
            (2, 0.69, 1.06, 1.57, 0.65),
            (1, 0.77, 0.85, 1.57, 0.65),
            (2, 0.54, 0.8, 1.3, 0.8),
            (1, 0.63, 1.25, 1.8, 0.85),
        ]
        for s in (1, -1)
    ]
)


def choose(history, order):
    i = len(history)
    if i < 4:
        return 2 * (i // 2) + (i + order) % 2
    X = bank / np.array([2, 0.7, 1, 1.5, 0.7])
    X = np.c_[np.eye(len(X)), 0.25 * X]
    ids, y = np.array(history).T
    Z = X[ids.astype(int)]
    score = X @ Z.T @ np.linalg.solve(Z @ Z.T + np.eye(i) * 0.5, y)
    return int(np.argmax(score))


def wave(A, F, j):
    x, h, side, m = modes(A, F)
    f, a, k, b, r = bank[j]
    phase = np.arange(55)[:, None] * 2 * np.pi * f / 50
    phi = (
        phase
        + (1 - m) * k * x
        + m * (b * (1 - h) + np.pi * (np.where(h, side, A @ (h * side)) < 0))
    )
    return a * (1 - 0.35 * m) * np.sin(phi) * (1 - h + h * r * side)

import numpy as np

PERIOD = 40
TRIALS = 30


def modes(A):
    assert np.array_equal(A, A.T) and not A.diagonal().any()
    d = np.maximum(1, A.sum(1).astype(float)) ** -0.5
    _, v = np.linalg.eigh(np.eye(len(A)) - d[:, None] * A * d)
    return (v if len(A) <= 4 else v[:, [1, 2, -2, -1]]).astype("f")


def reverse(x):
    y = x.copy()
    y[:, 1] *= -1
    return y


def draw(noise):
    return (0.18 * noise).astype("f")


def reference(V, x, step):
    phase = (step % PERIOD) * (2 * np.pi / PERIOD)
    return (
        ((x[:, 0] * np.cos(phase) + x[:, 1] * np.sin(phase)) @ V.T)
        .clip(-0.28, 0.28)
        .astype("f")
    )


class Search:
    def __init__(self, A, noise):
        self.V = modes(A)
        self.best = np.full(len(noise), -np.inf)
        self.x = draw(noise)
        self.slot = self.x.copy()
        self.pending = np.zeros(len(noise), bool)

    def update(self, k, noise, progress, inverted, risk):
        score = progress - 0.24 * inverted - 0.08 * risk
        win = score > self.best
        self.slot[win] = self.x[win]
        self.best[win] = score[win]
        flip = (progress < 0) & ~self.pending
        trial = draw(noise)
        if k >= 8 and k % 5:
            trial = self.slot + (0.55 if k < 20 else 0.28) * trial
        trial[flip] = reverse(self.x[flip])
        self.pending = flip
        self.x = trial if k + 1 < TRIALS else self.slot.copy()

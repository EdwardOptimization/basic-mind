import numpy as np

AMP = 0.32

PERIOD = 20
TRIALS = 25
WARM = 20
HOLD = TRIALS * (2 * PERIOD + WARM)
ZONE = 0.7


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
    return ((AMP * 2 / 3) * noise).astype("f")


def reference(V, x, step):
    phase = (step % PERIOD) * (2 * np.pi / PERIOD)
    return (
        (
            (x[:, 0] * np.cos(phase) + x[:, 1] * np.sin(phase))[:, None, :]
            @ V.swapaxes(-1, -2)
        )
        .reshape(len(x), -1)
        .clip(-AMP, AMP)
        .astype("f")
    )


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def choose(bank, bearing):
    delta = wrap(bearing - bank[:, 24])
    return np.where(abs(delta) < ZONE, 0, np.where(delta > 0, 1, 2))


def select(bank, index):
    return bank[:, :24].reshape(-1, 3, 2, 4)[np.arange(len(bank)), index]


class Search:
    def __init__(self, noise):
        m = len(noise)
        self.bank = np.zeros((m, 25), "f")
        self.best = np.full((m, 3), -np.inf)
        self.metrics = np.zeros((m, 3, 4))
        self.x = draw(noise)

    def update(self, k, noise, d, yaw, inv, risk, drift, swing):
        dist = np.linalg.norm(d, axis=1)
        cost = inv + 0.24 * risk
        scores = np.stack(
            [
                dist - 0.12 * abs(yaw) - cost - 0.35 * drift,
                yaw - 3 * cost - 0.65 * swing - 0.35 * dist,
                -yaw - 3 * cost - 0.65 * swing - 0.35 * dist,
            ],
            1,
        )
        scores[:, 1:] -= 10 * (yaw[:, None] * np.array([1, -1]) <= 0)
        win = scores > self.best
        self.best = np.maximum(scores, self.best)
        self.metrics[win] = np.broadcast_to(
            np.stack([dist, yaw, inv, risk], 1)[:, None], self.metrics.shape
        )[win]
        self.bank[:, :24].reshape(-1, 3, 8)[win] = np.broadcast_to(
            self.x.reshape(-1, 1, 8), (len(d), 3, 8)
        )[win]
        self.bank[win[:, 0], 24] = np.arctan2(d[:, 1], d[:, 0])[win[:, 0]]
        if k < 12:
            self.x = reverse(self.x) if k % 2 == 0 else draw(noise)
        else:
            self.x = select(self.bank, (k - 12) % 3) + (0.5 if k < 20 else 0.25) * draw(
                noise
            )

from screen import *


def trunk(x):
    a, b, c, d, e, g = A
    h = np.tanh(c @ np.tanh(a @ x + b) + d)
    return h, e @ h + g


class Gate:
    def __init__(self):
        self.active = False
        self.count = np.zeros(8)
        self.g = np.ones(8)

    def observe(self, x, u, y):
        p = x[8:16] + S[8:16] * f(np.concatenate((x, u)), P, np.tanh)[8:16]
        v = y[8:16]
        # Normalized LMS fit of one-step residual to directional forecast.
        self.g += 0.45 * p * (v - self.g * p) / (0.003 + p * p)
        self.g = np.clip(self.g, -1, 2)
        bad = (abs(p) > 0.04) & (abs(v) < 0.015) & (self.g < 0.3)
        self.count = np.maximum(0, self.count + np.where(bad, 1, -0.5))
        if not self.active and self.count.max() > 8:
            self.mask = self.count > 4
            self.active = True
        if self.active:
            restored = (abs(v) > 0.038) & (abs(p - v) < abs(self.g * p - v))
            if np.any(restored & self.mask):
                self.active = False
                self.count.fill(0)


class Stream:
    def __init__(self, s, lr=0.002, sigma=0.16, lam=0.9, psi=None):
        self.r = np.random.default_rng(s + 900)
        self.lr = lr
        self.sigma = sigma
        self.lam = lam
        self.w = np.zeros((8, 129))
        self.e = self.w.copy()
        self.v = np.zeros(129)
        self.ev = self.v.copy()
        self.psi = psi
        self.slow = self.w.copy()
        self.mag = self.w.copy()

    def act(self, x, on):
        h, z = trunk(x)
        if not on:
            return np.tanh(z)
        self.a = np.append(h * 0.25, 1.0)
        self.xi = self.r.standard_normal(8)
        return np.tanh(z + self.w @ self.a + self.sigma * self.xi).astype("f")

    def learn(self, x, u, r, y):
        b = np.append(trunk(y)[0] * 0.25, 1.0)
        td = np.clip(r + 0.96 * self.v @ b - self.v @ self.a, -1, 1)
        self.ev = 0.85 * self.ev + self.a
        self.v += 0.003 * td * self.ev
        product = np.outer(self.xi, self.a)
        if self.psi is None:
            self.e = self.lam * self.e + product
            self.w *= 0.9998
            self.w += self.lr * td * self.e
        else:
            p = self.psi
            X = np.stack(
                np.broadcast_arrays(
                    self.a[None, :],
                    self.xi[:, None],
                    td,
                    1.0,
                    self.e,
                    self.slow,
                    self.mag,
                ),
                -1,
            ).astype("f")
            z = np.tanh(
                np.tanh(X @ p[:168].reshape(7, 24) + p[168:192])
                @ p[192:240].reshape(24, 2)
                + p[240:]
            )
            self.e = (0.84 + 0.13 * z[:, :, 0]) * self.e + product
            self.slow = 0.95 * self.slow + 0.05 * self.e
            self.mag = 0.95 * self.mag + 0.05 * abs(product)
            self.w += self.lr * td * np.tanh(self.e) * (1 + 0.95 * z[:, :, 1])

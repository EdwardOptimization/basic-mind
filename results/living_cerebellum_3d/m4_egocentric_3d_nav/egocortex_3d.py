import numpy as np


def sensor(p, h, target):
    r = target - p
    d = np.linalg.norm(r, axis=1)
    e = h / np.maximum(1e-12, np.linalg.norm(h, axis=1, keepdims=True))
    return np.round(
        np.column_stack(((e * r).sum(1), e[:, 0] * r[:, 1] - e[:, 1] * r[:, 0]))
        / np.maximum(d[:, None], 1e-12),
        6,
    ), np.round(d, 6)


class Cortex:
    def __init__(self, geom, order, closed):
        x, y, yaw = geom
        self.y = y
        self.yaw = yaw
        hip = abs(y) * (np.arange(len(y)) % 2 == 0)
        self.phase = (1 - abs(y)) * np.arange(len(y)) * 1.3 + abs(y) * (
            np.pi * (x * y < 0) + 1.57 * (1 - hip)
        )
        self.amp = (0.55 + 0.10 * abs(y)) * (1 - 0.95 * yaw) * (1 - hip + 0.7 * hip * y)
        self.diff = 0.85 * y * (1 - hip)
        self.freq = 3 - abs(y)
        self.order = order
        self.closed = closed
        self.choice = order.copy()
        self.scores = np.zeros((len(order), 4))
        self.tick = 0

    def step(self, bearing, distance, risk, tilt):
        i = self.tick
        if i:
            jump = distance - self.dist > 0.3
            self.anchor[jump] = distance[jump]
            self.startcos[jump] = bearing[jump, 0]
        if i and i <= 160:
            self.scores[:, (i - 1) // 40] += (
                np.where(jump, 0, self.dist - distance)
                + 0.055 * (bearing[:, 0] - self.cos)
                - 0.001 * risk
                - 0.003 * tilt
            )
        if i < 160:
            self.choice = (
                self.order * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])[i // 40]
            )
        if i == 160:
            self.choice = (
                self.order
                * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])[self.scores.argmax(1)]
            )
        if i > 160 and i % 80 == 0:
            self.choice[distance > self.anchor + 0.055, 0] *= -1
            self.choice[bearing[:, 0] < self.startcos - 0.4, 1] *= -1
        if i % 80 == 0:
            self.anchor = distance.copy()
            self.startcos = bearing[:, 0].copy()
        self.dist = distance
        self.cos = bearing[:, 0]
        self.tick += 1
        steer = (self.choice[:, 1] * np.clip(2 * bearing[:, 1], -1, 1) * self.closed)[
            :, None
        ]
        return (
            self.amp
            * np.sin(self.phase + i * 2 * np.pi / 50 * self.freq * self.choice[:, :1])
            * (1 - steer * self.diff)
            + 0.32 * self.yaw * steer
        )

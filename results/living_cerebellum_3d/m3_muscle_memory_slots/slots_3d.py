import numpy as np
from collections import deque


class SlotBank:
    """One isolated stream. No clock. Returns local state replacement and optional gait."""

    def __init__(self, write):
        self.write = write
        self.slots = []
        self.active = 0
        self.window = deque(maxlen=4)
        self.ref = None
        self.calm = 0
        self.votes = []
        self.gait = None

    def observe(self, action, sensors, errors, working, choice=None, dx=None):
        # measured effort vs predicted effort. Remaining prediction channels break ties
        self.window.append((action.copy(), sensors[:, 12].copy(), errors.copy()))
        if len(self.window) < 4:
            return
        a, y, e = map(np.stack, zip(*self.window))
        # normalize effort by initial local sensor response
        power = (a * a).sum(0)
        gain = (a * y).sum(0) / np.maximum(1e-12, power)
        if self.ref is None:
            if min(power) < 1e-7:
                return
            self.ref = gain.copy()
        gains = np.stack([np.ones_like(gain)] + [st[0] for st, _ in self.slots])
        residual = y[:, None, :] - a[:, None, :] * self.ref * gains
        score = (residual**2).sum(0) / (0.0001 + power)
        loss = score.max(1) + 0.03 * np.minimum(1, (e[:, :-1] ** 2).mean((0, 2, 3)))
        best = int(loss.argmin())
        if loss[best] < 0.11:
            self.calm = 0
            if best != self.active:
                self.active = best
                self.votes = []
                self.gait = None
                if best:
                    state, gait = self.slots[best - 1]
                    self.gait = gait
                    return state
                return "zero"
            return
        if self.active != -1 and loss[self.active] < 0.19:
            return
        if self.active != -1:
            self.active = -1
            self.votes = []
            self.gait = None
        if choice is not None:
            self.votes.append((dx, choice))
        good = (
            (e[:, -1] ** 2).mean() < 0.12
            and min(power) > 1e-7
            and np.max(np.abs(y - a * gain)) < 0.003
        )
        self.calm = self.calm + 1 if good else 0
        if self.write and self.calm >= (110 if choice is not None else 22):
            state = [v.copy() for v in working]
            # consolidate only stable gain, suppress transient offset
            state[0][:] = gain / self.ref
            state[1] *= 0.15
            gait = None
            if self.votes:
                ids = set(j for _, j in self.votes)
                gait = np.int32(
                    max(
                        sorted(ids),
                        key=lambda j: np.mean([x for x, k in self.votes if k == j]),
                    )
                )
            self.slots.append((state, gait))
            self.active = len(self.slots)
            self.calm = 0
            self.window.clear()

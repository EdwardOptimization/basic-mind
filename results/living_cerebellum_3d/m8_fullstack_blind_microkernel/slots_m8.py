import numpy as np
from collections import deque


class SlotBank:
    def __init__(self, write=True, tol=0.003):
        self.write = write
        self.tol = tol
        self.history = deque(maxlen=4)
        self.entries = []
        self.active = 0
        self.stable = 0
        self.base = None

    def observe(self, u, y, state):
        self.history.append((u.copy(), y.copy()))
        if len(self.history) < 4:
            return
        a, b = map(np.stack, zip(*self.history))
        power = (a * a).sum(0)
        gain = (a * b).sum(0) / np.maximum(power, 1e-12)
        if self.base is None:
            if power.min() < 1e-7:
                return
            self.base = gain.copy()
        if power.min() < 1e-7 or abs(b - a * gain).max() > self.tol:
            self.stable = 0
            return
        ratio = gain / self.base
        if abs(abs(ratio) - 1).max() > 0.1:
            self.stable = 0
            return
        for j, entry in enumerate([None] + self.entries):
            if abs(ratio - (1 if j == 0 else entry[0])).max() < 0.1:
                self.stable = 0
                if self.active != j:
                    self.active = j
                    if self.entries:
                        return (
                            entry
                            if j
                            else np.stack([np.ones_like(gain), gain * 0, gain * 0])
                        )
                return
        self.active = -1
        self.stable += 1
        if self.write and self.stable >= 22:
            item = np.stack([ratio, 0.15 * state[1], state[2]])
            self.entries.append(item)
            self.active = len(self.entries)
            self.stable = 0
            return item

import numpy as np
from collections import deque


class SlotBank:
    """One stream. The update payload is opaque to the scoring rule."""

    def __init__(self, writable):
        self.writable = writable
        self.slots = []
        self.hist = deque(maxlen=90)
        self.spectra = deque(maxlen=90)
        self.keys = []
        self.active = 0

    def observe(self, errors, work):
        assert errors.shape[-1] == 11 and np.isfinite(errors).all()
        sq = errors.astype(float) ** 2
        self.hist.append(sq.mean((1, 2)))
        v = sq[0].mean(0)
        self.spectra.append([v[0], v[1], v[2:5].mean(), v[5:8].mean(), v[8:].mean()])
        h = np.array(self.hist)
        loss = h[-10:].mean(0)
        k = int(loss[:-1].argmin())
        if loss[k] > 0.001 and loss[-1] < 0.97 * loss[k]:
            k = -1
        elif self.active >= 0 and loss[self.active] <= 1.03 * loss[k]:
            k = self.active
        self.active = k
        if len(h) == 90:
            key = 0.5 * np.log(np.mean(self.spectra, 0) + 1e-6)
            if not self.keys:
                self.keys.append(key)
            blocks = h.reshape(3, 30, -1).mean(1)
            best = blocks[:, :-1].min(1)
            w = blocks[:, -1]
            distance = np.sqrt(((np.array(self.keys) - key) ** 2).mean(1)).min()
            if (
                self.writable
                and k == -1
                and distance > 0.165
                and min(best) > 0.001
                and np.all(w < best)
                and w.mean() < 0.90 * best.mean()
                and max(w) < 0.06
            ):
                self.slots.append(tuple(v.copy() for v in work))
                self.keys.append(key)
                self.hist.clear()
                self.spectra.clear()
                self.active = len(self.slots)
        return self.active

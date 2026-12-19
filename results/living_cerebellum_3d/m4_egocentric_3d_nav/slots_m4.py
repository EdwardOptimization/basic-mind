import numpy as np


class Bank:
    def __init__(self, n, write):
        self.key = np.zeros(n)
        self.last = None
        self.active = -1
        self.age = 0
        self.write = write
        self.slots = {}

    def observe(self, command, torque, alpha, beta, choice, ready):
        ok = abs(command) > 0.015
        self.key[ok] = np.sign(command[ok] * torque[ok])
        if not ready or not self.key.all():
            return
        key = tuple(self.key)
        self.age = self.age + 1 if key == self.last else 1
        self.last = key
        if self.age == 1:
            self.active = -1
        if self.age == 3 and key in self.slots:
            self.active, a, b, c = self.slots[key]
            alpha[:] = a
            beta[:] = b
            choice[:] = c
        if (
            self.age == 36
            and key not in self.slots
            and len(self.slots) < 2
            and self.write
        ):
            self.active = len(self.slots)
            self.slots[key] = (self.active, alpha.copy(), beta.copy(), choice.copy())

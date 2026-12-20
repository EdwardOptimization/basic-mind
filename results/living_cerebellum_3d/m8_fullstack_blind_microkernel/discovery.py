"""Rebuild the winners and skill bytes from transformed exploration tracks."""

import numpy as np
from replay import equal


def discover(seed, n, e):
    r = np.random.default_rng([seed, 9, 88])
    r.uniform(-0.17, 0.17, (150, 12, n))
    draws = r.standard_normal((26, 12, 2, 4), dtype="f") * (0.32 * 2 / 3)
    angles = (
        r.uniform(60, 120, (12, 100))
        * np.pi
        / 180
        * r.choice([-1, 1], (12, 1))
        * (-1.0) ** np.arange(100)
    )
    equal(angles, e["offsets"])
    xy = (e["xy"][..., 0] + 1j * e["xy"][..., 1]) * np.exp(0.83j) + 9 - 7j
    heading = e["yaw"] + 0.83

    def displacement(i, j):
        d = (xy[j] - xy[i]) * np.exp(-1j * heading[i])
        return np.round(d.real, 9) + 1j * np.round(d.imag, 9)

    scores = np.full((12, 3), -np.inf)
    bank = np.zeros((12, 3, 2, 4), "f")
    phi = np.zeros(12, "f")
    measures = np.empty((12, 3, 4))
    coeff = draws[0]
    for k in range(25):
        first = 60 * k + 19
        mid = first + 20
        end = mid + 20
        d = displacement(first, end)
        drift = abs(displacement(first, mid) - displacement(mid, end))
        turn = np.angle(np.exp(1j * (heading[end] - heading[first])))
        swing = abs(
            np.angle(np.exp(1j * (2 * heading[mid] - heading[end] - heading[first])))
        )
        s = e["s"][first + 1 : end + 1]
        inv = (s[:, :, 0, 4] >= 0).mean(0)
        x = s[:, :, 1:]
        red = (
            np.maximum.reduce(
                [abs(x[..., 0]) / 1.04, x[..., 11] / 0.65, abs(x[..., 12]) / 0.94]
            )
            > 1.1162607669830322
        )
        risk = red.mean((0, 2))
        cost = inv + 0.24 * risk
        for j in range(3):
            angle = turn if j == 1 else -turn
            score = (
                angle - 3 * cost - 0.65 * swing - 0.35 * abs(d) - 10 * (angle <= 0)
                if j
                else abs(d) - 0.12 * abs(turn) - cost - 0.35 * drift
            )
            win = score > scores[:, j]
            scores[win, j] = score[win]
            bank[win, j] = coeff[win]
            measures[win, j] = np.c_[abs(d), turn, inv, risk][win]
            if not j:
                phi[win] = np.angle(d[win])
        if k >= 12:
            coeff = bank[:, k % 3] + draws[k + 1] * (0.5 if k < 20 else 0.25)
        elif k % 2:
            coeff = draws[k + 1]
        else:
            coeff = coeff.copy()
            coeff[:, 1] *= -1
    equal(bank.reshape(12, 24), e["bank"][:, :24])
    np.testing.assert_allclose(phi, e["bank"][:, 24], atol=2e-6)
    np.testing.assert_allclose(measures, e["metrics"], atol=2e-9)

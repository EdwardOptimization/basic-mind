"""Small numerical unit test, no simulated trajectories or candidate weights."""

from score130 import comfort, K, M, nearest
import numpy as np


def test():
    days = np.array([1, 4, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160], "i4")
    clock = 24 * np.tile(days, (32, 1))
    paid = 24 * np.diff(np.r_[0, days])
    data = {}
    for label in ["turn", "noprune", "complex", "simple"]:
        counts = {"complex": 21, "turn": 16, "noprune": 16, "simple": 1}
        a = np.zeros((32, 44), "i4")
        b = np.zeros((32, 12, len(K)), "i4")
        a[:, M["ticks"]] = 24 * 160
        a[1::2, M["dead"]] = 1
        b[:, :, K["occupied"]] = paid * counts[label]
        b[1::2, :, K["occupied"]] = 0
        if label == "turn":
            b[::2, 6, K["remove"]] = 14
            b[::2, 6:, K["occupied"]] = paid[6:] * 2
            b[::2, -1, K["own"]] = 120
        data[label] = (a, b, None)
    w = dict(stops=clock)
    values, z = comfort(w, data)
    assert values[0][1] == [20 * 10**9] * 16
    assert values[1][1] == [560 * 10**9] * 16
    assert values[2][1] == [nearest(14 * 768 - 120, 60 * 768)] * 16
    assert z["mean_reduction"] == 560 and z["recovered"] and z["decreases"]
    data["noprune"][0][0, M["dead"]] = 1
    values, z = comfort(w, data)
    assert values[1][1][0] is None and not z["decreases"]
    print("Paired survival, 40 bytes, paid construction, tick denominators, zero-denominator refusal OK")


if __name__ == "__main__":
    test()

"""Locate failures in the shared environment using passive controls, after search schedule freeze."""

from isolate import guard

guard()
from sim import np, run, decode
import csv

d = decode(np.zeros(52))
with open("results/training_chronology.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow("duration seed first_nonpositive_s min_up_before_fault".split())
    for short in [True, False]:
        a, t = run(d, range(1, 17), mode=2, training=short, trace=True)
        for s, r in enumerate(t[0], 1):
            fall = np.flatnonzero(r[:, 2] <= 0)
            writer.writerow(
                [
                    len(r) / 50,
                    s,
                    (fall[0] + 1) / 50 if len(fall) else "",
                    r[:3000, 2].min(),
                ]
            )
